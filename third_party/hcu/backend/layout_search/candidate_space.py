"""Small, provenance-preserving anchor proposals; no per-op Cartesian product.

A candidate is an entire native-validated propagation from an existing anchor
(or one of its explicitly justified reduction alternatives). Layouts arriving
at other anchors are transfer results, not new independent proposal roots.
"""
from __future__ import annotations
from dataclasses import asdict, replace
from functools import cached_property
from .contracts import ContractError, identity
from .loop_variants import EARLY_ROTATE, INDICES, MATRIX_MODES, ORDERS, READ_GROUPS
from .cta_partition import WORK_MODES
from .program_packets import SCOPED
from .budget import check_deadline
from .physical_layout import ordered_physical_key
from .configurations import configuration_key
from .structural_graph import TensorDataflow, data_ports
from .propagation import PropagationPolicy, derive_complete_plan, preserves_operation
from .candidate_intents import (adapt_family, adapt_source, SourceKind, TemplateKind,
                                TemplateIntent, VariantKey, BoundaryContract, frozen, SourceNature,
                                SourceIntent, FamilyDescriptor)
from .heuristic_space import CandidateSpace
from .candidate_templates import instantiate, ConstructedCandidate, complete
from .candidate_rules import BY_CODE, HEURISTIC_RULES, Rule, RuleAttribution, source_rule
from .proposal import Proposal
from .heuristics import natural_roots
from .cohort_probes import coordinated_replays
from .loop_ownership import pointwise_regions, ownership_requests

_CONTROL = {'scf.for', 'scf.if', 'scf.while', 'scf.yield', 'scf.condition'}

def _configuration_key(config):
    # Native configurations contain immutable encoding strings. Diagnostic
    # domain membership needs exact equality, not a recursive JSON digest.
    key = configuration_key(config)
    return key if key is not None else identity(config)


def _short_name(operation):
    return operation.get('name', '').rsplit('.', 1)[-1]


def _tensor_port(operation, side, index):
    role = 'operands' if side == 'operand' else 'results'
    ports = operation.get(role, ())
    return ports[index] if index < len(ports) else None


def _has_role(operation, role, side, index):
    return any(ref.get('side') == side and ref.get('index') == index
               for ref in operation.get('semantic_roles', {}).get(role, ()))


def _is_gather(operation):
    return _short_name(operation) in {'gather', 'gather_nd', 'masked_gather'}


def _is_reduction(operation):
    return operation.get('kind') == 'reduction-input' or _short_name(operation) in {
        'reduce', 'reduction', 'sum', 'max', 'min',
    }


def _split_atomic_protocol(roots, counts, source_families):
    """Try independent counter ownership without moving any returned ticket.

    A pure count only needs to reach its bin. A ticket, on the other hand,
    has to stay coordinated with the scatter addressed by that ticket. Use
    one alternate native convention across the entire count subgroup.
    """
    pure = [r for r in roots if r[:3] in counts]
    if not pure or len(pure) == len(roots):
        return
    for original, alternative in (('atomic-producer-interface', 'atomic-field-subgroup'),
                                  ('atomic-field-subgroup', 'atomic-producer-interface')):
        if not all(original in source_families(r) for r in roots):
            continue
        replacements = {}
        for r in pure:
            matches = counts[r[:3]].get(alternative, ())
            if len(matches) != 1 or matches[0] == r:
                break
            replacements[r] = matches[0]
        else:
            yield tuple(replacements.get(r, r) for r in roots)


class LocalCandidateSpace(CandidateSpace):
    """Complete ordered requests and explicit replays against one frozen graph."""

    def __init__(self, catalog, closure, inference=None, *, late_pipeline=False, deadline=None):
        super().__init__(catalog, closure, inference, late_pipeline=late_pipeline, deadline=deadline)
        base = self.graph.canonical_assignments
        self.local_domains = {key: {_configuration_key(value): value} for key, value in base.items()}
        for config in self.checked_configurations():
            self.local_domains[config['id']].setdefault(_configuration_key(config), config)
        # These are diagnostics, NOT independently selectable variables.
        self.variables = tuple(key for key, domain in self.local_domains.items() if len(domain) > 1)
        self.affected_operations = len(self.variables)
        if not self.links and any(op['name'] in _CONTROL and op['id'] in self.local_domains and len(self.local_domains[op['id']]) > 1
                                  for op in catalog['operations']):
            raise ContractError('Native catalog lacks explicit SCF layout links')
        self._producer_load_cache = {}
        self._producer_memory_cache = {}
        self.resource_parents = {}
        self.sink_peers = {key: peers for key, peers in self.graph.memory_peers.items()
                           if any(ref['side'] == key[1] and ref['index'] == key[2]
                                  for ref in self.graph.operations[key[0]].get('semantic_roles', {}).get('store-value', ()))}
        groups = {group['tag'].removeprefix('hcu.layout.packing.'): group
                  for group in catalog.get('structural_proof', {}).get('groups', ())}
        self.packing = {op['id']: groups[tag] for op in catalog['operations']
                        if op.get('kind') == 'soft-memory'
                        for tag in op.get('packing_ids', ()) if tag in groups}
        self.root_recipes = {}
        self.roots = tuple(self._roots())
        self.enabled = frozenset(catalog.get('heuristic_rules', HEURISTIC_RULES))
        self.heuristic_proposals = tuple(Proposal.from_record(p) for p in catalog.get('heuristic_proposals', ()))
        self.original_wave = catalog.get('heuristic_original_topology') or catalog.get('num_warps')
        self.scope = None
        self._bases = {}
        # Structure selects boundaries and coordinated native seed families.
        # It does not invent per-port encodings or use a candidate product.
        self.structural_rules, self.structural_summary = self._detect_structures()
        if deadline is not None:
            check_deadline(deadline)
        self.statistics.update({
            'structural_patterns': dict(self.structural_summary),
            'structural_policy_proposals': 0,
            'co_producer_proposals': 0, 'equivalent_policies': 0,
        })

    def _source_families(self, root):
        return {source.native_family for source in self.source_intents[root]}

    def _proposal(self, root, peers, aliases, policies, **contract):
        return instantiate(self, root, peers, aliases, policies, **contract)

    def _built(self, spec, aliases, intent, attribution=None):
        return ConstructedCandidate(spec, tuple(aliases), intent, attribution)

    def _root_attribution(self, roots, *, family=None):
        groups = [tuple(source for source in self.source_intents.get(root, ())
                        if family is None or source.family == family) for root in roots]
        # The initiating root comes first; genuine ties within it use stable IDs.
        first = next((tuple(map(source_rule, sources)) for sources in groups if sources), (Rule.UNCLASSIFIED,))
        attribution = RuleAttribution.only(min(first, key=lambda rule: rule.code))
        for root, sources in zip(roots, groups):
            for source in sources:
                attribution = attribution.trace(source_rule(source), source.native_family, (root,))
        return attribution

    def _replayed_rule(self, before, after, requests, rule):
        """Only mark a replay that actually selects its explicit endpoint."""
        if not requests or after is None or before is after:
            return None
        previous = {op['id']: op for op in before['operations']}
        selected = {op['id']: op for op in after['operations']}
        for op, side, index, encoding in requests:
            role = 'operands' if side == 'operand' else 'results'
            if previous[op][role][index] != encoding == selected[op][role][index]:
                return rule
        return None

    @cached_property
    def dataflow(self):
        return TensorDataflow(self.graph)

    @cached_property
    def packing_components(self):
        return {self.dataflow.component(port.get('value_id'))
                for op in self.catalog['operations'] if op['id'] in self.packing
                for role in ('load-value', 'store-value') for port in data_ports(op, role)}

    def _packing_source(self, op, port, family):
        """Field packings have field/transaction sources, not generic bit sweeps.

        Keep natural layouts at every boundary. Inside a proven packing
        corridor, field extraction and a 128-bit terminal transaction justify
        the extra grains. Independent compute/reduction corridors retain their
        existing sources. This filters a source family, never a first-N pool.
        """
        if not self.packing or op['kind'] != 'soft-memory' or \
                self.dataflow.component(port.get('value_id')) not in self.packing_components:
            return True
        if family == 'natural-anchor':
            return True
        group = self.packing.get(op['id'])
        grains = set()
        if group:
            grains.add(group['field_count'])
            if group['kind'] == 'load' and self.catalog.get('structural_mode') == 'inputs':
                grains.add(group['field_count'] // 2)
            if group['kind'] == 'store':
                grains.add(max(1, 128 // port['element_bits']))
        allowed = family in {'memory-register-group-' + str(grain) for grain in grains}
        if not allowed:
            omissions = self.statistics['source_family_omissions']
            omissions[family] = omissions.get(family, 0) + 1
        return allowed

    def _producer_loads(self, value):
        if value in self._producer_load_cache:
            return self._producer_load_cache[value]
        def global_load(op, side, index):
            if not _has_role(op, 'load-value', side, index):
                return False
            if op.get('semantic_roles', {}).get('shared-source'):
                return False
            spaces = [p.get('pointer_address_space') for p in op.get('operands', ())
                      if p.get('pointer_address_space') is not None]
            return not spaces or any(space != 3 for space in spaces)
        result = self.dataflow.producers(value, global_load)
        self._producer_load_cache[value] = result
        return result

    def _producer_memory_ops(self, value):
        if value not in self._producer_memory_cache:
            self._producer_memory_cache[value] = self.dataflow.producers(value,
                lambda op, side, index: _has_role(op, 'load-value', side, index))
        return self._producer_memory_cache[value]

    def _root_for_value(self, value):
        roots = self.dataflow.producers(value,
            lambda op, side, index: op.get('kind') in
            ('soft-memory', 'reduction-input', 'coupled-compute'))
        return roots[0] if roots else None

    def _forward_ops(self, value, predicate):
        return self.dataflow.consumers(value, predicate)

    def _detect_structures(self):
        """Detect a small set of reusable graph motifs.

        The returned value maps a *root operation id* to ``(family,
        preserve-ops)`` entries.  Families are intentionally few and are
        expressed in terms of semantic roles/SSA adjacency, not operator names
        or historical answers.  A preserve set is a frontier, not an extra
        layout variable.
        """
        rules = {}
        counts = {'mma-load': 0, 'asymmetric-access': 0,
                  'reduction-gather': 0, 'gather-reduction': 0,
                  'transpose-io': 0, 'dot-chain': 0,
                  'gather-stream': 0, 'payload-metadata': 0,
                  'local-compute': 0, 'collective-boundary': 0,
                  'fanout-sink': 0}
        def add(root, family, preserve):
            if root is None:
                return
            entry = (family, tuple(dict.fromkeys(preserve)))
            if entry not in rules.setdefault(root, []):
                rules[root].append(entry)

        # MMA + load, including the common row/column asymmetric pair.  The
        # dot result is the only root for the new MMA seed; preserving the
        # producer loads gives one survivor frontier instead of independently
        # multiplying A/B load choices.
        for op in self.catalog['operations']:
            if op.get('kind') != 'coupled-compute' or _short_name(op) not in {'dot', 'dot_scaled'}:
                continue
            producers = []
            for index, port in enumerate(op.get('operands', ())[:2]):
                if not port.get('tensor'):
                    continue
                loads = self._producer_loads(port.get('value_id'))
                producers.extend(loads)
            producers = tuple(dict.fromkeys(producers))
            if not producers:
                continue
            counts['mma-load'] += 1
            axes = {self.dataflow.contiguous_axis(self.graph.operations[producer])
                    for producer in producers}
            axes.discard(None)
            if len(axes) >= 2:
                counts['asymmetric-access'] += 1
            add(op['id'], 'mma-load-survivor', producers)

        # Reduction and gather in either direction.  The reduction remains the
        # searchable root; the gather is kept as one fixed irregular-index
        # frontier so a register/reduction candidate can be tried without
        # forcing metadata or value ownership into a Cartesian product.
        for op in self.catalog['operations']:
            if not _is_gather(op):
                continue
            refs = op.get('semantic_roles', {}).get('gather-result', ())
            if not refs:
                refs = tuple({'side': 'result', 'index': index}
                             for index, port in enumerate(op.get('results', ()))
                             if port.get('tensor'))
            for ref in refs:
                value = _tensor_port(op, ref['side'], ref['index'])
                if not value:
                    continue
                reductions = self._forward_ops(
                    value.get('value_id'),
                    lambda user, side, index: _is_reduction(user))
                for reduction in reductions:
                    counts['reduction-gather'] += 1
                    add(reduction, 'reduction-gather-frontier', (op['id'],))
        for op in self.catalog['operations']:
            if not _is_reduction(op):
                continue
            for ref in op.get('semantic_roles', {}).get('reduce-result', ()):
                value = _tensor_port(op, ref['side'], ref['index'])
                if not value:
                    continue
                gathers = self._forward_ops(
                    value.get('value_id'),
                    lambda user, side, index: _is_gather(user))
                for gather in gathers:
                    counts['gather-reduction'] += 1
                    add(op['id'], 'gather-reduction-frontier', (gather,))

        # Load -> (transpose/reshape/convert) -> store.  Only a named
        # shape-changing edge is pinned.  This produces at most one endpoint
        # survivor per path and lets the usual memory seeds choose the other
        # endpoint.
        for op in self.catalog['operations']:
            if op.get('kind') != 'soft-memory':
                continue
            for ref in op.get('semantic_roles', {}).get('load-value', ()):
                load_value = _tensor_port(op, ref['side'], ref['index'])
                if not load_value:
                    continue
                paths = self.dataflow.shape_store_paths(load_value.get('value_id'))
                if paths:
                    counts['transpose-io'] += 1
                    for store, transfers in paths.items():
                        for endpoint in (op['id'], store):
                            add(endpoint, 'transpose-io-frontier', transfers)

        # Dot chains are a single compute corridor.  Keep the neighboring dot
        # fixed when exploring one dot's producer/consumer ownership; the
        # native dot inference still coordinates each selected dot atomically.
        for op in self.catalog['operations']:
            if op.get('kind') != 'coupled-compute' or _short_name(op) not in {'dot', 'dot_scaled'}:
                continue
            for ref in op.get('semantic_roles', {}).get('mma-result', ()):
                value = _tensor_port(op, ref['side'], ref['index'])
                if not value:
                    continue
                for next_dot in self._forward_ops(
                        value.get('value_id'),
                        lambda user, side, index: user.get('kind') == 'coupled-compute' and
                        _short_name(user) in {'dot', 'dot_scaled'}):
                    counts['dot-chain'] += 1
                    add(op['id'], 'dot-chain-frontier', (next_dot,))
                    add(next_dot, 'dot-chain-frontier', (op['id'],))

        # Gather is an irregular data/index corridor.  Keep the other stream
        # and the gather op fixed while allowing the existing memory/index
        # seeds to vary one stream at a time.
        for op in self.catalog['operations']:
            if not _is_gather(op):
                continue
            streams = []
            for port in op.get('operands', ()):
                if not port.get('tensor'):
                    continue
                roots = self._producer_memory_ops(port.get('value_id'))
                if not roots:
                    roots = (self._root_for_value(port.get('value_id')),) if self._root_for_value(port.get('value_id')) else ()
                for root in roots:
                    element = str(port.get('element_type', '')).lower()
                    is_index = element.startswith(('i', 'u')) or 'index' in element
                    streams.append((root, is_index))
            roots = tuple(dict.fromkeys(root for root, _ in streams if root))
            if len(roots) >= 2:
                counts['gather-stream'] += 1
                for root in roots:
                    add(root, 'gather-stream-frontier',
                        (op['id'], *[other for other in roots if other != root]))

        # Quant/dequant and packed-MMA cases have a payload stream plus one or
        # more scale/index/metadata streams.  Distinct element widths or
        # integer-vs-floating streams are a generic, answer-free signal.
        for op in self.catalog['operations']:
            if op.get('kind') not in ('coupled-compute', 'reduction-input'):
                continue
            ports = op.get('operands', ())[:2] if op.get('kind') == 'coupled-compute' else op.get('operands', ())
            streams = []
            for port in ports:
                if not port.get('tensor'):
                    continue
                roots = self._producer_memory_ops(port.get('value_id'))
                for root in roots:
                    # Consumer casts may erase the original stream widths.
                    for source in data_ports(self.graph.operations[root], 'load-value'):
                        bits = source.get('element_bits')
                        element = str(source.get('element_type', '')).lower()
                        if bits is not None and element:
                            streams.append((root, bits, element.startswith(('i', 'u'))))
            signatures = {(bits, integer) for _, bits, integer in streams}
            roots = tuple(dict.fromkeys(root for root, _, _ in streams))
            if len(roots) >= 2 and len(signatures) >= 2:
                counts['payload-metadata'] += 1
                for root in roots:
                    add(root, 'payload-metadata-frontier',
                        [other for other in roots if other != root])
                add(op['id'], 'payload-metadata-frontier', roots)

        # Dot/reduction fed by local/shared memory needs a separate survivor
        # frontier from global-memory coalescing.  Local loads are not given
        # arbitrary new encodings here; native inference and existing MMA or
        # reduction seeds decide the legal ownership.
        for op in self.catalog['operations']:
            if op.get('kind') not in ('coupled-compute', 'reduction-input'):
                continue
            local = []
            for port in op.get('operands', ()):
                if not port.get('tensor'):
                    continue
                for memory in self._producer_memory_ops(port.get('value_id')):
                    memory_op = self.graph.operations[memory]
                    if memory_op.get('name', '').rsplit('.', 1)[-1] in {'local_load', 'local_load_to_global'}:
                        local.append(memory)
                    else:
                        spaces = [p.get('pointer_address_space') for p in memory_op.get('operands', ())]
                        if 3 in spaces or memory_op.get('kind') == 'soft-memory' and memory_op.get('memory_access', {}).get('address_space') == 3:
                            local.append(memory)
            local = tuple(dict.fromkeys(local))
            if local:
                counts['local-compute'] += 1
                add(op['id'], 'local-compute-frontier', local)
                for memory in local:
                    add(memory, 'local-compute-frontier', (op['id'],))

        # Atomic/scan/cumsum operations are hard collective boundaries.  They
        # should not be relayout roots, but their surrounding memory roots need
        # an explicit boundary policy so metadata/value ownership is explored
        # without retagging the collective itself.
        for boundary in self.catalog['operations']:
            name = boundary.get('name', '').lower()
            if boundary.get('kind') != 'hard-atomic' and _short_name(boundary) not in {'scan', 'cumsum', 'associative_scan', 'atomic_rmw', 'atomic_cas'}:
                continue
            values = [port.get('value_id') for port in boundary.get('operands', ()) if port.get('tensor')]
            values += [port.get('value_id') for port in boundary.get('results', ()) if port.get('tensor')]
            roots = tuple(dict.fromkeys(root for value in values
                                       for root in (self._producer_memory_ops(value) or
                                                    ((self._root_for_value(value),)
                                                     if self._root_for_value(value) else ()))) )
            if roots:
                counts['collective-boundary'] += 1
                for root in roots:
                    add(root, 'collective-boundary-frontier', (boundary['id'],))

        # Fanout is a value-use relation, including pointwise paths; pointer
        # and mask uses of a store must not be counted as payload consumers.
        for op in self.catalog['operations']:
            for value in data_ports(op, 'load-value'):
                sinks = self._forward_ops(value.get('value_id'),
                    lambda user, side, index:
                    _has_role(user, 'store-value', side, index) or
                    (_is_reduction(user) and _has_role(user, 'reduce-input', side, index)))
                if len(sinks) >= 2:
                    counts['fanout-sink'] += 1
                    add(op['id'], 'fanout-sink-frontier', sinks)

        # Coordinate producers feeding connected dots or one reduction.
        # Scalar results do not join independent tensor-compute phases.
        compute = {op['id']: op for op in self.catalog['operations']
                   if op.get('kind') in ('coupled-compute', 'reduction-input')}
        groups = {key: {key} for key in compute}
        for key, op in compute.items():
            if op.get('kind') != 'coupled-compute':
                continue
            for value in data_ports(op, 'mma-result'):
                for other in self._forward_ops(value.get('value_id'),
                        lambda user, side, index: user.get('kind') == 'coupled-compute'):
                    merged = groups[key] | groups[other]
                    for member in merged:
                        groups[member] = merged
        self.structural_cohorts = []
        visited = set()
        for group in groups.values():
            fixed = tuple(sorted(group))
            if fixed in visited:
                continue
            visited.add(fixed); producers = []
            for key in fixed:
                op = compute[key]
                roles = ('mma-lhs', 'mma-rhs') if op['kind'] == 'coupled-compute' else ('reduce-input',)
                ports = [p for role in roles for p in data_ports(op, role)]
                if not ports:
                    ports = op.get('operands', ())[:2] if op['kind'] == 'coupled-compute' else op.get('operands', ())
                for port in ports:
                    if port.get('tensor'):
                        producers.extend(self._producer_loads(port.get('value_id')))
            producers = tuple(sorted(set(producers)))
            if len(producers) > 1:
                self.structural_cohorts.append((producers, fixed))
        counts['co-producer-corridors'] = len(self.structural_cohorts)
        return rules, counts

    def _policies_for_root(self, root):
        if self.graph.operations[root[0]].get('layout_mutable'):
            return (('structured:atomic-port-contract', PropagationPolicy(preserve_other_anchors=True)),)
        families = self._source_families(root) - {'natural-anchor'}
        if families == {'mma-replication-warp-step'}:
            # The measured boundary neighbour changes the selected dot's warp
            # split. Multiplying it by global/shared/chain/store compromises
            # invents a second experiment around every one-bit change.
            return (('structured:mma-replication-boundary',
                     PropagationPolicy(preserve_other_anchors=True)),)
        base = (('cross-anchor', PropagationPolicy()),)
        if self.late_pipeline:
            # A final-pipeline MMA source retains its actual global/shared
            # interfaces. Early memory sources already explore those sides.
            return (('retain-matrix-shared', PropagationPolicy(
                preserve_global_loads=True, preserve_blocked_shared_loads=True)),)
        # A boundary is a property of the source's corridor. Use its complete
        # interface, rather than making each overlapping motif an independent
        # optional boundary (and then expanding every result again below).
        union = tuple(sorted({op for _, preserve in self.structural_rules.get(root[0], ())
                              for op in preserve if op != root[0]}))
        extra = ((('structured:joint-boundary', PropagationPolicy(preserve_operations=union)),)
                 if union else ())
        if families and all(adapt_family(family).kind == SourceKind.MATRIX and adapt_family(family).parameters[:1] in {('load',), ('original',)} for family in families):
            # A coverage-oriented MMA source has one actual producer/chain
            # interface. Keep its joint boundary or propagate through it;
            # independent global/shared/next-dot frontier subsets add no
            # further source intent to this one matrix choice.
            return (base[0],) + ((('structured:mma-interface',
                PropagationPolicy(preserve_operations=union)),) if union else ())
        return base + extra

    def _independent_source(self, op, port, family, encoding=None):
        """Select ownership experiments, not every legal propagation arrival.

        Address/predicate-only loads have a native canonical interface and
        consumer projections. They remain in inference, but are not additional
        roots. Transport uses the Native scalar/32/64/128-bit endpoints and one natural widening;
        natural ownership and explicit field/compute contracts remain sources.
        This is a search policy, NOT physical equivalence or a claim that an
        omitted layout has the same performance as a retained layout.
        """
        if port.get('index_source') and op['id'] not in self.packing:
            return False
        descriptor = adapt_family(family)
        if descriptor.kind in (SourceKind.FOOTPRINT, SourceKind.NEIGHBOUR):
            # A one-bit neighbourhood of an arrival is not another primitive
            # source contract. Natural ownership, typed register grains, record
            # subgroups and actual compute/collective interfaces supply sources.
            # This keeps perturbations additive to their owning interfaces,
            # rather than multiplying an unconstrained neighbourhood by them.
            return False
        if descriptor.kind == SourceKind.RESOURCE and encoding is not None:
            if not self._resource_parent_is_source(op, port, encoding):
                return False
        if descriptor.kind == SourceKind.ORDERED:
            if not self._ordered_consumer_demand(port, encoding):
                # An ordered permutation is an independent source only at a
                # lane-order-sensitive consumer. Natural encodings and the
                # explicit register/lane/warp resource-boundary experiments
                # remain intact; arbitrary permutations are not width sources.
                return False
        if op.get('kind') == 'reduction-input' and str(port.get('element_type', '')).startswith(('i', 'u')):
            outputs = [p.get('value_id') for p in data_ports(op, 'reduce-result')]
            if outputs and all(self._metadata_only(value) for value in outputs):
                return False
        if (descriptor.kind in (SourceKind.TRANSPORT, SourceKind.TRANSPORT_ORDER) or
                descriptor.kind == SourceKind.RECORD and descriptor.parameters[:1] == ('memory',) and descriptor.grain is not None) and op['id'] not in self.packing:
            bits = port.get('element_bits')
            geometry = next((s.get('geometry', {}) for s in port.get('candidates', ())
                             if s['family'] == family and (encoding is None or s.get('encoding') == encoding)), {})
            grain = max(geometry.get('size_per_thread', (1,)))
            grains = {1, *(max(1, width // bits) for width in (32, 64, 128))} if bits else {1}
            if len(port.get('shape', ())) > 1:
                # Record/compute interfaces own intermediate multidimensional
                # grains. Independent transport retains scalar/full-width
                # ownership; complete templates can still request any of the
                # Native-validated 32/64-bit endpoints they actually need.
                grains = {1, max(1, 128 // bits)} if bits else {1}
            natural = port.get('geometry', {}).get('size_per_thread', ())
            if natural:
                grains.add(2 * max(natural))
            value = port.get('value_id')
            adjacent = [self.graph.operations[key[0]] for key in self.graph.uses.get(value, ())]
            producer = self.graph.definitions.get(value)
            if producer:
                adjacent.append(self.graph.operations[producer[0]])
            for edge in adjacent:
                if edge['name'] not in ('arith.extf', 'arith.truncf', 'tt.fp_to_fp'):
                    continue
                edge_bits = [p.get('element_bits', 0) for p in (*edge['operands'], *edge['results'])]
                widest = max(edge_bits, default=0)
                if widest and widest <= 128:
                    grains.add(max(1, 128 // widest))
            if bits and grain not in grains:
                return False
        return True

    def _ordered_consumer_demand(self, port, encoding):
        consumers = self._forward_ops(port.get('value_id'),
            lambda user, side, index: user.get('kind') == 'constrained-collective')
        if not consumers:
            return False
        physical = getattr(self, 'physical', None)
        target = physical.port_key(port, encoding) if physical is not None and encoding is not None else None
        if target is None or target[0] != 'physical':
            return True  # Unknown native evidence is not a pruning proof.
        component = self.dataflow.coordinate_component(port.get('value_id'))
        known = False
        for ident in consumers:
            user = self.graph.operations[ident]
            for role in ('gather-source', 'gather-index', 'scan-input'):
                for p in data_ports(user, role):
                    if p.get('shape') != port.get('shape') or not p.get('physical') or \
                            self.dataflow.coordinate_component(p.get('value_id')) != component:
                        continue
                    known = True
                    if ordered_physical_key(p['shape'], p['physical']) == target[1]:
                        return True
        # A permutation must serve an actual native consumer ownership demand,
        # rather than just occur somewhere upstream of a gather/scan.
        return not known

    def _resource_parent_is_source(self, op, port, encoding):
        """Recognize the native swap's parent without erasing any basis slot.

        Invert precisely the register/last-replica-warp swap and compare with
        supplied native Blocked parents, including the low-grain geometry.
        A known parent must itself be a primitive source. Unknown provenance
        remains eligible. This filters nested source experiments; it NEVER
        aliases the distinct parent/child physical layouts or parses encodings.
        """
        if len(port.get('shape', ())) != 2:
            return True
        child = self.physical.encodings.get((self.physical._domain(port), encoding))
        if child is None:
            return True
        registers, lanes, warps, blocks = child[1]
        if not warps or sum(bool(n) for n in warps[-1]) != 1:
            return True
        axis = next(i for i, n in enumerate(warps[-1]) if n)
        bit = warps[-1][axis]
        if bit & (bit - 1):
            return True
        known_parent = False
        for index, basis in enumerate(registers):
            if any(basis):
                continue
            previous_registers, previous_warps = list(registers), list(warps)
            previous_registers[index], previous_warps[-1] = warps[-1], basis
            previous = child[0], (tuple(previous_registers), lanes, tuple(previous_warps), blocks)
            for parent in (port, *port.get('candidates', ())):
                geometry = parent.get('geometry', {})
                order = geometry.get('order', ())
                grain = geometry.get('size_per_thread', ())
                if parent.get('encoding_kind') != 'blocked' or not parent.get('physical') or \
                        not order or len(grain) != 2 or order[0] != axis or grain[axis] != 2 * bit:
                    continue
                if ordered_physical_key(port['shape'], parent['physical']) != previous:
                    continue
                known_parent = True
                family = parent.get('family', 'natural-anchor')
                descriptor = adapt_family(family)
                bits = port.get('element_bits', 0)
                parent_grain = max(geometry.get('size_per_thread', (1,)))
                # Width endpoints and their ordered/resource neighbours are
                # different strategy axes. Intermediate 32/64-bit transport
                # is a primitive IO choice, not another independent resource
                # sweep. Natural ownership and full transport/compute grains
                # supply the finite one-step resource experiments.
                resource_origin = (parent['encoding'] == port.get('encoding') or
                    descriptor.kind == SourceKind.NATURAL or
                    bits and parent_grain * bits in (128, 256) or op['id'] in self.packing)
                if resource_origin and self._independent_source(op, port, family, parent['encoding']):
                    if not hasattr(self, 'resource_parents'):
                        self.resource_parents = {}
                    self.resource_parents[(op['id'], port.get('value_id'), encoding)] = parent['encoding']
                    return True
        return not known_parent

    @cached_property
    def all_value_uses(self):
        uses = {}
        for op in self.catalog['operations']:
            for index, p in enumerate(op['operands']):
                if p.get('value_id'):
                    uses.setdefault(p['value_id'], []).append((op, index))
        return uses

    def _metadata_only(self, value):
        """Prove an integer result is used only to address/predicate memory.

        Unknown calls, payload stores, numerical float casts and collectives
        stop the proof. Scalar as well as tensor SSA edges are inspected; SCF
        tensor channels come exclusively from the native dataflow relation.
        This determines proposal ownership, never mathematical equivalence.
        """
        pending = [value]
        seen = set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            pending.extend(self.dataflow.forward.get(current, ()))
            for user, index in self.all_value_uses.get(current, ()):
                if user.get('kind') == 'soft-memory':
                    if _has_role(user, 'store-value', 'operand', index):
                        return False
                    if any(_has_role(user, role, 'operand', index) for role in ('address', 'offsets', 'mask')):
                        continue
                    return False
                if user.get('name') in _CONTROL and self.dataflow.forward.get(current):
                    continue
                if user.get('kind') not in ('transfer', 'reduction-input'):
                    return False
                if any(str(p.get('element_type', p.get('type', ''))).startswith(('f', 'bf'))
                       for p in user['results']):
                    return False
                pending.extend(p.get('value_id') for p in user['results'] if p.get('value_id'))
        return True

    def _roots(self):
        """Only native source anchors, never every encoding in a port closure."""
        representatives = {}; coupled = {}; ordinals = {}
        for op in self.catalog['operations']:
            if self.deadline is not None:
                check_deadline(self.deadline)
            if self.late_pipeline and op['kind'] not in ('coupled-compute', 'soft-memory') and not op.get('layout_mutable'): continue
            if op['kind'] not in ('soft-memory', 'reduction-input', 'coupled-compute') and not op.get('layout_mutable'):
                continue
            ordinal = ordinals.get(op['kind'], 0); ordinals[op['kind']] = ordinal + 1
            for role in ('load-value', 'store-value', 'reduce-input', 'mma-result', 'atomic-value'):
                for ref in op.get('semantic_roles', {}).get(role, ()):
                    side, index = ref['side'], ref['index']
                    port = self.graph.port(op['id'], side, index)
                    if not port.get('tensor'): continue
                    sources = [(port['encoding'], 'natural-anchor')]
                    sources.extend((seed['encoding'], seed['family']) for seed in port.get('candidates', ())
                                   if seed['family'] != 'baseline')
                    sources.extend((item['request'][3], 'guided-' + family)
                                   for item in self.catalog.get('experience_requests', ())
                                   if tuple(item['request'][:3]) == (op['id'], side, index)
                                   for family in item.get('families', (item['family'],)))
                    for encoding, family in sources:
                        request = op['id'], side, index, encoding
                        source_intent = adapt_source(op, port, request, family, self.catalog.get('experience_requests', ()),
                            validated=encoding in self.closure.port_domains.get(request[:3], ()))
                        source_intent = replace(source_intent, origin=self.facts.source_origin(op['id']))
                        self.source_descriptors[(request, family)] = source_intent
                        if not self._independent_source(op, port, family, encoding):
                            omissions = self.statistics['source_family_omissions']
                            omissions['interface-owned:' + family] = omissions.get('interface-owned:' + family, 0) + 1
                            self.facts.omitted('source-domain', op['id'], owner='finite-source-policy', evidence=(family, encoding))
                            continue
                        if self.late_pipeline and op['kind'] == 'soft-memory' and adapt_family(family).kind != SourceKind.COMPUTE_AXIS:
                            continue
                        if adapt_family(family).kind in (SourceKind.MATRIX_BYTE, SourceKind.COORDINATE, SourceKind.METADATA):
                            continue  # These are joint interfaces, never independent per-port roots.
                        if not self._packing_source(op, port, family): continue
                        owned_memory = op['id'] in self.ownership['owned_loads'] or op['id'] in self.ownership['owned_stores']
                        if op['id'] in self.ownership['owned_reductions']:
                            continue  # The actual MMA parent owns this projection.
                        if owned_memory:
                            direction = adapt_family(family).kind in (SourceKind.ADDRESS_AXIS, SourceKind.COMPUTE_AXIS)
                            sibling = family == 'natural-anchor' and (op['id'], side, index) in self.sink_peers
                            if not direction and not sibling:
                                omissions = self.statistics['source_family_omissions']
                                omissions['compute-owned:' + family] = omissions.get('compute-owned:' + family, 0) + 1
                                self.facts.omitted('compute-owned-source', op['id'], evidence=(family, encoding))
                                continue
                        geometry = port.get('matrix_geometry', {})
                        if self.late_pipeline and encoding == port['encoding'] and geometry:
                            n = geometry['instruction_shape'][1]
                            tiles = geometry.get('tiles_per_warp', ())
                            if tiles: n *= tiles[1]
                            if port['shape'][1] <= n and geometry['warps_per_cta'][1] > 1:
                                continue  # Keep only the immutable original, not extra idle-column proposals.
                        if family == 'index-coalescing': continue  # One common metadata frontier, not per-index roots.
                        request = op['id'], side, index, encoding
                        # A seed is never a legal root until native inference
                        # has validated its complete, coupled configuration.
                        if encoding not in self.closure.port_domains.get(request[:3], ()): continue
                        parent_key = (op['id'], port.get('value_id'), encoding)
                        if parent_key in self.resource_parents:
                            source_intent = replace(source_intent, parent_request=(*request[:3], self.resource_parents[parent_key]),
                                                    transform=('register-warp-replica-exchange',),
                                                    parent_evidence='ordered-physical-inversion; parent source policy')
                            self.source_descriptors[(request, family)] = source_intent
                        recipe = family + ':' + op['kind'] + ':' + str(ordinal) + ':' + side + ':' + str(index)
                        self.statistics['root_requests'] += 1
                        # A basis match cannot prove identical propagation across distinct pins.
                        key = request
                        representative = representatives.get(key)
                        relation = self.inference.cache.get(request) if self.inference is not None else None
                        coupled_key = (op['id'], self.inference.relation_key(relation)) if relation is not None and \
                            op['kind'] in ('reduction-input', 'coupled-compute') else None
                        if representative is None and coupled_key is not None:
                            representative = coupled.get(coupled_key)
                        if representative is not None:
                            self.root_recipes[representative].add(recipe)
                            self.source_intents[representative].add(source_intent)
                            representatives[key] = representative
                            self.statistics['equivalent_roots'] += 1
                            continue
                        representatives[key] = request
                        if coupled_key is not None: coupled[coupled_key] = request
                        self.root_recipes.setdefault(request, set()).add(recipe)
                        self.source_intents.setdefault(request, set()).add(source_intent)
                        yield request, recipe

    def _cohort_policies(self, roots):
        if any(root[0] in self.ownership['owned_loads'] or root[0] in self.ownership['owned_stores'] for root in roots):
            return (('structured:compute-io-direction', PropagationPolicy(preserve_other_anchors=True)),)
        if any(any(adapt_family(family).kind == SourceKind.TERMINAL and adapt_family(family).parameters in {('projection', 'compact'), ('sibling', 'projection')}
                       for family in self._source_families(root)) for root in roots):
            return (('structured:terminal-projection', PropagationPolicy(preserve_other_anchors=True)),)
        fixed = tuple(sorted({op for root in roots
                              for _, boundary in self.structural_rules.get(root[0], ())
                              for op in boundary} - {root[0] for root in roots}))
        base = (('cross-anchor', PropagationPolicy()),)
        return base + ((('structured:coherent-boundary',
                         PropagationPolicy(preserve_operations=fixed)),) if fixed else ())

    def _distinct_policies(self, policies, roots):
        # Identical effective boundary sets are one propagation, with all
        # recipe aliases retained. This is not a first-N candidate cutoff.
        root_ids = {root[0] for root in roots}
        cache = getattr(self, '_policy_boundary_cache', None)
        if cache is None:
            self._policy_boundary_cache = cache = {}
        unique = {}
        for name, policy in policies:
            if policy not in cache:
                cache[policy] = frozenset(op['id'] for op in self.catalog['operations']
                                         if preserves_operation(op, policy))
            key = cache[policy] - root_ids, policy.preserve_ports
            if key in unique:
                unique[key][0].append(name)
                self.statistics['equivalent_policies'] += 1
            else:
                unique[key] = ([name], policy)
        return tuple((tuple(names), policy) for names, policy in unique.values())

    def _joint_producer_roots(self):
        if self.late_pipeline:
            return
        by_family = {}
        for root, _ in self.roots:
            for family in self._source_families(root):
                if adapt_family(family).kind in (SourceKind.TRANSPORT, SourceKind.TRANSPORT_ORDER, SourceKind.FOOTPRINT):
                    by_family.setdefault(family, {}).setdefault(root[0], set()).add(root)
        for producers, consumers in self.structural_cohorts:
            if set(consumers) & (set(self.ownership['matrix_roots']) | set(self.ownership['partial_sum_roots'])):
                continue  # These parents already define their joint input ownership.
            for family, available in sorted(by_family.items()):
                if adapt_family(family).kind not in (SourceKind.TRANSPORT, SourceKind.FOOTPRINT):
                    continue
                # One unambiguous validated native request per producer.
                selected = [next(iter(available[op])) for op in producers
                            if op in available and len(available[op]) == 1]
                if len(selected) < 2:
                    continue
                if len({tuple(self.graph.port(*root[:3])['shape']) for root in selected}) != 1:
                    continue  # A shared element count is not a shared coordinate axis.
                if consumers and all(op in self.scalar_sum_stages for op in consumers) and \
                        adapt_family(family).kind == SourceKind.TRANSPORT and adapt_family(family).grain is not None:
                    width = adapt_family(family).grain
                    bits = {self.scalar_sum_stages[op][-1] for op in consumers}
                    source_bits = [self.graph.port(*root[:3]).get('element_bits') for root in selected]
                    if len(bits) == 1 and next(iter(bits)) <= 128 and all(n and n <= 128 for n in source_bits) and (width == max(1, 128 // next(iter(bits))) or
                            all(width == max(1, 128 // n) for n in source_bits)):
                        # The complete scalar-stage interfaces below contain
                        # these producer pins AND the natural compute contract.
                        # Do not reopen every individual sum's partial IO cut.
                        omissions = self.statistics['ownership_source_omissions']
                        omissions['typed-scalar-stage-interface-owner'] = omissions.get('typed-scalar-stage-interface-owner', 0) + 1
                        continue
                order_family = family.replace('memory-register-group-', 'memory-register-order-')
                ordered = by_family.get(order_family, {})
                variants = [('matched-grain', selected)]
                changed = [next(iter(ordered[root[0]]))
                           if len(ordered.get(root[0], ())) == 1 else root for root in selected]
                if changed != selected:
                    variants.append(('transpose-register-order', changed))
                for relation, requests in variants:
                    fixed = tuple(sorted(set(consumers) | (set(producers) - {r[0] for r in requests})))
                    self.statistics['co_producer_proposals'] += 1
                    yield self._proposal(requests[0], tuple(requests[1:]),
                           ('coherent:co-producer:' + family + ':' + relation,),
                           (('structured:co-producer', PropagationPolicy(preserve_operations=fixed)),),
                           strategy='co-producer', parameters=(adapt_family(family), relation))

    def _native_transport_group(self, family, ports):
        """Resolve each ambiguous supplier against its own original parent."""
        if (not self.late_pipeline or self.catalog.get('num_warps') != self.original_wave
                or sum(len(options) > 1 for options in ports.values()) < 2):
            return ()
        matches = {}
        for item in self.catalog.get('experience_requests', ()):
            request = tuple(item['request'])
            key = request[:3]
            if request not in ports.get(key, ()):
                continue
            local = (*key, self.graph.port(*key)['encoding'])
            if any(source.get('family') == family.removeprefix('guided-') and
                   tuple(source.get('parent_request') or ()) == local
                   for source in item.get('native_sources', ())):
                matches.setdefault(key, set()).add(request)
        if any(len(matches.get(key, ())) != 1 for key in ports):
            return ()
        return tuple(next(iter(matches[key])) for key in ports)

    def _compute_transport_roots(self):
        """A matrix consumer's coordinate direction at its real transport edge.

        All same-storage/typed pipeline copies share the intent. Their LDS
        initializers/stores follow explicitly, while matrix operands and the
        allocation descriptors retain their original contracts.
        """
        families = {}
        instruction_warps = {tuple(p.get('matrix_geometry', {}).get('warps_per_cta', ()))
                             for ident in self.ownership['matrix_roots']
                             for p in data_ports(self.graph.operations[ident], 'mma-result')}
        instruction_owns_warps = len(instruction_warps) == 1 and bool(next(iter(instruction_warps)))
        for root, _ in self.roots:
            for family in self._source_families(root):
                if adapt_family(family).kind == SourceKind.COMPUTE_AXIS:
                    if instruction_owns_warps and adapt_family(family).kind == SourceKind.COMPUTE_AXIS and adapt_family(family).parameters[:1] == ('warp',):
                        # _matrix_consumer_interfaces already derives this
                        # warp sharing from the actual selected instruction.
                        # Direction and lane-balance remain transport sources.
                        continue
                    families.setdefault(family, {}).setdefault(root[:3], set()).add(root)
        groups = []
        for family, ports in families.items():
            common = [next(iter(values)) for values in ports.values() if len(values) == 1]
            ambiguous = [root for values in ports.values() if len(values) > 1 for root in sorted(values)]
            # One kernel strategy coordinates all unambiguous transport sites.
            # An ambiguous site supplies explicit alternatives, not a product
            # over all other ambiguous sites. Every request still has its own
            # native coupled relation and storage/SCF verification.
            if ambiguous:
                groups.extend(('compute-transport', [*common, root]) for root in ambiguous)
                # A closure can bring another load's geometry to every
                # supplier. Try one diagonal through the actual native
                # parents in addition to the individual site experiments.
                native = self._native_transport_group(family, ports)
                if native:
                    groups.append(('native-axis-transport', native))
            elif common:
                groups.append(('compute-transport', common))
        for strategy, roots in groups:
            requests = list(roots)
            for root in roots:
                p = self.graph.port(*root[:3])
                stores = self._forward_ops(p.get('value_id'),
                    lambda op, side, index: _has_role(op, 'store-value', side, index))
                for ident in stores:
                    op = self.graph.operations[ident]
                    if not op.get('semantic_roles', {}).get('shared-destination'):
                        continue
                    for ref in op['semantic_roles']['store-value']:
                        q = self.graph.port(ident, ref['side'], ref['index'])
                        key = ident, ref['side'], ref['index']
                        if q.get('shape') == p.get('shape') and root[3] in self.closure.port_domains.get(key, ()):
                            requests.append((*key, root[3]))
            requests = list(dict.fromkeys(requests))
            families = tuple(sorted({f for root in roots for f in self.root_recipes[root]}))
            yield self._proposal(requests[0], tuple(requests[1:]),
                   tuple('coherent:' + strategy + ':' + f for f in families),
                   (('structured:' + strategy, PropagationPolicy(preserve_other_anchors=True)),),
                   kind=TemplateKind.MATRIX, strategy=strategy, closed=True)

    @cached_property
    def scalar_sum_stages(self):
        return self.facts.scalar_sum_stages

    def _endpoint_at_grain(self, operation, side, index, grain):
        """An existing complete Native relation, never a guessed encoding."""
        port = self.graph.port(operation, side, index)
        key = operation, side, index
        choices = {}
        for encoding in self.closure.port_domains.get(key, ()):
            request = (*key, encoding)
            if request not in self.inference.cache:
                continue
            geometry = self.physical.geometries.get((self.physical._domain(port), encoding))
            kind = self.physical.kinds.get((self.physical._domain(port), encoding))
            if geometry is None:
                # Blocked attribute geometry is independent of element type.
                # We use it only to choose an already validated typed request;
                # it never supplies cross-dtype physical equality evidence.
                evidence = [(domain, value) for (domain, enc), value in self.physical.geometries.items()
                            if enc == encoding and domain[0] == tuple(port.get('shape', ()))]
                if evidence:
                    domain, geometry = evidence[0]
                    kind = self.physical.kinds.get((domain, encoding))
            if kind != 'blocked' or not geometry or max(geometry.get('size_per_thread', (0,))) != grain:
                continue
            choices.setdefault(self.physical.request_key(request), request)
        if len(choices) > 1:
            canonical = {seed['encoding'] for seed in port.get('candidates', ())
                         if adapt_family(seed['family']).kind == SourceKind.TRANSPORT and
                         adapt_family(seed['family']).grain == grain}
            choices = {key: request for key, request in choices.items() if request[3] in canonical}
        if len(choices) != 1:
            return None
        request = next(iter(choices.values()))
        if request not in self.source_intents:
            family = 'natural-anchor' if request[3] == port['encoding'] else next((
                seed['family'] for seed in port.get('candidates', ()) if seed['encoding'] == request[3]), None)
            if family:
                intent = replace(adapt_source(self.graph.operations[operation], port, request, family,
                    self.catalog.get('experience_requests', ()), validated=True), nature=SourceNature.INTERFACE_ENDPOINT)
            else:
                intent = SourceIntent(request, FamilyDescriptor(
                    SourceKind.TRANSPORT if self.graph.operations[operation]['kind'] == 'soft-memory' else SourceKind.REDUCTION,
                    ('closure-grain', str(grain))),
                    geometry=frozen(geometry), role='interface-endpoint', qualification='validated-complete-native-relation',
                    nature=SourceNature.INTERFACE_ENDPOINT, proof_origin='frozen-native-closure')
            self.source_intents[request] = {intent}
            self.source_descriptors[(request, intent.native_family)] = intent
            self.root_recipes[request] = {'closure-endpoint:logical-grain-' + str(grain)}
        return request

    def _collective_transport_roots(self):
        """Close actual scan/gather IO endpoints as one finite strategy.

        Index-only loads stay out of the independent source domain. Their
        consumer can nevertheless vary its complete, Native-validated IO
        interface; metadata ownership does not freeze a scan to scalar grain.
        """
        if self.late_pipeline:
            return
        def memory(op, role):
            return op.get('kind') == 'soft-memory' and op.get('semantic_roles', {}).get(role) and not (
                op.get('semantic_roles', {}).get('shared-source') or
                op.get('semantic_roles', {}).get('shared-destination') or
                any(p.get('pointer_address_space') == 3 for p in op.get('operands', ())))
        for collective in self.catalog['operations']:
            if collective.get('kind') != 'constrained-collective':
                continue
            loads, stores = set(), set()
            for role in ('scan-input', 'gather-source', 'gather-index'):
                for port in data_ports(collective, role):
                    loads.update(self.dataflow.producers(port.get('value_id'),
                        lambda op, side, index: memory(op, 'load-value') and _has_role(op, 'load-value', side, index)))
            for port in collective.get('results', ()):
                if port.get('tensor'):
                    stores.update(self.dataflow.consumers(port.get('value_id'),
                        lambda op, side, index: memory(op, 'store-value') and _has_role(op, 'store-value', side, index)))
            sites = tuple((ident, ref['side'], ref['index'])
                for idents, role in ((loads, 'load-value'), (stores, 'store-value'))
                for ident in sorted(idents) for ref in self.graph.operations[ident].get('semantic_roles', {}).get(role, ()))
            if not loads or not stores:
                continue
            widths = {adapt_family(seed['family']).grain for key in sites
                      for seed in self.graph.port(*key).get('candidates', ())
                      if adapt_family(seed['family']).kind in (SourceKind.TRANSPORT, SourceKind.METADATA)}
            for width in sorted(width for width in widths if width):
                roots = tuple(self._endpoint_at_grain(*key, width) for key in sites)
                if any(root is None for root in roots):
                    continue
                yield self._proposal(roots[0], roots[1:], ('coherent:collective-transport-grain-' + str(width),),
                    (('structured:collective-transport', PropagationPolicy(preserve_other_anchors=True)),),
                    kind=TemplateKind.COLLECTIVE, strategy='collective-transport', closed=True,
                    fallback=True, parameters=(_short_name(collective), width), coordination_sources=())

    def _typed_stage_roots(self):
        """Dtype-derived interfaces for complete scalar-reduction stages.

        IO at the accumulator transport grain with canonical sums, or natural
        accumulator transport with a terminal-dtype transport grain. A load
        shared by both stages remains in the compute stage; conflicting uses
        require edge conversions rather than a fictitious second SSA value.
        Natural compute with uniform or per-dtype IO closes the independent
        producer subexperiments without a Cartesian product across sums.
        """
        if self.late_pipeline:
            return
        by_family = {}
        sums = {}
        for root, _ in self.roots:
            for family in self._source_families(root):
                by_family.setdefault(family, {}).setdefault(root[0], set()).add(root)
            op = self.graph.operations[root[0]]
            p = self.graph.port(*root[:3])
            if op['id'] not in self.scalar_sum_stages or root[1] != 'operand':
                continue
            parent, region, block, shape, bits = self.scalar_sum_stages[op['id']]
            key = parent, region, block, bits
            sums.setdefault(key, {})[op['id']] = p
        def pick(op, family):
            values = by_family.get(family, {}).get(op, ())
            return next(iter(values)) if len(values) == 1 else None
        for stage, reductions in sums.items():
            bits = stage[3]
            if not bits or bits > 128:
                continue
            grain = max(1, 128 // bits)
            inputs = set()
            components = {self.dataflow.component(p.get('value_id')) for p in reductions.values()}
            for op in reductions:
                for p in data_ports(self.graph.operations[op], 'reduce-input'):
                    inputs.update(self._producer_loads(p.get('value_id')))
            io = []
            typed_io = []
            terminals = []
            io_ports = []
            for op in self.catalog['operations']:
                roles = op.get('semantic_roles', {})
                if op.get('kind') != 'soft-memory' or roles.get('shared-source') or roles.get('shared-destination'):
                    continue
                if any(p.get('pointer_address_space') == 3 for p in op.get('operands', ())):
                    continue
                for role in ('load-value', 'store-value'):
                    for p in data_ports(op, role):
                        if self.dataflow.component(p.get('value_id')) not in components or not str(p.get('element_type', '')).startswith(('f', 'bf')):
                            continue
                        ref = next(ref for ref in op['semantic_roles'][role]
                                   if self.graph.port(op['id'], ref['side'], ref['index']) is p)
                        io_ports.append((op['id'], ref['side'], ref['index']))
                        r = pick(op['id'], 'memory-register-group-' + str(grain))
                        if r is not None:
                            io.append(r)
                        native_io = pick(op['id'], 'memory-register-group-' + str(max(1, 128 // p['element_bits'])))
                        if native_io is not None:
                            typed_io.append(native_io)
                        if role == 'store-value':
                            output_grain = max(1, 128 // p['element_bits'])
                            terminal = pick(op['id'], 'memory-register-group-' + str(output_grain))
                            if terminal is not None:
                                terminals.append(terminal)
                                for load in self._producer_loads(p.get('value_id')):
                                    if load not in inputs:
                                        r = pick(load, 'memory-register-group-' + str(output_grain))
                                        if r is not None:
                                            terminals.append(r)
            canonical = [pick(op, 'reduction-scalar-input') for op in reductions]
            compute = [pick(op, 'reduction-register-vector-128') for op in reductions]
            natural = [pick(op, 'natural-anchor') for op in reductions]
            for family in ('natural-anchor', 'reduction-scalar-input',
                           'reduction-register-vector-128', 'reduction-register-vector-256'):
                selected = [pick(op, family) for op in reductions]
                if any(root is None for root in selected):
                    continue
                yield self._proposal(selected[0], tuple(selected[1:]), ('coherent:typed-stage:compute-only:' + family,),
                       (('structured:typed-stage', PropagationPolicy(preserve_other_anchors=True)),),
                       kind=TemplateKind.COLLECTIVE, strategy='scalar-stage-compute', closed=True, fallback=True, parameters=(adapt_family(family),))
            compute_inputs = [pick(op, 'memory-register-group-' + str(grain)) for op in sorted(inputs)]
            compute_inputs = [r for r in compute_inputs if r is not None]
            for name, selected, frontiers in [('io-grain-canonical-sums', canonical, io),
                                               ('io-grain-canonical-boundary', compute, io),
                                               ('compute-grain-terminal-dtype', compute, [*compute_inputs, *terminals]),
                                               ('io-grain-natural-compute', natural, io),
                                               ('dtype-grain-natural-compute', natural, typed_io)]:
                if not frontiers or any(r is None for r in selected):
                    continue
                roots = list(dict.fromkeys([*selected, *frontiers]))
                yield self._proposal(roots[0], tuple(roots[1:]), ('coherent:typed-stage:' + name,),
                       (('structured:typed-stage', PropagationPolicy(preserve_other_anchors=True)),),
                       kind=TemplateKind.COLLECTIVE, strategy='scalar-stage-io', closed=True,
                       canonical_sums=name == 'io-grain-canonical-boundary', parameters=(name,))
            # A large row and shorter scalar stages can share a kernel.
            # Hold the small stages' reduction order fixed and decouple the
            # longest sum from the packet width on its own payload.
            lengths = {info[3][0] for info in self.scalar_sum_stages.values()}
            largest = (max(lengths),)
            if (len(lengths) > 1 and self.catalog['num_warps'] == self.original_wave and
                    self.catalog.get('structural_mode') == 'identity' and all(canonical) and
                    all(tuple(p.get('shape', ())) == largest for p in reductions.values())):
                stream = [p for p in io_ports if tuple(self.graph.port(*p).get('shape', ())) == largest]
                if {p[1] for p in stream} == {'operand', 'result'}:
                    for width in sorted({1, max(1, grain//2), grain*2}):
                        packets = [self._endpoint_at_grain(*pin, width) for pin in stream]
                        if not all(packets):
                            continue
                        roots = tuple(dict.fromkeys((*canonical, *packets)))
                        yield self._proposal(roots[0], roots[1:], ('coherent:typed-stage:scalar-stream',),
                            (('structured:typed-stage', PropagationPolicy(preserve_other_anchors=True)),),
                            kind=TemplateKind.COLLECTIVE, strategy='scalar-stage-io', closed=True,
                            parameters=('scalar-stream', width), coordination_sources=())

            # One logical register grain across the complete, actually linked
            # IO/compute stage. The finite domain comes from Native transport
            # primitives (32/64/128 bits and one natural widening), not an
            # endpoint product. Every site keeps its own typed encoding.
            grains = {adapt_family(seed['family']).grain for key in io_ports
                      for seed in self.graph.port(*key).get('candidates', ())
                      if adapt_family(seed['family']).kind == SourceKind.TRANSPORT and adapt_family(seed['family']).grain}
            for width in sorted(grains):
                mixed_wave_coverage = any(p['shape'][0] >= self.catalog.get('wave_size', 64)
                                          for p in reductions.values())
                def endpoint(key):
                    port = self.graph.port(*key)
                    if mixed_wave_coverage and len(port.get('shape', ())) == 1 and port['shape'][0] < self.catalog.get('wave_size', 64):
                        natural = (*key, port['encoding'])
                        return natural if natural in self.inference.cache else None
                    return self._endpoint_at_grain(*key, width)
                endpoints = [endpoint(key) for key in io_ports]
                compute_endpoints = [endpoint((op, 'operand', 0)) for op in reductions]
                if not endpoints or any(request is None for request in (*endpoints, *compute_endpoints)):
                    continue
                roots = tuple(dict.fromkeys((*compute_endpoints, *endpoints)))
                yield self._proposal(roots[0], roots[1:], ('coherent:typed-stage:uniform-logical-grain-' + str(width),),
                    (('structured:typed-stage', PropagationPolicy(preserve_other_anchors=True)),),
                    kind=TemplateKind.COLLECTIVE, strategy='scalar-stage-uniform-grain', closed=True,
                    fallback=True, parameters=(width,), coordination_sources=())

    def _canonical_sum_frontier(self, specification, roots):
        selected = {r[0] for r in roots if self.graph.operations[r[0]].get('kind') == 'reduction-input'}
        requests = []
        for root, _ in self.roots:
            if root[0] in selected and 'reduction-scalar-input' in self._source_families(root):
                requests.append(root)
        return self._replay_frontier(specification, requests, freeze_others=True) if requests else None

    def _atomic_joint_roots(self):
        """Shared integer updates and the stores addressed by their returns.

        The complete typed update graph is one strategy domain. Return-value
        uses determine its storage interface, rather than another independent
        scope around every copy of the same update protocol.
        Every unrelated global/collective endpoint remains explicitly fixed.
        """
        def return_consumers(op, shape):
            pending = [p.get('value_id') for p in data_ports(op, 'atomic-result')]
            visited = set(); stores = set()
            while pending:
                value = pending.pop()
                if not value or value in visited:
                    continue
                visited.add(value)
                pending.extend(self.dataflow.forward.get(value, ()))
                for ident, side, index in self.graph.uses.get(value, ()):
                    user = self.graph.operations[ident]
                    roles = user.get('semantic_roles', {})
                    if roles.get('store-value'):
                        shared = bool(roles.get('shared-destination') or any(
                            p.get('pointer_address_space') == 3 for p in user['operands']))
                        if shared and any(p.get('shape') == shape for p in data_ports(user, 'store-value')):
                            stores.add(ident)
                    elif self.dataflow.transferable(user) or _short_name(user) == 'addptr':
                        pending.extend(p.get('value_id') for p in user['results'] if p.get('tensor'))
            return stores

        from .coordinates import CoordinateIndex
        coordinates = CoordinateIndex(self.catalog)
        groups = {}
        counter_sources = {}
        for root, _ in self.roots:
            op = self.graph.operations[root[0]]
            if not op.get('layout_mutable'):
                continue
            source_families = self._source_families(root)
            field = 'atomic-field-subgroup' in source_families
            returned = any(self.graph.uses.get(p.get('value_id')) for p in data_ports(op, 'atomic-result'))
            if not returned and self.catalog.get('wave_size') == 64:
                sources = counter_sources.setdefault(root[:3], {})
                for family in source_families:
                    sources.setdefault(family, []).append(root)
            if self.late_atomic_available and source_families <= {
                    'natural-anchor', 'atomic-field-subgroup', 'atomic-producer-interface'}:
                # Producer ownership is a source-SSA interface; field ownership
                # is a final shared-storage interface. Their owning phases
                # supply the native contracts, rather than multiplying both
                # complete strategies by both planning snapshots.
                omitted = self.late_pipeline and not field or not self.late_pipeline and source_families == {'atomic-field-subgroup'}
                if omitted:
                    counts = self.statistics['ownership_source_omissions']
                    counts['atomic-protocol-phase-owner'] = counts.get('atomic-protocol-phase-owner', 0) + 1
                    continue
            p = self.graph.port(*root[:3])
            domain = (tuple(p.get('shape', ())), p.get('element_type'), self.physical.port_key(p, root[3]))
            # Shared allocations remain distinct native memory operations;
            # adopting one ownership strategy does not alias their storage.
            scopes = [('kernel',)]
            if field and not returned:
                # Histogram updates have no returned-ticket address contract.
                # Keep their complete field interface independently of the
                # returned scatter protocol. This is a semantic subprotocol,
                # not an arbitrary allocation/operation subset.
                scopes.append(('histogram',))
            for scope in scopes:
                groups.setdefault((scope, domain), []).append(root)
        emitted = set()
        for roots in groups.values():
            roots = list({r[0]: r for r in roots}.values())
            key = tuple(sorted(roots))
            if key in emitted:
                continue
            emitted.add(key)
            shape = self.graph.port(*roots[0][:3]).get('shape')
            encoding = roots[0][3]
            stores = set()
            for r in roots:
                stores.update(return_consumers(self.graph.operations[r[0]], shape))
            charts = set()
            for r in roots:
                for result in data_ports(self.graph.operations[r[0]], 'atomic-result'):
                    chart = coordinates.axes(result.get('value_id'))
                    if len(chart) == len(shape) and all(coordinates.known(a) for a in chart):
                        charts.add(chart)
            coordinate_stores = set(stores)
            payloads = []
            for other in self.catalog['operations']:
                roles = other.get('semantic_roles', {})
                shared = bool(roles.get('shared-destination') or roles.get('shared-source') or any(
                    p.get('pointer_address_space') == 3 for p in other['operands']))
                for role in ('store-value', 'load-value'):
                    for ref in roles.get(role, ()):
                        p = self.graph.port(other['id'], ref['side'], ref['index'])
                        if p.get('shape') != shape:
                            continue
                        chart = coordinates.memory_axes(other, p)
                        if chart not in charts:
                            continue
                        if shared and role == 'store-value':
                            coordinate_stores.add(other['id'])
                        elif not shared and role == 'load-value' and str(p.get('element_type', '')).startswith(('f', 'bf')):
                            payloads.append((other['id'], ref['side'], ref['index']))
            requests = []
            coordinate_requests = []
            for ident in sorted(coordinate_stores):
                for ref in self.graph.operations[ident].get('semantic_roles', {}).get('store-value', ()):
                    p = self.graph.port(ident, ref['side'], ref['index'])
                    key = ident, ref['side'], ref['index']
                    if p.get('shape') == shape and encoding in self.closure.port_domains.get(key, ()):
                        coordinate_requests.append((*key, encoding))
                        if ident in stores:
                            requests.append((*key, encoding))
            recipes = tuple(sorted({f for r in roots for f in self.root_recipes[r]}))
            policy = (('structured:atomic-region', PropagationPolicy(preserve_other_anchors=True)),)
            if coordinate_requests:
                yield self._proposal(roots[0], tuple([*roots[1:], *coordinate_requests]),
                       tuple('coherent:atomic-coordinate-stores:' + f for f in recipes), policy,
                       kind=TemplateKind.PROTOCOL, strategy='atomic-coordinate-stores', closed=True)
                if stores:
                    for pins in _split_atomic_protocol(roots, counter_sources, self._source_families):
                        names = sorted({f for r in pins for f in self.root_recipes[r]})
                        yield self._proposal(pins[0], (*pins[1:], *coordinate_requests),
                              tuple('coherent:atomic-count-scatter:' + f for f in names), policy,
                              kind=TemplateKind.PROTOCOL, strategy='atomic-count-scatter', closed=True)
                # A payload may retain an existing *consumer* ownership while
                # the histogram and selection sinks use a field subgroup.
                # Only actual natural atomic interfaces supply these layouts.
                alternatives = {p['encoding'] for op in self.catalog['operations'] if op.get('layout_mutable')
                                for p in data_ports(op, 'atomic-value') if p.get('shape') == shape}
                for layout in sorted(alternatives):
                    producers = [(*key, layout) for key in payloads
                                 if layout in self.closure.port_domains.get(key, ())]
                    if producers and len(producers) == len(payloads):
                        yield self._proposal(roots[0], tuple([*roots[1:], *coordinate_requests, *producers]),
                               tuple('coherent:atomic-payload-interface:' + f for f in recipes), policy,
                       kind=TemplateKind.PROTOCOL, strategy='atomic-payload-interface', closed=False)
            else:
                yield self._proposal(roots[0], tuple([*roots[1:], *requests]),
                       tuple('coherent:atomic-region:' + f for f in recipes), policy,
                       kind=TemplateKind.PROTOCOL, strategy='atomic-region', closed=True)

    def _region_joint_roots(self):
        """Coordinate a finite strategy on independent, typed graph regions.

        These groups are simultaneous choices, NOT value/alias equivalences.
        Every member retains its own address, mask, SSA and control fields.
        """
        if self.late_pipeline:
            return
        # Multiple complete sums in the same structured phase can share a
        # reduction-input strategy while retaining their independent IO grain.
        reductions = {}
        for root, _ in self.roots:
            op = self.graph.operations[root[0]]
            if root in getattr(self, '_owned_scalar_requests', ()):
                continue  # The complete scalar-stage domain owns these sums.
            if op.get('kind') != 'reduction-input':
                continue
            port = self.graph.port(*root[:3])
            if root[1] != 'operand' or len(port.get('shape', ())) != 1:
                continue
            if any(p.get('tensor') and any(n != 1 for n in p.get('shape', ()))
                   for p in op.get('results', ())):
                continue
            # Combiner and enclosing control domain are semantic boundaries;
            # tensor shape alone is not a reduction-cohort identity.
            body = self.facts.collective_bodies[op['id']]
            if body != ('arith.addf', 'tt.reduce.return'):
                continue
            key = (op.get('parent_id'), op.get('parent_region'), op.get('parent_block'),
                   tuple(port['shape']), port.get('element_type'), body,
                   self.physical.port_key(port, root[3]))
            reductions.setdefault(key, []).append(root)
        for roots in reductions.values():
            by_op = {r[0]: r for r in roots}
            roots = list(by_op.values())
            if len(roots) < 2:
                continue
            recipes = tuple(sorted({recipe for r in roots for recipe in self.root_recipes[r]}))
            yield self._proposal(roots[0], tuple(roots[1:]),
                   tuple('coherent:full-reduction-region:' + recipe for recipe in recipes),
                   (('structured:reduction-region-retain-io',
                     PropagationPolicy(preserve_global_loads=True, preserve_stores=True)),),
                   kind=TemplateKind.COLLECTIVE, strategy='reduction-region')

        # A same-shape, same-dtype load -> pointwise -> store path supplies a
        # transport region. Distinct buffers may adopt one strategy together;
        # no common tensor consumer is required and no storage is merged.
        regions = {}
        for op in self.catalog['operations']:
            if op.get('kind') != 'soft-memory' or op.get('semantic_roles', {}).get('shared-destination'):
                continue
            if any(p.get('pointer_address_space') == 3 for p in op.get('operands', ())):
                continue
            for port in data_ports(op, 'store-value'):
                loads = self._producer_loads(port.get('value_id'))
                if len(loads) != 1:
                    continue
                load = self.graph.operations[loads[0]]
                inputs = list(data_ports(load, 'load-value'))
                if len(inputs) != 1 or inputs[0].get('shape') != port.get('shape') or \
                        inputs[0].get('element_type') != port.get('element_type'):
                    continue
                if len(port.get('shape', ())) != 1 or port.get('shape', [1])[0] <= 1:
                    continue
                key = (op.get('parent_id'), op.get('parent_region'), op.get('parent_block'),
                       tuple(port['shape']), port.get('element_type'))
                regions.setdefault(key, []).append((load['id'], op['id']))
        by_family = {}
        for root, _ in self.roots:
            for family in self._source_families(root):
                if adapt_family(family).kind == SourceKind.TRANSPORT:
                    by_family.setdefault(family, {}).setdefault(root[0], set()).add(root)
        for members in regions.values():
            members = sorted(set(members))
            if len(members) < 2 or len({load for load, _ in members}) < 2:
                continue
            loads = sorted({load for load, _ in members})
            stores = sorted({store for _, store in members})
            operations = loads + stores
            scalar = by_family.get('memory-register-group-1', {})
            scalar_inputs = [next(iter(scalar[op])) for op in loads
                             if len(scalar.get(op, ())) == 1]
            for family, available in sorted(by_family.items()):
                if not all(len(available.get(op, ())) == 1 for op in operations):
                    continue
                roots = [next(iter(available[op])) for op in operations]
                yield self._proposal(roots[0], tuple(roots[1:]),
                       ('coherent:transport-region:' + family,),
                       (('structured:transport-region', PropagationPolicy(preserve_other_anchors=True)),),
                       strategy='transport-region', parameters=(adapt_family(family),))
                # A terminal has its own address/stride contract. Canonical
                # producers plus ONE changed terminal are a boundary intent,
                # not the Cartesian product of all endpoint widths.
                if len(scalar_inputs) != len(loads) or family == 'memory-register-group-1':
                    continue
                for store in stores:
                    terminal = next(iter(available[store]))
                    roots = [*scalar_inputs, terminal]
                    yield self._proposal(roots[0], tuple(roots[1:]),
                           ('coherent:transport-terminal:' + family,),
                           (('structured:transport-terminal', PropagationPolicy(preserve_other_anchors=True)),),
                       strategy='transport-terminal', parameters=(adapt_family(family),))

    @cached_property
    def coordinate_projection_templates(self):
        from .coordinates import CoordinateIndex
        coordinates = CoordinateIndex(self.catalog)
        projections = {}
        for relation in self.closure.local_configurations:
            for config in relation['configurations']:
                op = self.graph.operations[config['id']]
                if op['name'] != 'tt.expand_dims' or len(config['operands']) != 1 or len(config['results']) != 1:
                    continue
                p = op['operands'][0]
                axes = coordinates.axes(p.get('value_id'))
                if len(p.get('shape', ())) != 1 or len(axes) != 1 or not coordinates.known(axes[0]):
                    continue
                projections.setdefault((config['results'][0], axes[0]), set()).add(config['operands'][0])
        narrow = []
        parents = {}
        for op in self.catalog['operations']:
            roles = op.get('semantic_roles', {})
            for role in ('load-value', 'store-value', 'reduce-input', 'mma-result'):
                for ref in roles.get(role, ()):
                    p = self.graph.port(op['id'], ref['side'], ref['index'])
                    key = op['id'], ref['side'], ref['index']
                    if not self._independent_source(op, p, 'natural-anchor', p.get('encoding')):
                        continue  # Metadata cannot reopen a payload interface as a parent.
                    shape = p.get('shape', ())
                    memory = role in ('load-value', 'store-value')
                    if memory and (roles.get('shared-source') or roles.get('shared-destination') or any(
                            q.get('pointer_address_space') == 3 for q in op['operands'])):
                        continue
                    axes = coordinates.memory_axes(op, p) if memory else coordinates.axes(p.get('value_id'))
                    if memory and len(shape) == 1 and len(axes) == 1 and coordinates.known(axes[0]) and \
                            str(p.get('element_type', '')).startswith(('f', 'bf')):
                        narrow.append((role, key, axes[0]))
                    if len(shape) != 2 or len(axes) != 2 or not all(coordinates.known(a) for a in axes) or axes[0] == axes[1]:
                        continue
                    for encoding in self.closure.port_domains.get(key, ()):
                        if not any((encoding, axis) in projections for axis in axes):
                            continue
                        parents.setdefault((encoding, axes), []).append(key)
        templates = []
        for (parent, axes), sources in parents.items():
            loads = []; stores = []
            for role, key, axis in narrow:
                if axis not in axes:
                    continue
                options = projections.get((parent, axis), ())
                if len(options) != 1:
                    continue
                encoding = next(iter(options))
                if encoding in self.closure.port_domains.get(key, ()):
                    (loads if role == 'load-value' else stores).append((*key, encoding))
            siblings = [tuple(q['request']) for q in self.catalog.get('experience_requests', ())
                        if q.get('projection_parent') == parent and
                        'terminal-sibling-projection' in q.get('families', (q['family'],)) and
                        q['request'][3] in self.closure.port_domains.get(tuple(q['request'][:3]), ())]
            if loads or stores:
                templates.append((parent, tuple(sources), tuple(loads), tuple(stores), tuple(siblings)))
        return tuple(templates)

    def _coordinate_projection_frontiers(self, specification, *, baseline=False):
        assignments = {op['id']: op for op in specification['operations']}
        emitted = set()
        for parent, sources, loads, stores, siblings in self.coordinate_projection_templates:
            active = [key for key in sources if assignments[key[0]]['operands' if key[1] == 'operand' else 'results'][key[2]] == parent]
            if not active:
                continue
            if not baseline and not any(self.graph.port(*key)['encoding'] != parent for key in active):
                continue
            # A derived parent supplies ONE complete coordinate interface.
            # The baseline also exposes its independent input endpoint: no
            # changed parent exists there to own the terminal decision.
            modes = [('loads-stores', (*loads, *stores))]
            if baseline:
                modes.insert(0, ('loads', loads))
            if siblings:
                modes.append(('loads-sibling-output', (*loads, *siblings)))
            for mode, requests in modes:
                changed = tuple(dict.fromkeys(r for r in requests if
                    assignments[r[0]]['operands' if r[1] == 'operand' else 'results'][r[2]] != r[3]))
                if not changed or changed in emitted:
                    continue
                emitted.add(changed)
                derived = self._replay_frontier(specification, changed, freeze_others=True)
                if derived is not None:
                    yield derived, 'coordinate-projection:' + mode

    def _address_projection_frontier(self, specification):
        """Let narrow payload loads consume an already-selected address Slice.

        This reads actual SSA producer assignments; it never borrows layouts
        merely because two values have the same length or the same base name.
        Stores remain a separate endpoint, and integer address/predicate
        producers retain their canonical distribution contract.
        """
        assignments = {op['id']: op for op in specification['operations']}
        requests = []
        for op in self.catalog['operations']:
            roles = op.get('semantic_roles', {})
            if op.get('kind') != 'soft-memory' or roles.get('shared-source'):
                continue
            for ref in roles.get('load-value', ()):
                port = self.graph.port(op['id'], ref['side'], ref['index'])
                if len(port.get('shape', ())) != 1 or not str(port.get('element_type', '')).startswith(('f', 'bf')):
                    continue
                encodings = set()
                for address in (*roles.get('address', ()), *roles.get('offsets', ())):
                    p = self.graph.port(op['id'], address['side'], address['index'])
                    producer = self.graph.definitions.get(p.get('value_id'))
                    if not producer or p.get('shape') != port.get('shape'):
                        continue
                    enc = assignments[producer[0]]['results'][producer[2]]
                    # Encoding kind is native evidence from the baseline or
                    # validated local configurations, not a Python parser.
                    if enc in self.projected_encodings:
                        encodings.add(enc)
                if len(encodings) != 1:
                    continue
                target = next(iter(encodings))
                key = op['id'], ref['side'], ref['index']
                if target in self.closure.port_domains.get(key, ()):
                    requests.append((*key, target))
        return self._replay_frontier(specification, requests, freeze_others=True) if requests else None

    @cached_property
    def projected_encodings(self):
        encodings = {p['encoding'] for op in self.catalog['operations']
                     for p in (*op.get('operands', ()), *op.get('results', ()))
                     if p.get('encoding_kind') == 'slice'}
        # Expand-dims inference explicitly certifies its input as the slice
        # of its output parent, including layouts absent from the baseline.
        for relation in self.closure.local_configurations:
            for config in relation['configurations']:
                op = self.graph.operations[config['id']]
                if op['name'] == 'tt.expand_dims' and len(config['operands']) == 1:
                    encodings.add(config['operands'][0])
        return encodings

    def _packing_joint_roots(self):
        """Coordinate field loads with independent terminal output ownership.

        N:1 packing does not imply one common input/output grain. Field-wide
        loads, original stores and transaction-wide stores are finite endpoint
        templates derived from the proven field axis and element width. All
        requests re-enter native propagation; no operation is patched later.
        """
        if not self.packing or self.late_pipeline:
            return
        indexed = {}
        for root, _ in self.roots:
            for family in self._source_families(root):
                indexed.setdefault((root[0], family), set()).add(root)

        def request(op, family):
            values = indexed.get((op, family), ())
            return next(iter(values)) if len(values) == 1 else None

        components = {}
        for op, group in self.packing.items():
            role = 'load-value' if group['kind'] == 'load' else 'store-value'
            for port in data_ports(self.graph.operations[op], role):
                key = self.dataflow.component(port.get('value_id'))
                components.setdefault(key, []).append((op, group, port))
        for members in components.values():
            loads = [(op, group, port) for op, group, port in members if group['kind'] == 'load']
            stores = [(op, group, port) for op, group, port in members if group['kind'] == 'store']
            field_loads = [request(op, 'memory-register-group-' + str(group['field_count']))
                           for op, group, _ in loads]
            if any(root is None for root in field_loads):
                continue
            outputs = []
            for label in ('transaction', 'field'):
                roots = [request(op, 'memory-register-group-' + str(
                    max(1, 128 // port['element_bits']) if label == 'transaction' else group['field_count']))
                         for op, group, port in stores]
                if roots and all(root is not None for root in roots):
                    outputs.append((label, roots))
            templates = []
            if field_loads:
                # One changed producer and their common field mapping are
                # additive alternatives, not every producer subset.
                if len(field_loads) > 1:
                    templates.extend(('input-' + str(i), [root]) for i, root in enumerate(field_loads))
                templates.append(('inputs-original-output', field_loads))
                if not stores:
                    # One field-bit moves from register to lane while the
                    # original output remains unchanged. Do not multiply this
                    # neighbour by every packed-output template.
                    half = [request(op, 'memory-register-group-' + str(group['field_count'] // 2))
                            for op, group, _ in loads]
                    if all(root is not None for root in half):
                        templates.append(('inputs-half-field', half))
            for label, roots in outputs:
                templates.append(('output-' + label, roots))
                if field_loads:
                    templates.append(('inputs-output-' + label, field_loads + roots))
            for label, roots in templates:
                self.statistics['packing_templates'] += 1
                yield self._proposal(roots[0], tuple(roots[1:]), ('coherent:packing:' + label,),
                       (('structured:packing-endpoints', PropagationPolicy(preserve_other_anchors=True)),),
                       kind=TemplateKind.STRUCTURAL, strategy='packing', parameters=(label,))

    def _memory_profile(self, family, roots, *, fallback):
        recipes = ('coherent:memory-profile:' + family, *tuple(sorted({
            'coherent:' + recipe for root in roots for recipe in self.root_recipes[root]})))
        return self._proposal(roots[0], tuple(roots[1:]), recipes,
                              (('structured:memory-profile', PropagationPolicy(preserve_other_anchors=True)),),
                              strategy='memory-profile', closed=True, fallback=fallback,
                              parameters=(adapt_family(family),))

    def _ordered_profiles(self):
        # A new grid order can change the value of keeping a vector compact.
        # Rebuild one joint memory control per SSA component. Do not multiply
        # the complete independent per-port sweep by each permutation.
        if self.ownership['matrix_roots'] or 'memory' not in self.enabled:
            return
        groups = {}
        for root, _ in self.roots:
            if self.graph.operations[root[0]]['kind'] != 'soft-memory':
                continue
            if 'natural-anchor' in self._source_families(root):
                region = self.facts.transport_region(self.graph.port(*root[:3]).get('value_id'))
                groups.setdefault(region, []).append(root)
        for roots in groups.values():
            if len(roots) > 1:
                yield self._memory_profile('natural-anchor', roots, fallback=False)

    def _templates(self):
        if self.inference is None: return
        # The finite frontier alternatives express actual compromises.  The
        # structural policies and joint producer families require real dataflow.
        # Boundary unions and same-grain coordination replace a rule product.
        coherent = {}; matrices = {}; partials = {}; memory_profiles = {}
        individual = []
        protocol = any(op.get('layout_mutable') for op in self.catalog['operations'])
        instruction_owned = bool(self.ownership['matrix_roots'])
        typed_view = self.catalog.get('structural_mode') in ('use-ownership', 'scalar-views')
        if instruction_owned and not self.late_pipeline and self.late_matrix_available:
            self.statistics['ownership_source_omissions']['late-instruction-interface-owner'] = len(self.roots)
            return
        typed_stage_proposals = tuple(self._typed_stage_roots()) if not protocol else ()
        collective_proposals = tuple(self._collective_transport_roots())
        self._owned_scalar_requests = {
            request for proposal in typed_stage_proposals
            for root, peers, recipes, _ in (proposal,)
            if proposal.intent.variant.strategy == 'scalar-stage-compute'
            for request in (root, *peers)}
        def omitted(reason):
            self.facts.omitted(reason, root[0])
            counts = self.statistics['ownership_source_omissions']
            counts[reason] = counts.get(reason, 0) + 1
        for root, family in self.roots:
            if typed_view:
                # These graph rewrites exist to separate compute and IO
                # contracts of full scalar-reduction stages. Their typed-stage
                # factory owns the new interface; replaying every unrelated
                # memory/reduction experiment duplicates the identity graph.
                omitted('typed-stage-view-owner')
                continue
            if not self.late_pipeline and self.late_matrix_available and root[0] in self.ownership['matrix_roots']:
                # Use the actual lowered instruction corridor when discovery
                # supplies it. Encoded/standalone snapshots without a later
                # planning stage must retain their matrix sources.
                omitted('late-instruction-owner')
                continue
            if self.graph.operations[root[0]].get('layout_mutable'):
                continue  # Atomic protocols below coordinate the real update/scatter domains.
            if protocol:
                # The v35 finite kernel domain varies complete protocols and
                # keeps other interfaces fixed. Disconnected regions carry a
                # source-domain policy claim, never an SSA ownership proof.
                omitted('atomic-protocol-owner')
                continue
            if any(s.family.kind == SourceKind.COMPUTE_AXIS for s in self.source_intents[root]):
                continue  # Transport and its actual shared stores are a joint interface.
            if self.packing and self.graph.operations[root[0]]['kind'] == 'soft-memory' and \
                    self.dataflow.component(self.graph.port(*root[:3]).get('value_id')) in self.packing_components:
                continue  # The proven field/endpoint templates below own this corridor.
            recipes = self.root_recipes[root]
            if root in self._owned_scalar_requests and self._source_families(root) <= {
                    'natural-anchor', 'reduction-scalar-input', 'reduction-register-vector-128',
                    'reduction-register-vector-256'}:
                omitted('complete-scalar-stage-owner')
                continue
            if root[0] in self.ownership['matrix_roots']:
                port = self.graph.port(*root[:3])
                lineage = tuple(sorted(self.graph.operations[root[0]].get('lineage_ids', ())))
                if self.late_pipeline and lineage:
                    # One logical source dot may lower to multiple instructions.
                    # Coordinate each member's OWN validated request, rather
                    # than treating every split accumulator as a free source.
                    for source in self.source_intents[root]:
                        matrices.setdefault(('lineage', lineage, source.family), []).append(root)
                else:
                    key = (self.dataflow.coordinate_component(port.get('value_id')), tuple(port['shape']),
                           port.get('element_type'), self.physical.port_key(port, root[3]))
                    matrices.setdefault(('coordinate', key), []).append(root)
                continue
            if instruction_owned:
                # The finite matrix domain exposes complete instruction,
                # byte and compute-transport interfaces. Other local sources
                # are omitted by the explicit kernel policy, independently of
                # the narrower, proven matrix dataflow claims.
                omitted('instruction-interface-owner')
                continue
            if root[0] in self.ownership['partial_sum_roots'] and self._source_families(root) == {'natural-anchor'}:
                port = self.graph.port(*root[:3])
                key = (self.dataflow.coordinate_component(port.get('value_id')), tuple(port['shape']),
                       port.get('element_type'), self.physical.port_key(port, root[3]))
                partials.setdefault(key, []).append(root)
                continue
            if self.graph.operations[root[0]]['kind'] == 'soft-memory' and not self.late_pipeline:
                families = self._source_families(root)
                primitive = {family for family in families if family == 'natural-anchor' or
                             adapt_family(family).kind in (SourceKind.TRANSPORT, SourceKind.TRANSPORT_ORDER)}
                if primitive:
                    component = self.facts.transport_region(self.graph.port(*root[:3]).get('value_id'))
                    for family in sorted(primitive):
                        memory_profiles.setdefault((component, family), []).append(root)
                    if families <= primitive:
                        continue
            descriptors = {source.family for source in self.source_intents[root]}
            structural_kinds = {SourceKind.TRANSPORT, SourceKind.TRANSPORT_ORDER, SourceKind.RECORD, SourceKind.ORDERED, SourceKind.REDUCTION}
            structured = (any(d.kind in structural_kinds or d.guided for d in descriptors) and
                          all(d.kind in structural_kinds | {SourceKind.NATURAL} or d.guided for d in descriptors))
            root_policies = self._policies_for_root(root)
            if structured and not self.late_pipeline:
                port = self.graph.port(*root[:3])
                corridor = None if self.graph.operations[root[0]]['kind'] == 'soft-memory' else \
                    self.dataflow.component(port.get('value_id'))
                key = (corridor, tuple(port['shape']),
                       self.physical.port_key(port, root[3]))
                coherent.setdefault(key, []).append(root)
            else:
                individual.append((root, (), tuple(sorted(recipes)), root_policies))
        for matrix_key, raw_roots in matrices.items():
            roots = tuple(dict.fromkeys(raw_roots))
            family = matrix_key[2] if matrix_key[0] == 'lineage' else None
            by_operation = {}
            for root in roots:
                by_operation.setdefault(root[0], []).append(root)
            ambiguous = any(len(values) != 1 for values in by_operation.values())
            if ambiguous:
                self.facts.events.append(dict(category='unknown-evidence',
                    reason='ambiguous-lineage-source-family', family=asdict(family) if family else None,
                    operations=tuple(by_operation), failure='retain-local'))
            cohorts = ((root,) for root in roots) if ambiguous else (roots,)
            for roots in cohorts:
                recipes = tuple(sorted({recipe for root in roots for recipe in self.root_recipes[root]}))
                replica = family.kind == SourceKind.MATRIX_REPLICA if family else all(
                    source.family.kind == SourceKind.MATRIX_REPLICA for root in roots for source in self.source_intents[root])
                if not replica:
                    yield from self._matrix_modes(roots[0], recipes, roots[1:], source_family=family)
                else:
                    individual.append((roots[0], tuple(roots[1:]), recipes, self._policies_for_root(roots[0])))
        for roots in partials.values():
            recipes = tuple(sorted({recipe for root in roots for recipe in self.root_recipes[root]}))
            policies = self._cohort_policies(roots) if len(roots) > 1 else self._policies_for_root(roots[0])
            individual.append((roots[0], tuple(roots[1:]), recipes, policies))
        # Repeated typed accesses to the same proven ABI storage are one
        # natural ownership source, even across loop full/tail copies. Keep
        # load/store roles distinct (GraphIndex already does so), and never
        # group by tensor rank or source names alone. Slice/MMA constraints and
        # unknown physical mappings keep their individual roots.
        grouped = {}
        separate = []
        for root, peers, recipes, root_policies in individual:
            key = self.physical.request_key(root)[-1]
            memory = self.graph.memory_peers.get(root[:3], ())
            if not self.late_pipeline and memory and key[0] == 'physical':
                component = self.dataflow.component(self.graph.port(*root[:3]).get('value_id'))
                memory = tuple(peer for peer in memory if
                    self.dataflow.component(self.graph.port(*peer).get('value_id')) == component)
                cohort = tuple(sorted((root[:3], *memory)))
                grouped.setdefault((cohort, key), []).append((root, recipes))
            else:
                separate.append((root, peers, recipes, root_policies))
        for values in grouped.values():
            root = values[0][0]
            peers = []
            for other, _ in values[1:]:
                # Closure has already validated every added request. Prefer
                # one encoding expression for an identical physical mapping
                # so linked SCF fields need not disagree merely by syntax.
                canonical = (*other[:3], root[3])
                peers.append(canonical if canonical in self.inference.cache and
                             root[3] in self.closure.port_domains.get(other[:3], ()) else other)
            recipes = tuple(recipe for _, aliases in values for recipe in aliases)
            separate.append((root, tuple(peers), recipes, self._policies_for_root(root)))
        self.statistics['natural_memory_cohorts'] = sum(len(v) > 1 for v in grouped.values())
        self.statistics['natural_memory_roots'] = sum(len(v) for v in grouped.values() if len(v) > 1)
        individual = separate
        self.statistics['coherent_cohorts'] = len(coherent)
        self.statistics['coherent_roots'] = sum(map(len, coherent.values()))
        proposals = individual + [
            self._proposal(roots[0], tuple(roots[1:]),
             tuple('coherent:' + recipe for root in roots for recipe in sorted(self.root_recipes[root])),
             self._cohort_policies(roots), strategy='coherent-corridor')
            for roots in coherent.values()]
        self.statistics['memory_strategy_profiles'] = len(memory_profiles)
        self.statistics['profiled_memory_root_occurrences'] = sum(map(len, memory_profiles.values()))
        for (_, family), roots in memory_profiles.items():
            # A transaction strategy is one IO interface over an actual SSA
            # corridor, even when its fields have different shapes/dtypes.
            # Each site keeps its OWN native encoding; compute/collective
            # anchors retain their contracts. No physical layouts are aliased.
            extension = next((proposal for proposal in (*typed_stage_proposals, *collective_proposals)
                if proposal.intent.variant.strategy in {'scalar-stage-uniform-grain', 'collective-transport'} and
                set(roots) <= set(proposal.intent.boundary.pins)), None)
            if extension is not None:
                self.facts.events.append(dict(category='policy-omitted', reason='complete-scalar-interface-extends-io-profile',
                    omitted=[list(root) for root in roots], replacement=asdict(extension.intent),
                    proof='finite-template-domain policy; not physical equality'))
                continue
            proposals.append(self._memory_profile(family, roots, fallback=True))
        if not protocol and not typed_view:
            proposals.extend(self._joint_producer_roots())
            proposals.extend(self._packing_joint_roots())
            proposals.extend(self._region_joint_roots())
        proposals.extend(self._atomic_joint_roots())
        proposals.extend(collective_proposals)
        if not protocol:
            proposals.extend(typed_stage_proposals)
            if not typed_view:
                proposals.extend(self._compute_transport_roots())
        yield from proposals

    def _derive(self, action, base=None):
        # Scoped to one immutable snapshot and its compilation options. Retain
        # replay bases so an object ID can never be recycled within this cache.
        if base is None:
            base = self.baseline
        if base is not self.baseline:
            self._bases[id(base)] = base
        key = (id(base), action.roots, action.policy, action.replay)
        if key in self.derivations:
            self.statistics['reused_propagations'] = self.statistics.get('reused_propagations', 0) + 1
        else:
            self.statistics['propagations'] = self.statistics.get('propagations', 0) + 1
            try:
                self.derivations[key] = derive_complete_plan(self.catalog, self.inference, action.roots[0],
                    policy=action.policy, additional_roots=action.roots[1:], graph=self.graph,
                    baseline=base, share_immutable=True)
            except (ContractError, ValueError) as error:
                self.derivations[key] = str(error)
        result = self.derivations[key]
        if isinstance(result, str):
            raise ContractError(result)
        return result.specification

    def _requests(self):
        if (self.catalog.get('structural_mode') == 'all' and
                self.catalog.get('num_warps') != self.original_wave and 'record' in self.enabled):
            # The alternate packed snapshot exists for the joint interface.
            # Avoid repeating every convert in the field split/join tree.
            yield from self._packing_joint_roots()
            return
        if 'heuristic_proposals' in self.catalog:
            for root in natural_roots(self.catalog):
                if root in self.inference.cache:
                    yield Proposal((root,), 'natural', 'natural-anchor')
        if self.catalog.get('structural_mode') in (*ORDERS, *INDICES):
            yield from self._ordered_profiles()
            return
        yield from self.heuristic_proposals
        if self.enabled - {'shared'} and self.catalog.get('structural_mode') not in SCOPED:
            yield from self._templates()

    def _actions(self, template):
        if isinstance(template, Proposal):
            yield template
            return
        if not hasattr(template, 'intent'):
            template = self._proposal(*template)
        root, cohort, recipes, policies = template
        peers = list(cohort)
        if root[0] in self.ownership['matrix_roots']:
            peers.extend(self.index_requests)
        if self.late_pipeline:
            lineage = set(self.graph.operations[root[0]].get('lineage_ids', ()))
            for other, _ in self.roots:
                if other != root and other[1:] == root[1:] and lineage.intersection(
                        self.graph.operations[other[0]].get('lineage_ids', ())):
                    peers.append(other)
        pins = (root, *dict.fromkeys(peers))
        intent = template.intent
        strategy = intent.variant.strategy
        rule = {TemplateKind.PROTOCOL: Rule.RECORD, TemplateKind.MATRIX: Rule.MATRIX,
                TemplateKind.COLLECTIVE: Rule.COLLECTIVE, TemplateKind.STRUCTURAL: Rule.RECORD}.get(intent.variant.kind)
        if strategy in ('co-producer', 'transport-region', 'transport-terminal'):
            rule = Rule.HANDOFF
        if rule is None:
            rule = self._root_attribution(pins).primary
        for frontiers, policy in self._distinct_policies(policies, pins):
            if any(name.startswith('structured:') for name in frontiers):
                self.statistics['structural_policy_proposals'] += 1
            boundary = replace(intent.boundary, pins=pins, fixed_operations=policy.preserve_operations)
            yield Proposal(pins, rule.code, strategy, intent=replace(intent, boundary=boundary),
                           contract_policy=policy, aliases=tuple((recipe, name) for recipe in recipes for name in frontiers))

    def _direct_candidate(self, action, spec):
        mode = self.catalog.get('structural_mode', 'identity')
        attribution = RuleAttribution.only(BY_CODE[action.rule])
        for source in (action, *action.origins):
            boundaries = (*source.preserve, 'preserve-other-anchors') if source.isolate else source.preserve
            boundaries += tuple(f'{op}:{side}:{index}' for op, side, index in source.preserve_ports)
            attribution = attribution.trace(BY_CODE[source.rule], source.reason, source.roots, boundaries,
                                            witness=frozen(source.witness))
        aliases = tuple(p.rule + ':' + p.reason for p in (action, *action.origins))
        intent = TemplateIntent(VariantKey(TemplateKind.STRUCTURAL if len(action.roots) > 1 else TemplateKind.TRANSPORT,
            aliases[0], parameters=(action.roots, frozen(action.witness), frozen(asdict(action.policy))),
            representation=mode, snapshot='late' if self.late_pipeline else 'early'),
            BoundaryContract(closed=True, coordinate=False, pins=action.roots, fixed_operations=action.preserve,
                             required_steps=('propagate',)))
        self.template_variants.add(intent.variant)
        return self._built(spec, aliases, intent, attribution)

    def _propagated(self):
        if self.inference is None:
            return
        from collections import deque
        pending = deque(self._requests())
        while pending:
            template = pending.popleft()
            produced = False
            fallback = None
            for action in self._actions(template):
                if self.deadline is not None:
                    check_deadline(self.deadline)
                if action.rule != 'natural' and action.rule not in self.enabled:
                    continue
                if self.scope is not None:
                    accepted = [p for p in (action, *action.origins) if self.scope.allows(p)]
                    if not accepted:
                        self.statistics['independent_actions'] = self.statistics.get('independent_actions', 0) + 1
                        continue
                    if action.origins:
                        action = replace(accepted[0], origins=tuple(accepted[1:]))
                root, *peers = action.roots
                if action.intent and action.intent.boundary.failure == 'decompose-validated-sources':
                    fallback = action
                try:
                    spec = self._derive(action)
                except (ContractError, ValueError) as error:
                    self.statistics['propagation_rejections'] += 1
                    reason = str(error)
                    self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
                    self.facts.events.append(dict(category='conflict', stage='propagation',
                        template=asdict(action.intent) if action.intent else action.reason, reason=reason))
                    continue
                if not self.valid_links(spec):
                    self.statistics['invalid_links'] += 1
                    continue
                produced = True
                if action.intent is None:
                    yield self._direct_candidate(action, spec)
                    continue
                if action.replay:
                    yield from self._matrix_replays(action, spec)
                    continue
                if action.intent.boundary.canonical_sums:
                    spec = self._canonical_sum_frontier(spec, action.roots)
                    if spec is None:
                        continue
                prefix = 'post-pipeline:' if self.late_pipeline else ''
                attribution = self._root_attribution(action.roots).via(BY_CODE[action.rule])
                matrix = root[0] in self.ownership['matrix_roots']
                if matrix:
                    attribution = attribution.via(self._replayed_rule(self.baseline, spec,
                        self.index_requests, Rule.RECORD), primary=False)
                views = self._matrix_byte_views(spec) if matrix and not all(
                    s.family.kind == SourceKind.MATRIX_REPLICA for s in self.source_intents[root]) else ((spec, '', None),)
                for result, label, view_rule in views:
                    if root[0] in self.publication_roots:
                        label += ':partial-sum-publication'
                    intent = action.intent.step(('boundary', frozen(asdict(action.policy)))).step(('view', label))
                    yield self._built(result, tuple(prefix + 'propagated:' + recipe + ':' + frontier + label
                        for recipe, frontier in action.aliases), intent, attribution.via(view_rule, primary=False))
            if not produced and fallback:
                omissions = self.statistics['ownership_source_omissions']
                omissions['incompatible-memory-profile-fallback'] = omissions.get('incompatible-memory-profile-fallback', 0) + 1
                pending.extend((other, (), tuple(sorted(self.root_recipes[other])), self._policies_for_root(other))
                               for other in fallback.roots if other in self.root_recipes)

    def _matrix_modes(self, root, recipes, cohort=(), *, source_family=None):
        """Two observed joint interfaces, not every producer/sink subset."""
        selected = {request[0] for request in (root, *cohort)}
        interfaces = {'dot-chain-frontier', 'collective-boundary-frontier'}
        if not self.late_pipeline: interfaces.add('local-compute-frontier')
        boundaries = tuple(sorted({op for compute in selected for family, preserve in self.structural_rules.get(compute, ())
            if family in interfaces
            for op in preserve if op not in selected}))
        bulk = {op for compute in selected for op in self.ownership['matrix_bulk_inputs'].get(compute, ())}
        if self.late_pipeline:
            # Shared memory is a real boundary to the producer traversal.
            # Keep wide bulk global inputs, not narrow scale/weight vectors;
            # DotOperand LDS reads must adapt while their allocation remains.
            bulk_policy = PropagationPolicy(preserve_bulk_global_loads=True)
            bulk.update(op['id'] for op in self.catalog['operations'] if preserves_operation(op, bulk_policy) and any(
                port.get('element_bits', 0) >= 16 and str(port.get('element_type', '')).startswith(('f', 'bf'))
                for port in data_ports(op, 'load-value')))
        bulk = tuple(sorted(bulk))
        requests = (*cohort, *self.index_requests)
        for name, fixed in [('coordinate-inputs-canonical-output', boundaries),
                            ('retain-bulk-natural-output', tuple(sorted(set(boundaries) | set(bulk))))]:
            pins = (root, *requests)
            policy = PropagationPolicy(preserve_operations=fixed, preserve_blocked_shared_loads=self.late_pipeline)
            template = self._proposal(root, requests, recipes, (), kind=TemplateKind.MATRIX,
                                      strategy='instruction-interface', closed=True, parameters=(name,))
            yield Proposal(pins, 'matrix', name, intent=template.intent, contract_policy=policy,
                           aliases=recipes, replay=(name, tuple(cohort), source_family))

    def _matrix_replays(self, action, base):
        name, cohort, source_family = action.replay
        root, recipes = action.roots[0], action.aliases
        selected = {request[0] for request in (root, *cohort)}
        terminals = ()
        if name == 'coordinate-inputs-canonical-output':
            stores = {op for compute in selected for op in self.ownership['matrix_terminals'].get(compute, ())}
            terminals = tuple((op['id'], ref['side'], ref['index'], target)
                for op in self.catalog['operations'] if op['id'] in stores
                for ref in op.get('semantic_roles', {}).get('store-value', ())
                for port in (self.graph.port(op['id'], ref['side'], ref['index']),)
                for target in (port.get('terminal_canonical', port['encoding']),)
                if target in
                    self.closure.port_domains.get((op['id'], ref['side'], ref['index']), ()))
        source_attribution = self._root_attribution((root, *cohort), family=source_family).via(Rule.MATRIX)
        source_attribution = source_attribution.via(self._replayed_rule(self.baseline, base,
            self.index_requests, Rule.RECORD), primary=False)
        for specification, label, view_rule in self._matrix_byte_views(base,
                retain_initializer=name == 'retain-bulk-natural-output'):
            attribution = source_attribution.via(view_rule, primary=False)
            if terminals:
                before_store = specification
                specification = self._replay_frontier(specification, terminals, freeze_others=True)
                canonical = tuple(r for r in terminals if self.graph.port(*r[:3]).get('terminal_canonical') == r[3])
                attribution = attribution.via(self._replayed_rule(before_store, specification, canonical, Rule.MATRIX))
            if specification is not None and self.valid_links(specification):
                prefix = 'post-pipeline:' if self.late_pipeline else ''
                families = tuple(prefix + 'propagated:' + recipe + ':structured:matrix-' + name + label for recipe in recipes)
                coordinated = tuple(self._matrix_consumer_interfaces(specification))
                # Native instruction consumers and explicit blocked
                # transport/subgroup consumers are distinct complete
                # interfaces. Retain both; omit the arbitrary partial
                # operand-only/collective-only combinations.
                coordination = None
                if source_family is not None:
                    # Family is the finite logical-dot strategy. Native
                    # geometry/parent/encoding remain bound to every slot;
                    # instruction count is not a cross-call strategy axis.
                    origin = min((self.facts.source_origin(r[0]) for r in (root, *cohort)), key=lambda value: (value[1], repr(value[2])))
                    geometry = ()
                    if source_family.kind == SourceKind.MATRIX and source_family.parameters[:2] == ('warp', 'factorization'):
                        geometry = min((source.geometry for r in (root, *cohort)
                                        for source in self.source_intents[r] if source.family == source_family), key=repr)
                    coordination = ((source_family, 'mma-result', geometry, (), origin),)
                proposal = self._proposal(root, cohort, recipes, (), kind=TemplateKind.MATRIX,
                    strategy='instruction-interface', closed=True, parameters=(name, label),
                    coordination_sources=coordination)
                yield self._built(specification, families, proposal.intent, attribution)
                for coherent, interface, rules in coordinated:
                    interface_attribution = attribution
                    for rule in rules:
                        interface_attribution = interface_attribution.via(rule, primary=False)
                    yield self._built(coherent, tuple(f + ':' + interface for f in families),
                                      proposal.intent.step(interface), interface_attribution)

    def _matrix_consumer_interfaces(self, specification):
        """Join instruction warp sharing with transport and collective edges.

        Only a common actual matrix geometry is coordinated here. Ambiguous
        mixed instruction groups retain their existing interfaces. Every
        requested endpoint has already passed native local inference.
        """
        assignments = {op['id']: op for op in specification['operations']}
        geometries = set()
        for ident in self.ownership['matrix_roots']:
            op = self.graph.operations[ident]
            for ref in op.get('semantic_roles', {}).get('mma-result', ()):
                p = self.graph.port(ident, ref['side'], ref['index'])
                selected = assignments[ident]['results'][ref['index']]
                geometry = next((q.get('geometry', q.get('matrix_geometry', {}))
                                 for q in (p, *p.get('candidates', ())) if q['encoding'] == selected), {})
                if not geometry.get('warps_per_cta'):
                    return
                geometries.add(tuple(geometry['warps_per_cta']))
        if len(geometries) != 1:
            return
        waves = next(iter(geometries))
        transport = {}
        for entry in self.catalog.get('experience_requests', ()):
            if not entry['family'].startswith('compute-axis-warp-'):
                continue
            request = tuple(entry['request'])
            current = tuple(entry.get('geometry', {}).get('warps_per_cta', ()))
            roles = entry.get('matrix_input_roles', ())
            desired = set()
            for axis, operand in roles:
                target = [1, 1]
                target[1 - axis] = waves[operand]
                target[axis] = waves[1 - operand]
                desired.add(tuple(target))
            if len(desired) != 1 or current not in desired or request[3] not in self.closure.port_domains.get(request[:3], ()):
                continue
            transport.setdefault(request[:3], set()).add(request)
        requests = [next(iter(values)) for values in transport.values() if len(values) == 1]
        for request in tuple(requests):
            p = self.graph.port(*request[:3])
            for ident in self._forward_ops(p.get('value_id'), lambda op, side, index: _has_role(op, 'store-value', side, index)):
                op = self.graph.operations[ident]
                if not op.get('semantic_roles', {}).get('shared-destination'):
                    continue
                for ref in op['semantic_roles']['store-value']:
                    q = self.graph.port(ident, ref['side'], ref['index']); key = ident, ref['side'], ref['index']
                    if q.get('shape') == p.get('shape') and request[3] in self.closure.port_domains.get(key, ()):
                        requests.append((*key, request[3]))
        collectives = []
        for ident in self.ownership['owned_reductions']:
            op = self.graph.operations[ident]
            for ref in op.get('semantic_roles', {}).get('reduce-input', ()):
                p = self.graph.port(ident, ref['side'], ref['index']); key = ident, ref['side'], ref['index']
                candidates = [q['encoding'] for q in p.get('candidates', ())
                              if q['family'] == 'reduction-record-subgroup' and
                              all(v == 1 for v in q.get('geometry', {}).get('size_per_thread', ())) and
                              q.get('geometry', {}).get('size_per_thread') and
                              q['encoding'] in self.closure.port_domains.get(key, ())]
                if len(set(candidates)) == 1:
                    collectives.append((*key, candidates[0]))
        instruction_parents = {assignments[ident]['results'][ref['index']]
            for ident in self.ownership['matrix_roots']
            for ref in self.graph.operations[ident].get('semantic_roles', {}).get('mma-result', ())
            if ref['side'] == 'result'}
        native_operands = []
        for op in self.catalog['operations']:
            if op.get('kind') != 'soft-memory':
                continue
            for ref in op.get('semantic_roles', {}).get('load-value', ()):
                port = self.graph.port(op['id'], ref['side'], ref['index'])
                interface = port.get('instruction_operand', {})
                request = op['id'], ref['side'], ref['index'], port.get('encoding')
                if interface.get('parent_encoding') in instruction_parents and request in self.inference.cache:
                    native_operands.append(request)
        seen = set()
        modes = [('operand-and-collective', [*requests, *collectives])]
        if native_operands:
            modes.append(('instruction-native-operand', [*native_operands, *collectives]))
        for name, roots in modes:
            roots = tuple(dict.fromkeys(r for r in roots if
                assignments[r[0]]['operands' if r[1] == 'operand' else 'results'][r[2]] != r[3]))
            if not roots or roots in seen:
                continue
            seen.add(roots)
            derived = self._replay_frontier(specification, roots, freeze_others=True)
            if derived is not None:
                rules = (self._replayed_rule(specification, derived, tuple(r for r in roots if r in requests), Rule.MATRIX),
                         self._replayed_rule(specification, derived, tuple(r for r in roots if r in collectives), Rule.COLLECTIVE))
                yield derived, name, rules

    def _matrix_byte_views(self, specification, *, retain_initializer=False):
        """Packed-byte transport and the initializer of reusable LDS operands.

        A private initialized operand may retain its global producer while its
        LDS initializer adopts the common compute transport. Streaming inputs
        still follow that transport. These are two graph interfaces, not all
        per-load subsets, and never an assertion that the storage aliases.
        """
        families = {}
        for entry in self.catalog.get('experience_requests', ()):
            family = entry['family']
            if adapt_family(family).kind != SourceKind.MATRIX_BYTE: continue
            request = tuple(entry['request'])
            if request[3] in self.closure.port_domains.get(request[:3], ()):
                families.setdefault(family, []).append(request)
        accepted = False
        compact = 'matrix-byte-warp-compact' in families
        for family, requests in sorted(families.items()):
            if family == 'matrix-byte-warp-partition':
                continue  # A secondary register-bit ordering, not another memory scope.
            if retain_initializer and compact and family != 'matrix-byte-warp-compact':
                continue
            requests = list(requests)
            reusable_producers = set()
            for request in tuple(requests):
                source = self.graph.port(*request[:3])
                for ident in self._forward_ops(source.get('value_id'),
                        lambda op, side, index: _has_role(op, 'store-value', side, index)):
                    op = self.graph.operations[ident]
                    if not op.get('semantic_roles', {}).get('shared-destination'):
                        continue
                    for ref in op['semantic_roles']['store-value']:
                        target = self.graph.port(ident, ref['side'], ref['index'])
                        key = ident, ref['side'], ref['index']
                        if target.get('shape') == source.get('shape') and request[3] in self.closure.port_domains.get(key, ()):
                            requests.append((*key, request[3]))
                            if op['name'] == 'ttg.local_alloc':
                                reusable_producers.add(request[:3])
            label = ':' + family
            if reusable_producers and retain_initializer:
                independent = [r for r in requests if r[:3] not in reusable_producers]
                for key in sorted(reusable_producers):
                    p = self.graph.port(*key)
                    independent.append((*key, p['encoding']))
                requests = independent
                label += ':retain-initializer-producers'
            derived = self._replay_frontier(specification, requests, freeze_others=True)
            if derived is not None:
                accepted = True
                rule = self._replayed_rule(specification, derived,
                    tuple(r for r in requests if r[3] != self.graph.port(*r[:3])['encoding']), Rule.MATRIX)
                yield derived, label, rule
        if not accepted: yield specification, '', None

    def _replay_frontier(self, specification, requests, *, freeze_others=False):
        """All experience frontiers re-enter the same bidirectional engine.

        A store-restoration pins the other operations while still inferring
        the store's complete pointer/value/mask relation. This retains prior
        index demand and represents disagreements by explicit edge converts.
        """
        requests = tuple(dict.fromkeys(requests))
        if not requests or self.inference is None:
            return specification
        if freeze_others:
            assignments = {op['id']: op for op in specification['operations']}
            unchanged = True
            for request in requests:
                relation = self.inference.cache.get(request)
                if relation is None or any(assignments.get(config['id']) != config
                                           for config in relation['configurations']) or any(
                        specification['block_arguments'].get(name) != encoding
                        for name, encoding in relation.get('block_arguments', {}).items()):
                    unchanged = False
                    break
            if unchanged:
                # All explicit roots already match their COMPLETE native
                # relations, including linked fields and block arguments.
                # They lock the current assignments before propagation, and
                # every other operation is fixed. Replaying this closed
                # frontier therefore cannot change any assignment. Checking
                # just the requested value port would be insufficient.
                self.statistics['unchanged_frontiers'] += 1
                return specification if self.valid_links(specification) else None
            # A frozen memory frontier has an exact closed form when each
            # native root relation assigns only that complete memory op and
            # no SCF arguments. All roots are queued before propagation, so
            # they lock these complete configurations first. Later requests
            # either hit a frozen op or match/conflict with an already locked
            # memory configuration; neither can change another assignment.
            # This evaluates that same constructor, without walking the full
            # producer/user graph for every restored load/store endpoint.
            replacements = {}
            direct = True
            for request in requests:
                operation = self.graph.operations[request[0]]
                relation = self.inference.cache.get(request)
                if operation['kind'] != 'soft-memory' or relation is None or \
                        relation.get('block_arguments') or len(relation['configurations']) != 1:
                    direct = False
                    break
                config = relation['configurations'][0]
                if config['id'] != request[0] or config['id'] in replacements and \
                        replacements[config['id']] != config:
                    direct = False
                    break
                replacements[config['id']] = config
            if direct:
                result = dict(specification,
                    operations=[self.graph.immutable_configuration(replacements[op['id']])
                                if op['id'] in replacements else op
                                for op in specification['operations']],
                    block_arguments=dict(specification['block_arguments']))
                self.statistics['direct_frozen_frontiers'] += 1
                return result if self.valid_links(result) else None
        selected = {r[0] for r in requests}
        fixed = tuple(op['id'] for op in self.catalog['operations']
                      if op['id'] not in selected) if freeze_others else ()
        try:
            result = self._derive(Proposal(requests, 'handoff', 'replay', preserve=fixed,
                                           replay=('frontier', freeze_others)), specification)
        except (ContractError, ValueError) as error:
            self.statistics['propagation_rejections'] += 1
            reason = 'frontier: ' + str(error)
            self.rejection_reasons[reason] = self.rejection_reasons.get(reason, 0) + 1
            return None
        return result if self.valid_links(result) else None

    def _coherent_sink_peers(self, specification, *, changed_only=False):
        assignments = {op['id']: op for op in specification['operations']}
        emitted = set()
        for (operation, side, index), peers in self.sink_peers.items():
            encoding = assignments[operation]['operands' if side == 'operand' else 'results'][index]
            if changed_only:
                port = self.graph.port(operation, side, index)
                if self.physical.port_key(port, encoding) == self.physical.port_key(port, port['encoding']):
                    continue
            requests = [(*other, encoding) for other in peers
                        if encoding in self.closure.port_domains.get(other, ())]
            coherent = self._replay_frontier(specification, requests, freeze_others=True)
            if coherent is None: continue
            key = self.physical.specification_identity(coherent)
            if key not in emitted:
                emitted.add(key)
                yield coherent, 'same-storage-sink-frontier'

    def _retained_store_frontier(self, specification):
        requests = []
        for op in self.catalog['operations']:
            roles = op.get('semantic_roles', {})
            if roles.get('shared-source') or roles.get('shared-destination'): continue
            if any(p.get('pointer_address_space') == 3 for p in op.get('operands', ())): continue
            for ref in roles.get('store-value', ()):
                port = self.graph.port(op['id'], ref['side'], ref['index'])
                if not port.get('tensor') or 'encoding' not in port: continue
                requests.append((op['id'], ref['side'], ref['index'], port['encoding']))
        return self._replay_frontier(specification, requests, freeze_others=True)

    @cached_property
    def publication_roots(self):
        roots = set(self.ownership['partial_sum_roots'])
        for op in self.catalog['operations']:
            if op.get('kind') != 'reduction-input' or len(op['operands']) != 1 or len(op['results']) != 1:
                continue
            p, q = op['operands'][0], op['results'][0]
            body = tuple(child['name'] for child in self.catalog['operations'] if child.get('parent_id') == op['id'])
            if len(p.get('shape', ())) == 2 and min(p['shape']) > 1 and len(q.get('shape', ())) == 1 and \
                    str(p.get('element_type', '')).startswith(('f', 'bf')) and body in {
                        ('arith.maximumf', 'tt.reduce.return'), ('arith.maxnumf', 'tt.reduce.return'),
                        ('arith.minimumf', 'tt.reduce.return'), ('arith.minnumf', 'tt.reduce.return')}:
                roots.add(op['id'])
        return roots

    def _subgroup_output_frontier(self, specification, *, reductions=None):
        """Reduction subgroup ownership ends at its actual output stores.

        The survivor Slice is useful inside a loop-carried accumulator; a
        canonical output transaction remains a separate interface after it.
        Only reachable stores participate, with every other anchor frozen.
        """
        stores = set()
        for op in self.catalog['operations']:
            if op.get('kind') != 'reduction-input':
                continue
            if reductions is not None and op['id'] not in reductions:
                continue
            for p in data_ports(op, 'reduce-result'):
                if p.get('tensor'):
                    stores.update(self._forward_ops(p.get('value_id'),
                        lambda user, side, index: _has_role(user, 'store-value', side, index)))
        requests = []
        for ident in sorted(stores):
            op = self.graph.operations[ident]
            if op.get('semantic_roles', {}).get('shared-destination'):
                continue
            for ref in op.get('semantic_roles', {}).get('store-value', ()):
                p = self.graph.port(ident, ref['side'], ref['index'])
                canonical = p.get('terminal_canonical')
                key = ident, ref['side'], ref['index']
                if canonical and canonical in self.closure.port_domains.get(key, ()):
                    requests.append((*key, canonical))
        return self._replay_frontier(specification, requests, freeze_others=True) if requests else None

    def _retained_publication_applicable(self, contract):
        """A non-unit reduced register grain has a survivor interface.

        Scalar record ownership already has canonical publication. This
        additional interface uses geometry from the particular Native request;
        no ordered resource slot is erased or permuted for comparison.
        """
        for request in contract.pins:
            op = self.graph.operations[request[0]]
            if op['id'] not in self.publication_roots:
                continue
            port = self.graph.port(*request[:3])
            outputs = list(data_ports(op, 'reduce-result'))
            if len(outputs) != 1:
                continue
            shape, result_shape = tuple(port.get('shape', ())), tuple(outputs[0].get('shape', ()))
            axes = [axis for axis in range(len(shape)) if shape[:axis] + shape[axis + 1:] == result_shape]
            geometry = self.physical.geometries.get((self.physical._domain(port), request[3]), {})
            if len(axes) != 1:
                record = any(source.family.kind == SourceKind.RECORD and source.family.parameters[:1] == ('reduction',)
                             for source in self.source_intents.get(request, ()))
                axes = list(geometry.get('order', ())[:1]) if record else []
            grains = geometry.get('size_per_thread', ())
            if len(axes) == 1 and axes[0] < len(grains) and grains[axes[0]] > 1:
                return True
        return False

    def _survivor_output_frontier(self, specification, reductions):
        """Close actual typed stores with their selected reduction survivor."""
        assignments = {op['id']: op for op in specification['operations']}
        requests = []
        for ident in reductions:
            op = self.graph.operations[ident]
            for ref in op.get('semantic_roles', {}).get('reduce-result', ()):
                port = self.graph.port(ident, ref['side'], ref['index'])
                if not port.get('tensor'):
                    continue
                encoding = assignments[ident]['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
                stores = self._forward_ops(port.get('value_id'),
                    lambda user, side, index: _has_role(user, 'store-value', side, index))
                for store in stores:
                    user = self.graph.operations[store]
                    if user.get('semantic_roles', {}).get('shared-destination'):
                        continue
                    for endpoint in user.get('semantic_roles', {}).get('store-value', ()):
                        key = store, endpoint['side'], endpoint['index']
                        target = self.graph.port(*key)
                        if target.get('shape') == port.get('shape') and target.get('element_type') == port.get('element_type') and (
                                *key, encoding) in self.inference.cache and encoding in self.closure.port_domains.get(key, ()):
                            requests.append((*key, encoding))
                            # Padding/branch writers of the same typed ABI
                            # storage are part of this publication interface,
                            # even without a payload SSA edge from the sum.
                            for peer in self.graph.memory_peers.get(key, ()):
                                if (*peer, encoding) in self.inference.cache and encoding in self.closure.port_domains.get(peer, ()):
                                    requests.append((*peer, encoding))
        return self._replay_frontier(specification, requests, freeze_others=True) if requests else None

    @cached_property
    def index_requests(self):
        if 'record' not in self.enabled:
            return ()
        requests = []
        for op in self.catalog['operations']:
            for ref in op.get('semantic_roles', {}).get('load-value', ()):
                port = self.graph.port(op['id'], ref['side'], ref['index'])
                canonical = port.get('index_canonical')
                if canonical and canonical in self.closure.port_domains.get((op['id'], ref['side'], ref['index']), ()):
                    requests.append((op['id'], ref['side'], ref['index'], canonical))
                    continue
                for seed in port.get('candidates', ()):
                    if seed['family'] == 'index-coalescing':
                        requests.append((op['id'], ref['side'], ref['index'], seed['encoding']))
        return tuple(requests)

    def _coalesced_index_frontier(self, specification):
        if specification is None: return None
        return self._replay_frontier(specification, self.index_requests)

    def _scalar_view_boundaries(self, specification):
        """Applicability of the deferred graph rewrite, from native evidence."""
        assignments = {op['id']: op for op in specification['operations']}
        threads = 64 * specification['num_warps']
        for op in self.catalog['operations']:
            if op.get('kind') != 'reduction-input' or len(op.get('operands', ())) != 1 or any(p.get('tensor') for p in op['results']):
                continue
            p = op['operands'][0]
            if len(p.get('shape', ())) != 1 or not str(p.get('element_type', '')).startswith(('f', 'bf')):
                continue
            body = tuple(child['name'] for child in self.catalog['operations'] if child.get('parent_id') == op['id'])
            if body != ('arith.addf', 'tt.reduce.return'):
                continue
            target = assignments[op['id']]['operands'][0]
            canonical = [c['encoding'] for c in p.get('candidates', ()) if c['family'] == 'reduction-scalar-input']
            if not any(self.physical.port_key(p, target) == self.physical.port_key(p, c) for c in canonical):
                continue
            producer = self.graph.definitions.get(p.get('value_id'))
            if producer is None:
                source = specification['block_arguments'].get(p.get('value_id'))
            else:
                source = assignments[producer[0]]['results'][producer[2]]
                if self.graph.operations[producer[0]]['name'] == 'ttg.convert_layout' and \
                        self.physical.port_key(p, source) == self.physical.port_key(p, target):
                    source = assignments[producer[0]]['operands'][0]
            key = self.physical._domain(p), source
            mapping = self.physical.encodings.get(key)
            if mapping is None or self.physical.kinds.get(key) != 'blocked':
                continue
            lane = mapping[1][1]
            grain = lane[0][0] if lane else 0
            count = p['shape'][0]
            if grain > 1 and count >= threads * grain and count % (threads * grain) == 0:
                yield op['id']

    def iter_specifications(self):
        seen = {}
        loops = tuple(pointwise_regions(self.graph))
        mode = self.catalog.get('structural_mode', 'identity')
        if mode.startswith('shared-'):
            baseline_rule = Rule.SHARED
        elif mode in MATRIX_MODES:
            baseline_rule = Rule.MATRIX
        elif mode in WORK_MODES or mode in ORDERS:
            baseline_rule = Rule.WAVE
        elif mode in READ_GROUPS or mode in INDICES:
            baseline_rule = Rule.MEMORY
        elif mode in ('scalar-views', 'use-ownership'):
            baseline_rule = Rule.HANDOFF
        elif mode != 'identity':
            baseline_rule = Rule.RECORD
        elif self.catalog.get('num_warps') != self.original_wave:
            baseline_rule = Rule.WAVE
        else:
            baseline_rule = Rule.PLANNING_BASELINE

        def baseline(spec, aliases, role, rule=None):
            intent = TemplateIntent(VariantKey(TemplateKind.BASELINE, role,
                representation=self.catalog.get('structural_mode', 'identity'),
                snapshot='late' if self.late_pipeline else 'early'), BoundaryContract())
            return self._built(spec, aliases, intent, RuleAttribution.only(rule or baseline_rule))

        def metadata(spec, alias):
            rule = self._replayed_rule(self.baseline, spec, self.index_requests, Rule.RECORD)
            return baseline(spec, (alias,), 'metadata', rule)
        def construct():
            alias = 'planning-baseline' + (':' + mode if mode != 'identity' else '')
            yield baseline(self.baseline, (alias,), 'planning')
            if 'record' in self.enabled:
                if not self.late_pipeline:
                    for coherent, name in self._coordinate_projection_frontiers(self.baseline, baseline=True):
                        yield baseline(coherent, ('planning-baseline:' + name,), 'coordinate', Rule.RECORD).frontier(coherent, name)
                if self.index_requests:
                    yield metadata(self._replay_frontier(self.baseline, self.index_requests, freeze_others=self.late_pipeline),
                                   'planning-baseline:index-frontier')
            propagated = self._propagated()
            for candidate in propagated:
                specification, families = candidate
                contract = candidate.intent.boundary
                if contract.publication:
                    selected_reductions = {request[0] for request in contract.pins
                        if self.graph.operations[request[0]].get('kind') == 'reduction-input'}
                    terminal = self._subgroup_output_frontier(specification, reductions=selected_reductions)
                    if terminal is not None:
                        if self._retained_publication_applicable(contract):
                            survivor = self._survivor_output_frontier(specification, selected_reductions)
                            if survivor is not None:
                                yield candidate.frontier(survivor, 'survivor-publication-interface')
                        yield candidate.frontier(terminal, 'canonical-output-interface')
                        continue
                projected = False
                if contract.coordinate and 'record' in self.enabled:
                    for coherent, name in self._coordinate_projection_frontiers(specification):
                        projected = True
                        yield candidate.frontier(coherent, name, rule=Rule.RECORD)
                if not projected:
                    yield candidate
                    for origin, role, requests in coordinated_replays(self, candidate):
                        relative = self._replay_frontier(origin, requests, freeze_others=True)
                        if relative is not None and relative != specification and relative != self.baseline:
                            variant = candidate.frontier(relative, role, rule=Rule.HANDOFF)
                            yield replace(variant, intent=variant.intent.step(('requests', requests)))
                if contract.closed:
                    continue
                if contract.storage_peers:
                    for coherent, name in self._coherent_sink_peers(specification, changed_only=True):
                        yield candidate.frontier(coherent, name)
                sources = candidate.intent.variant.sources
                record = any(source[0].kind == SourceKind.RECORD and source[0].parameters[:1] == ('reduction',) for source in sources)
                if not self.late_pipeline and record:
                    terminal = self._subgroup_output_frontier(specification)
                    if terminal is not None:
                        yield candidate.frontier(terminal, 'canonical-output-interface')
                if not self.late_pipeline and contract.address and 'record' in self.enabled:
                    projected = self._address_projection_frontier(specification)
                    if projected is not None:
                        rule = Rule.RECORD if projected != specification else None
                        yield candidate.frontier(projected, 'address-projection-frontier', rule=rule)
        for candidate in construct():
            if self.deadline is not None:
                check_deadline(self.deadline)
            spec, families = candidate
            self.statistics['specification_proposals'] += 1
            if not complete(candidate, self):
                if spec is not None:
                    self.statistics['invalid_links'] += 1
                continue
            if (mode == 'scalar-views' and candidate.intent.variant.kind == TemplateKind.COLLECTIVE
                    and not any(self._scalar_view_boundaries(spec))):
                continue
            from .matrix_probes import publication_repairs
            repairs = publication_repairs(spec, self.catalog.get('masked_matrix_stores'))
            ownership = ownership_requests(loops, spec, self.inference)
            orders = self.catalog.get('reduction_order_pins')
            if orders and candidate.intent.variant.strategy == 'collective:state-row-owners':
                from .reduction_order import ordered_frontier
                orders = ordered_frontier(self.graph, spec, orders)
            boundaries = (('state-reduction-order', orders, Rule.COLLECTIVE),
                          ('masked-matrix-publication', repairs, Rule.MATRIX),
                          ('loop-carried-ownership', ownership, Rule.HANDOFF))
            for role, requests, rule in boundaries:
                if not requests:
                    continue
                restored = self._replay_frontier(spec, (tuple(pin) for pin in requests), freeze_others=True)
                if restored is not None and restored is not spec:
                    candidate = candidate.frontier(restored, role, rule=rule)
                    spec, families = candidate
            # A scalar digit view reorders the logical input before a full
            # sum. Restoring the reducer's encoding alone does not restore
            # the order in its registers. Recheck the producer *after* all
            # frontiers, on the actual specification sent to materialization.
            if mode == 'scalar-views':
                protected = {tuple(pin[:3]): pin[3] for pin in self.catalog.get('reduction_order_pins', ())
                             if len(self.graph.port(*pin[:3]).get('shape', ())) == 1}
                # A conflicting root can leave its producer in a packed
                # layout even after the consumer is restored to the pin.
                conflict = any(root[:3] in protected and root[3] != protected[root[:3]]
                               for root in candidate.intent.boundary.pins)
                if conflict or (protected and not {key[0] for key in protected}.isdisjoint(
                        self._scalar_view_boundaries(spec))):
                    self.statistics['protected_scalar_views'] = self.statistics.get('protected_scalar_views', 0) + 1
                    continue
            physical_key = self.physical.local_specification_key(spec)
            attribution = candidate.attribution or RuleAttribution.only(Rule.UNCLASSIFIED)
            if mode != 'identity' or baseline_rule == Rule.WAVE:
                attribution = attribution.via(baseline_rule, primary=False)
            if mode == EARLY_ROTATE or (mode in READ_GROUPS and
                                         self.catalog.get('structural_proof', {}).get('partition')):
                attribution = attribution.via(Rule.WAVE, primary=False)
            attribution = attribution.trace(attribution.primary, candidate.intent.variant.strategy,
                                            candidate.intent.boundary.pins, (families[0],))
            existing = seen.get(physical_key)
            if existing is not None:
                aliases, intents, key = existing
                aliases.update(families)
                intents.add(candidate.intent)
                self.specification_rules[key] = self.specification_rules[key].combine(attribution)
                self.statistics['equivalent_specifications'] += 1
                continue
            key = self.physical.specification_identity(spec)
            aliases = self.recipe_aliases.setdefault(key, set())
            intents = self.specification_intents.setdefault(key, set())
            aliases.update(families)
            intents.add(candidate.intent)
            previous = self.specification_rules.get(key)
            self.specification_rules[key] = previous.combine(attribution) if previous else attribution
            seen[physical_key] = aliases, intents, key
            yield spec, families[0]

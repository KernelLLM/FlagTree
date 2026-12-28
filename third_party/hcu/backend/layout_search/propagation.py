"""Native-typed candidate closure and complete-plan propagation.

Transfer semantics come from the compiler, not a Python encoding parser. This
module performs no performance ranking. Unsupported boundaries preserve their
configuration and require explicit edge conversions during materialization.
"""
from __future__ import annotations
from collections import defaultdict, deque
from dataclasses import dataclass
import copy
import json
from functools import cached_property
from .contracts import ContractError, UnsupportedScope
from .native import baseline_materialization
from .configurations import FrozenConfiguration, configuration_key


def clone_configuration(config):
    """Copy the mutable fields of the native JSON port-assignment schema."""
    if set(config) == {'id', 'operands', 'results'}:
        # The native schema contains immutable string/None leaves. The hot
        # path must copy both mutable port lists, but needs no deepcopy or
        # dynamic traversal of every unchanged operation id.
        return {'id': config['id'], 'operands': list(config['operands']),
                'results': list(config['results'])}
    return {key: list(value) if key in ('operands', 'results') else copy.deepcopy(value)
            for key, value in config.items()}


def clone_specification(specification, replacements=None):
    """Private mutable result, without deepcopying all port strings twice."""
    replacements = replacements or {}
    return {key: [clone_configuration(replacements.get(op['id'], op)) for op in value]
            if key == 'operations' else dict(value) if key == 'block_arguments' else copy.deepcopy(value)
            for key, value in specification.items()}


class GraphIndex:
    def __init__(self, catalog):
        self.catalog = catalog
        self.operations = {op['id']: op for op in catalog['operations']}
        self.definitions = {}
        self.uses = defaultdict(list)
        self.original = {}
        self.block_arguments = {}
        for op in catalog['operations']:
            for side, ports in (('operand', op['operands']), ('result', op['results'])):
                for index, port in enumerate(ports):
                    if not port.get('tensor'):
                        continue
                    value = port['value_id']; self.original[value] = port['encoding']
                    if side == 'result':
                        self.definitions[value] = (op['id'], side, index)
                    else:
                        self.uses[value].append((op['id'], side, index))
                    if '.region' in value and '.arg' in value:
                        owner = value.split('.region', 1)[0]
                        argument = int(value.rsplit('.arg', 1)[1])
                        self.block_arguments[value] = (owner, argument)

        # Mutually exclusive branches can store to the same global output
        # without sharing a tensor SSA value (e.g. zero padding vs computed
        # scales). Exchange only typed, same-shape access ownership at a proven
        # common ABI-address root, never all encodings of the same rank.
        cohorts = defaultdict(list)
        for op in catalog['operations']:
            roles = op.get('semantic_roles', {})
            if op['kind'] != 'soft-memory' or roles.get('shared-source') or roles.get('shared-destination'): continue
            addresses = [op['operands' if ref['side']=='operand' else 'results'][ref['index']]
                         for ref in roles.get('address', ())]
            if any(port.get('pointer_address_space') == 3 for port in addresses): continue
            roots = tuple(sorted({root for port in addresses for root in port.get('source_roots', ())}))
            if not roots: continue
            for role in ('load-value','store-value'):
                for ref in roles.get(role, ()):
                    side,index = ref['side'],ref['index']
                    port = op['operands' if side=='operand' else 'results'][index]
                    if port.get('tensor'):
                        cohorts[(role,roots,tuple(port.get('shape',())),port.get('element_type'))].append((op['id'],side,index))
        self.memory_groups = tuple(tuple(group) for group in cohorts.values())
        self.memory_group = {key: ordinal for ordinal, group in enumerate(self.memory_groups) for key in group}
        # Link groups are field equalities. Build their actual transitive
        # components once instead of scanning all loop fields at every SSA
        # request of every complete-plan proposal.
        components = {}
        for group in catalog.get('layout_links', ()):
            merged = set(group)
            for field in group: merged.update(components.get(field, ()))
            for field in merged: components[field] = merged
        self.linked_fields = {field: frozenset(group) for field, group in components.items()}
        self._immutable_configurations = {}
        self._seed_rows = None

    @cached_property
    def coordinates(self):
        from .coordinates import CoordinateIndex
        return CoordinateIndex(self.catalog)

    @cached_property
    def memory_peers(self):
        """Expanded peer lists used by the legacy diagnostic planner."""
        return {key: tuple(other for other in group if other != key)
                for group in self.memory_groups for key in group}

    def immutable_configuration(self, config):
        if isinstance(config, FrozenConfiguration):
            return config
        key = configuration_key(config)
        if key is None:
            # Unknown extensions retain the old private-copy semantics.
            return clone_configuration(config)
        value = self._immutable_configurations.get(key)
        if value is None:
            value = self._immutable_configurations[key] = FrozenConfiguration(key)
        return value

    def seed_assignments(self, baseline):
        """Copy the immutable assignment index, rebuilding only changed bases."""
        rows = baseline['operations']
        canonical = baseline is self.canonical_specification
        if canonical and self._seed_rows is not None and self._seed_rows[0] == rows:
            return self._seed_rows[1].copy()
        frozen = [self.immutable_configuration(op) for op in rows]
        assignments = {op['id']: op for op in frozen}
        if canonical and all(isinstance(op, FrozenConfiguration) for op in frozen):
            self._seed_rows = frozen, assignments.copy()
        return assignments

    @cached_property
    def canonical_specification(self):
        return baseline_materialization(self.catalog)

    @cached_property
    def canonical_assignments(self):
        return {op['id']: op for op in self.canonical_specification['operations']}

    def port(self, operation, side, index):
        role = 'operands' if side == 'operand' else 'results'
        return self.operations[operation][role][index]

    def producer(self, value):
        if value in self.definitions:
            return self.definitions[value]
        if value in self.block_arguments:
            owner, index = self.block_arguments[value]
            if self.operations[owner]['name'] == 'scf.for' and index > 0:
                return owner, 'iter_arg', index - 1
            if self.operations[owner]['name'] == 'scf.while':
                region = int(value.split('.region', 1)[1].split('.', 1)[0])
                if region in (0, 1): return owner, ('before_arg' if region == 0 else 'after_arg'), index
        return None  # Function tensor ABI or an unsupported region boundary.


class InferenceMemo:
    def __init__(self, callback, *, coupled_reductions=()):
        self.callback = callback
        self.batch = getattr(getattr(callback, '__self__', None), 'infer_many', None)
        self.pending = {}
        self.cache = {}
        self.errors = {}
        self.coupled_reductions = frozenset(coupled_reductions)
        self.native_calls = 0
        self.cache_hits = 0
        self.certified_aliases = 0
        self._relation_keys = {}

    def relation_key(self, result):
        """A stable key for a retained immutable native response."""
        key = id(result)
        if key not in self._relation_keys:
            self._relation_keys[key] = json.dumps(result, sort_keys=True, separators=(',', ':'))
        return self._relation_keys[key]

    def prefetch(self, queue):
        from itertools import islice

        if not self.batch or self.pending:
            return
        keys = [key for key, _ in islice(queue, 32) if key not in self.cache and key not in self.errors]
        if keys:
            rows = self.batch(keys)
            if len(rows) != len(keys):
                raise ContractError('Incomplete batch inference response')
            self.pending.update(zip(keys, rows))
            self.native_calls += len(keys)

    def infer(self, operation, side, index, encoding):
        key = operation, side, index, encoding
        pending = self.pending.pop(key, None)
        if key in self.errors:
            self.cache_hits += 1
            return None
        if key not in self.cache:
            try:
                if pending is None:
                    self.native_calls += 1
                    result = self.callback(operation, side, index, encoding)
                else:
                    result, reason = pending
                    if reason is not None:
                        raise ValueError(reason)
            except ValueError as error:
                self.errors[key] = str(error)
                return None
            if isinstance(result, str): result = json.loads(result)
            if result.get('schema') != 'hcu-local-layout-config.v1':
                raise ContractError('Unexpected native inference schema')
            self.cache[key] = result
            # The native engine certifies only ports which reproduce this
            # exact complete relation. Never infer reversibility from Python
            # arity, shared dtype, or the untouched defaults of an SCF tuple.
            for raw in result.get('equivalent_requests', ()):
                if not isinstance(raw, (tuple, list)) or len(raw) != 4 or \
                        raw[1] not in ('operand', 'result', 'iter_arg', 'before_arg', 'after_arg') or \
                        type(raw[2]) is not int or raw[2] < 0 or not isinstance(raw[3], str):
                    raise ContractError('Malformed native request equivalence')
                alias = tuple(raw)
                if alias in self.errors:
                    raise ContractError('Native request equivalence contradicts a rejected request')
                if alias not in self.cache:
                    self.cache[alias] = result
                    self.certified_aliases += 1
            # A native reduction configuration assigns the SAME parent to
            # every tensor input. Re-querying its float/index input separately
            # cannot discover another local relation. Do not extend this to
            # SCF fields or unrelated operations with independent defaults.
            if operation in self.coupled_reductions:
                configs = result['configurations']
                if len(configs) == 1 and configs[0]['id'] == operation:
                    for i, parent in enumerate(configs[0]['operands']):
                        alias = operation, 'operand', i, parent
                        if parent is not None and alias not in self.errors:
                            self.cache.setdefault(alias, result)
        else:
            self.cache_hits += 1
        return self.cache[key]


@dataclass(frozen=True)
class LayoutClosure:
    port_domains: dict
    local_configurations: tuple[dict, ...]
    truncated: bool
    requests: int
    unsupported_boundaries: int
    attempted_requests: frozenset[tuple] = frozenset()
    catalog_identity: int | None = None


def close_layout_candidates(catalog, inference: InferenceMemo, *, domain_cap=64, request_cap=200000,
                            include_candidates=True, additional_requests=(), seed_kinds=None,
                            initial=None, graph=None, check_budget=None):
    """Monotone, native-validated bidirectional closure.

    ``domain_cap=None`` preserves the finite structural family without a
    first-N port cutoff. Budgets never turn rejected inference into a legal
    encoding. Existing bounded/model callers retain an explicit truncation bit.
    """
    if domain_cap is not None and (type(domain_cap) is not int or domain_cap < 1):
        raise ContractError('Closure domain budget must be positive or None')
    if type(request_cap) is not int or request_cap < 1:
        raise ContractError('Closure request budget must be positive')
    graph = graph if graph is not None else GraphIndex(catalog)
    domains = defaultdict(dict); queue = deque(); enqueued = set(); configs = {}
    expanded_memory = set()
    truncated = bool(catalog.get('domain_truncated'))
    if initial is not None:
        if initial.truncated or initial.catalog_identity != id(catalog):
            raise ContractError('Incremental closure requires a complete closure of the same snapshot')
        domains.update({key: dict(values) for key, values in initial.port_domains.items()})
        enqueued.update(initial.attempted_requests)
        configs.update((inference.relation_key(result), result) for result in initial.local_configurations)
        if len(enqueued) > request_cap or (domain_cap is not None and
                any(len(values) > domain_cap for values in domains.values())):
            raise ContractError('Incremental closure cannot tighten an exhausted budget')

    def enqueue(operation, side, index, encoding, family='propagated'):
        nonlocal truncated
        if side not in ('iter_arg', 'before_arg', 'after_arg') and not graph.port(operation, side, index).get('tensor'):
            return
        request = operation, side, index, encoding
        if request in enqueued: return
        if len(enqueued) >= request_cap:
            truncated = True; return
        enqueued.add(request); queue.append((request, family))

    def adjacent(value, encoding):
        producer = graph.producer(value)
        if producer is not None: enqueue(*producer, encoding)
        for user in graph.uses[value]: enqueue(*user, encoding)

    if initial is None or seed_kinds != ():
        for op in catalog['operations']:
            editable = op['kind'] in ('soft-memory', 'reduction-input', 'coupled-compute') or op.get('layout_mutable', False)
            editable &= seed_kinds is None or op['kind'] in seed_kinds
            for side, ports in (('operand', op['operands']), ('result', op['results'])):
                for index, port in enumerate(ports):
                    if not port.get('tensor'): continue
                    domains[(op['id'], side, index)].setdefault(port['encoding'], 'baseline')
                    if editable:
                        enqueue(op['id'], side, index, port['encoding'], 'natural-anchor')
                        for candidate in (port.get('candidates', []) if include_candidates else ()):
                            enqueue(op['id'], side, index, candidate['encoding'], candidate['family'])
    for request, family in additional_requests:
        enqueue(*request, family=family)
    while queue:
        if check_budget is not None:
            check_budget()
        inference.prefetch(queue)
        request, family = queue.popleft()
        result = inference.infer(*request)
        if result is None: continue
        config_key = inference.relation_key(result)
        if config_key in configs:
            # This exact relation already sent all of its ports to their SSA
            # neighbours and storage peers. Re-entering through another
            # certified port cannot add a new encoding or propagation edge.
            continue
        # A complete local relation, not the unvalidated seed, is authoritative.
        accepted = True
        for config in result['configurations']:
            for role, side in (('operands', 'operand'), ('results', 'result')):
                for index, encoding in enumerate(config[role]):
                    if encoding is None: continue
                    key = config['id'], side, index
                    if encoding not in domains[key] and domain_cap is not None and len(domains[key]) >= domain_cap:
                        truncated = True; accepted = False
        if not accepted: continue
        configs.setdefault(config_key, result)
        for config in result['configurations']:
            op = graph.operations[config['id']]
            for side, role in (('operand', 'operands'), ('result', 'results')):
                for index, encoding in enumerate(config[role]):
                    if encoding is None: continue
                    port = op[role][index]
                    if not port.get('tensor'): raise ContractError('Native inference retagged a scalar')
                    key = op['id'], side, index
                    domains[key].setdefault(encoding, family if key == request[:3] else 'propagated')
                    enqueue(*key, encoding)
                    adjacent(port['value_id'], encoding)
                    group = graph.memory_group.get(key)
                    if group is not None and (group, encoding) not in expanded_memory:
                        expanded_memory.add((group, encoding))
                        for peer in graph.memory_groups[group]:
                            if peer != key:
                                enqueue(*peer, encoding, family='same-storage-anchor')
        for argument, encoding in result.get('block_arguments', {}).items():
            adjacent(argument, encoding)
    return LayoutClosure(dict(domains), tuple(configs.values()), truncated,
                         len(enqueued), len(inference.errors), frozenset(enqueued), id(catalog))


@dataclass(frozen=True)
class PropagationPolicy:
    preserve_global_loads: bool = False
    preserve_narrowing_casts: bool = False
    preserve_other_anchors: bool = False
    preserve_reductions: bool = False
    preserve_bulk_global_loads: bool = False
    preserve_matrix_global_loads: bool = False
    preserve_blocked_shared_loads: bool = False
    preserve_stores: bool = False
    # Structural rules may pin a small, explicitly identified frontier (for
    # example a gather or a transpose op) while letting the surrounding
    # anchors adopt the requested layout.  This is deliberately an operation
    # id set, not a name/benchmark rule.
    preserve_operations: tuple[str, ...] = ()
    preserve_ports: tuple[tuple[str, str, int], ...] = ()

    @cached_property
    def preserved_ids(self):
        return frozenset(self.preserve_operations)


@dataclass(frozen=True)
class DerivedPlan:
    specification: dict
    changed_operations: tuple[str, ...]
    boundary_conversions: tuple[dict, ...]
    root: tuple
    policy: PropagationPolicy


def merge_linked_configuration(previous, proposal, baseline):
    """Merge independent SCF fields, never an elementwise/dot configuration.

    Native inference completes untouched loop/if results with snapshot encodings.
    Those defaults must not undo an independent iterarg already selected by a
    different anchor. A real same-field disagreement still rejects atomically.
    """
    merged = clone_configuration(proposal)
    for role in ('operands', 'results'):
        for index, (old, new, original) in enumerate(zip(previous[role], proposal[role], baseline[role])):
            if old != original and new != original and old != new:
                return None
            merged[role][index] = old if new == original else new
    return merged


def preserves_operation(op, policy):
    """Exact policy boundary predicate shared by propagation and deduplication."""
    # Side-effecting ownership changes require an explicit atomic protocol
    # root. A memory/index seed cannot incidentally retag an atomic through
    # its mask or address and create one-op variants of a coordinated update.
    if op.get('kind') == 'hard-atomic':
        return True
    if op['id'] in policy.preserved_ids:
        return True
    if policy.preserve_reductions and op['kind'] == 'reduction-input':
        return True
    if policy.preserve_other_anchors and (op['kind'] in ('soft-memory', 'reduction-input', 'coupled-compute') or op.get('layout_mutable', False)):
        return True
    roles = op.get('semantic_roles', {})
    if policy.preserve_stores and roles.get('store-value'): return True
    is_load = bool(roles.get('load-value')) or op['name'] in ('tt.load', 'tt.descriptor_load')
    if is_load and policy.preserve_blocked_shared_loads and roles.get('shared-source'):
        values = [op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
                  for ref in roles.get('load-value', ())]
        if any(port.get('encoding_kind') == 'blocked' for port in values): return True
    if is_load and 'shared-source' not in roles and (policy.preserve_global_loads or policy.preserve_bulk_global_loads or policy.preserve_matrix_global_loads):
        pointer_spaces = [p['pointer_address_space'] for p in op['operands'] if 'pointer_address_space' in p]
        global_memory = not pointer_spaces or any(space != 3 for space in pointer_spaces)
        if global_memory and policy.preserve_global_loads: return True
        if global_memory and (policy.preserve_bulk_global_loads or policy.preserve_matrix_global_loads):
            refs = roles.get('load-value', ())
            values = [op['operands' if ref['side'] == 'operand' else 'results'][ref['index']] for ref in refs]
            if not values: values = [port for port in op['results'] if port.get('tensor')]
            # Matrix/bulk producers and per-row/column scale vectors are
            # distinct structural cases. A singleton dimension does not
            # turn a scale vector into a matrix producer. Both policies
            # remain candidates; no operator/timing rule is consulted.
            if policy.preserve_matrix_global_loads:
                if any(sum(extent > 1 for extent in port.get('shape', ())) > 1 for port in values):
                    return True
            access = op.get('memory_access', {})
            if 'varying_axes' in access:
                # A two-dimensional tensor can repeatedly load one scale
                # row. Native AxisInfo constancy, not tensor rank/extent,
                # proves which address axes actually vary.
                if len(access['varying_axes']) > 1: return True
            elif any(sum(extent > 1 for extent in port.get('shape', ())) > 1 for port in values):
                return True
    if policy.preserve_narrowing_casts and len(op['operands']) == len(op['results']) == 1:
        before, after = op['operands'][0].get('element_bits'), op['results'][0].get('element_bits')
        if op['name'] in ('arith.truncf', 'arith.trunci') or (
                op['name'] == 'tt.fp_to_fp' and before and after and after < before):
            return True
    return False


def derive_complete_plan(catalog, inference: InferenceMemo, root: tuple[str, str, int, str], *,
                         policy=PropagationPolicy(), additional_roots=(), graph=None, baseline=None,
                         share_immutable=False):
    """Choose one coherent configuration per op; conflicts stay edge converts.

    This is a structural complete-plan constructor, not a cost-based solver.
    A native materialize+verify+lower is still mandatory before evaluation.
    """
    graph = graph if graph is not None else GraphIndex(catalog)
    baseline = baseline if baseline is not None else graph.canonical_specification
    if share_immutable:
        # The planner reads almost all configurations unchanged. Share exact
        # immutable assignments instead of copying the entire kernel for each
        # frontier. The legacy public mutable result remains the default.
        spec = {key: dict(value) if key == 'block_arguments' else copy.deepcopy(value)
                for key, value in baseline.items() if key != 'operations'}
        assignments = graph.seed_assignments(baseline)
    else:
        spec = clone_specification(baseline)
        assignments = {op['id']: op for op in spec['operations']}
    original_assignments = dict(assignments)
    # Native relations always use the immutable planning snapshot. When a
    # frontier re-enters from an existing complete plan, their defaults must
    # not erase independent fields of that plan.
    canonical = graph.canonical_assignments
    locked = {}; locked_arguments = {}; boundaries = []
    queue = deque((request, True) for request in (root,) + tuple(additional_roots)); seen = set()

    def preserve(operation, root_request):
        return not root_request and preserves_operation(graph.operations[operation], policy)

    def request_producer(value, encoding):
        producer = graph.producer(value)
        # Compatible ownership is not a traversal boundary. A dot or an SCF
        # field may already expose this layout while its earlier LDS/input
        # frontier still needs to adopt it. Native inference decides where the
        # traversal must stop; request memoization makes cycles finite.
        if producer is not None: queue.append(((*producer, encoding), False))

    while queue:
        request, is_root = queue.popleft()
        if request in seen: continue
        seen.add(request)
        operation, side, index, encoding = request
        original = graph.operations[operation]
        roles = original.get('semantic_roles', {})
        if not is_root and original['kind'] == 'soft-memory' and roles:
            values = tuple(roles.get('load-value', ())) + tuple(roles.get('store-value', ()))
            if not any(ref['side'] == side and ref['index'] == index for ref in values):
                # Address/mask ownership follows a memory value decision. An
                # index producer may demand an edge conversion/rematerialization,
                # but must not lock a floating data load before its consumer's
                # stronger ownership demand arrives.
                boundaries.append({'request': request, 'reason': 'memory-value-controls-address-layout'})
                continue
        if preserve(operation, is_root) or (not is_root and request[:3] in policy.preserve_ports):
            boundaries.append({'request': request, 'reason': 'preserved-policy-boundary'})
            continue
        result = inference.infer(*request)
        if result is None:
            if is_root:
                raise UnsupportedScope(inference.errors.get(request, 'Unsupported root layout'))
            boundaries.append({'request': request, 'reason': inference.errors.get(request, 'unsupported-transfer')})
            continue
        proposals = []
        conflict = False
        touched = {f'{operation}:{side}:{index}'}
        touched.update('arg:' + key for key in result.get('block_arguments', {}))
        for field in tuple(touched): touched.update(graph.linked_fields.get(field, ()))
        for config in result['configurations']:
            node = graph.operations[config['id']]
            name = node['name']
            independent = name in ('scf.for', 'scf.if', 'scf.while', 'scf.yield', 'scf.condition')
            editable = independent or name in ('tt.gather', 'tt.gather_nd', 'tt.masked_gather')
            proposed = config if share_immutable and not editable else clone_configuration(config)
            if name in ('scf.for', 'scf.if', 'scf.while', 'scf.yield', 'scf.condition'):
                for role, port_side in (('operands', 'operand'), ('results', 'result')):
                    for i, value in enumerate(config[role]):
                        field = f'{config["id"]}:{port_side}:{i}'
                        if field not in touched and value == canonical[config['id']][role][i]:
                            proposed[role][i] = assignments[config['id']][role][i]
            elif name in ('tt.gather', 'tt.gather_nd', 'tt.masked_gather') and config['id'] == operation:
                # Generic native gather permits source ownership independent
                # of its coupled indices/result. Efficient gather is rejected
                # by native inference before reaching here.
                source_refs = node.get('semantic_roles', {}).get('gather-source', ())
                independent = bool(source_refs)
                source_ports = {(r['side'], r['index']) for r in source_refs}
                source_selected = (side, index) in source_ports
                for role, port_side in (('operands', 'operand'), ('results', 'result')):
                    for i, value in enumerate(config[role]):
                        if ((port_side, i) in source_ports) != source_selected:
                            proposed[role][i] = assignments[config['id']][role][i]
            if config['id'] in locked and independent:
                proposed = merge_linked_configuration(locked[config['id']], proposed, canonical[config['id']])
                if proposed is None:
                    conflict = True; break
                if any(f'{config["id"]}:{port_side}:{i}' in touched and value != proposed[role][i]
                       for role, port_side in (('operands', 'operand'), ('results', 'result'))
                       for i, value in enumerate(config[role])):
                    conflict = True; break
            elif config['id'] in locked and locked[config['id']] != proposed:
                conflict = True; break
            # A coupled native relation may also change a protected sibling.
            if policy.preserve_ports and any(
                    op_id == config['id'] and proposed[pin_side + 's'][idx] != original_assignments[op_id][pin_side + 's'][idx]
                    for op_id, pin_side, idx in policy.preserve_ports):
                conflict = True
                break
            proposals.append(proposed)
        argument_proposals = result.get('block_arguments', {})
        # Atomic groups prevent a new loop yield from being installed while its
        # iterarg/result linkage was rejected by an earlier coherent choice.
        conflict |= any(k in locked_arguments and locked_arguments[k] != v for k, v in argument_proposals.items())
        if conflict:
            if is_root: raise ContractError('Conflicting root configuration')
            boundaries.append({'request': request, 'reason': 'coherent-config-already-selected'})
            continue
        fresh = [x for x in proposals if locked.get(x['id']) != x]
        for config in proposals:
            if config['id'] not in assignments:
                raise ContractError('Native inference introduced a foreign operation')
            private = graph.immutable_configuration(config) if share_immutable else config
            locked[config['id']] = assignments[config['id']] = private
        for key, value in argument_proposals.items():
            locked_arguments[key] = value
            spec['block_arguments'][key] = value
        for config in fresh:
            original = graph.operations[config['id']]
            for i, encoding in enumerate(config['operands']):
                if encoding is not None:
                    request_producer(original['operands'][i]['value_id'], encoding)
            for i, encoding in enumerate(config['results']):
                if encoding is None: continue
                value = original['results'][i]['value_id']
                for user, _, operand in graph.uses[value]:
                    if user in assignments:
                        queue.append(((user, 'operand', operand, encoding), False))
        for key, encoding in argument_proposals.items():
            for user, _, operand in graph.uses[key]:
                if user in assignments:
                    queue.append(((user, 'operand', operand, encoding), False))
    spec['operations'] = [assignments[x['id']] for x in baseline['operations']]
    changed = tuple(op['id'] for op in spec['operations'] if op != original_assignments[op['id']])
    return DerivedPlan(spec, changed, tuple(boundaries), root, policy)

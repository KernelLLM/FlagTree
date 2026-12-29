"""Index scheduled allocation endpoints once, then route completed assignments by actual changes."""
from collections import defaultdict, deque
from dataclasses import replace
from math import prod

from .candidate_rules import Rule
from .configurations import configuration_key
from .layout_encodings import parse_blocked, parse_mfma
from .proposal import role_ports
from .structural_graph import matrix_tile_capacity


class AllocationIndex:
    """Reachability is weaker evidence than an axis-preserving, aligned view."""

    def __init__(self, catalog):
        self.by_endpoint = defaultdict(set)
        self.by_root = defaultdict(set)
        self.readers = defaultdict(list)
        self.direct_readers = defaultdict(list)
        self.descriptors = {}
        self.unknown = set()
        reachable = defaultdict(set)
        adjacent = defaultdict(set)
        queue = deque()
        for op in catalog['operations']:
            if op['name'] == 'ttg.local_alloc':
                for port in op['results']:
                    if value := port.get('value_id'):
                        queue.append((value, op['id']))
            elif op['name'] in ('ttg.memdesc_index', 'ttg.memdesc_subslice'):
                source = op['operands'][0].get('value_id')
                if source:
                    adjacent[source].update(p['value_id'] for p in op['results'] if p.get('value_id'))
        for left, right in catalog.get('control_dataflow', ()):
            adjacent[left].add(right)
            adjacent[right].add(left)
        while queue:
            value, root = queue.popleft()
            if root not in reachable[value]:
                reachable[value].add(root)
                queue.extend((target, root) for target in adjacent[value])
        for op in catalog['operations']:
            if op['name'] not in ('ttg.local_alloc', 'ttg.local_load', 'ttg.local_store'):
                continue
            for port in (*op['operands'], *op['results']):
                value = port.get('value_id')
                if not port.get('memdesc') and value not in reachable:
                    continue
                self.descriptors[op['id']] = value
                if op['name'] == 'ttg.local_load' and value:
                    self.direct_readers[value].extend((op['id'], p) for p in op['results'] if p.get('tensor'))
                roots = reachable.get(value, ())
                if len(roots) != 1:
                    self.unknown.add(op['id'])
                for root in roots:
                    self.by_endpoint[op['id']].add(root)
                    self.by_root[root].add(op['id'])
                    if op['name'] == 'ttg.local_load':
                        self.readers[root].extend((op['id'], p) for p in op['results'] if p.get('tensor'))
        self.views = defaultdict(set)
        for op in catalog['operations']:
            if op['name'] not in ('ttg.memdesc_index', 'ttg.memdesc_subslice'):
                continue
            parent = op['operands'][0]
            for child in op['results']:
                if self._preserves_tile(op, parent, child):
                    self.views[parent['value_id']].add(child['value_id'])

    @staticmethod
    def _preserves_tile(op, parent, child):
        shape = tuple(child.get('shape', ()))
        if len(shape) != 2 or not all(shape) or not child.get('element_type'):
            return False
        if any(parent.get(field) != child.get(field) for field in ('element_type', 'shared_encoding')):
            return False
        before = tuple(parent.get('shape', ()))
        if op['name'] == 'ttg.memdesc_index':
            # Select a whole leading stage. No in-tile coordinate is shifted.
            return len(before) == 3 and before[1:] == shape
        offsets = op.get('attributes', {}).get('offsets')
        if isinstance(offsets, str):
            import re
            return before == shape and bool(re.fullmatch(r'array<i(?:32|64):\s*0,\s*0>', offsets))
        return before == shape and offsets in ([0, 0], (0, 0))

    def packing_readers(self, writer):
        direct = self.descriptors.get(writer)
        if not direct:
            return ()
        # Direct descriptor identity remains valid even for an unknown parent.
        if writer in self.unknown:
            return self.direct_readers.get(direct, ())
        reachable = {direct}
        queue = [direct]
        while queue:
            for target in self.views[queue.pop()] - reachable:
                reachable.add(target)
                queue.append(target)
        return [(name, port) for root in sorted(self.by_endpoint.get(writer, ()))
                for name, port in self.readers[root] if self.descriptors[name] == direct or
                (writer not in self.unknown and name not in self.unknown and self.descriptors[name] in reachable)]


def shared_endpoints(catalog, mode):
    index = AllocationIndex(catalog)
    root = mode.partition('@')[2]
    return set(index.by_root.get(root, ())) if root else set(index.by_endpoint)


class ActionScope:
    """Avoid re-sweeping independent parameters on a retargeted complex graph."""

    def __init__(self, space, original, *, shared_calls, has_shared):
        self.space = space
        self.original = original
        self.retargeted = original is not None and original is not space
        self.record_ports = {pin[:3] for action in space.heuristic_proposals if action.rule == 'record'
                             for pin in action.roots}
        self.shared_records = shared_calls and has_shared
        self.complex = has_shared or shared_calls or bool(space.packing and self.record_ports)
        self.matches = {}
        self.has_shared = has_shared

    def _replicates_stream(self, root):
        """Detect an isolated line-width probe that strands most of a CTA."""
        op, side, index, encoding = root
        port = self.space.graph.port(op, side, index)
        base, trial = parse_blocked(port.get('encoding')), parse_blocked(encoding)
        access = self.space.graph.operations[op].get('memory_access', {})
        shape = port.get('shape', ())
        if (not base or not trial or len(shape) != 2 or min(shape) < 2 or len(base.order) != 2
                or set(access.get('varying_axes', ())) != {0, 1} or len(access.get('contiguity', ())) != 2
                or (base.order, base.size_per_thread, base.warps_per_cta) !=
                   (trial.order, trial.size_per_thread, trial.warps_per_cta)):
            return False
        fast, slow = base.order
        span = tuple(s * t * w for s, t, w in zip(base.size_per_thread, base.threads_per_warp, base.warps_per_cta))
        # A single-pass tile, an already replicated mapping or a shorter
        # actual contiguous run can benefit from the smaller lane group.
        if (any(n < used for n, used in zip(shape, span)) or prod(shape) <= prod(span)
                or access['contiguity'][fast] < base.size_per_thread[fast] * base.threads_per_warp[fast]):
            return False
        return (trial.threads_per_warp[fast] < base.threads_per_warp[fast] and
                trial.size_per_thread[slow] * trial.threads_per_warp[slow] * trial.warps_per_cta[slow]
                >= 4 * shape[slow])

    def allows(self, action):
        from .heuristics import same_wave_anchor
        if (action.reason == 'contiguous-span-boundary' and action.isolate and len(action.roots) == 1
                and self._replicates_stream(action.roots[0])):
            return False
        # Imported wave pins have already passed the exact typed comparison
        # in the worker. In particular, an empty lineage on both sides is
        # legal for the same operation and source roots. Locally generated
        # partition moves still need an origin or lineage witness.
        if self.retargeted and action.rule == 'wave' and not action.matched_topology:
            for pin in action.roots:
                if pin[:3] not in self.matches:
                    self.matches[pin[:3]] = same_wave_anchor(self.original.graph, self.space.graph, pin)
                if not self.matches[pin[:3]]:
                    return False
        if self.retargeted and self.has_shared and action.matched_topology:
            # The retargeted launch already has its own natural packing.
            # Transport only an actual change of partition across a matrix
            # interface. Leave independent S/T experiments at their own roots.
            for pin in action.roots:
                port = self.space.graph.port(*pin[:3])
                base, target = parse_blocked(port['encoding']), parse_blocked(pin[3])
                if base and target:
                    if (base.warps_per_cta == target.warps_per_cta or
                            (base.size_per_thread, base.threads_per_warp, base.order) !=
                            (target.size_per_thread, target.threads_per_warp, target.order)):
                        return False
        if self.shared_records and action.rule in ('memory', 'handoff') and all(
                pin[:3] in self.record_ports for pin in action.roots):
            return False
        if not self.retargeted or not self.complex or action.rule in ('natural', 'wave', 'matrix', 'record', 'collective'):
            return True
        # A new wave factor or a changed tile span can require new packing.
        for op, side, index, target in action.roots:
            node = self.original.graph.operations.get(op)
            if not node or index >= len(node[side + 's']):
                return True
            old = parse_blocked(self.original.graph.port(op, side, index).get('encoding'))
            base = parse_blocked(self.space.graph.port(op, side, index).get('encoding'))
            changed = parse_blocked(target)
            if not old or not base:
                return True
            if not changed:
                # Ordered bit exchanges on the same access are independent
                # of the launch unless they explicitly transfer a wave bit.
                return action.reason in ('publication-waves', 'align-producer-waves', 'align-consumer-waves')
            if changed.warps_per_cta != base.warps_per_cta:
                return True
            for axis, (a, b) in enumerate(zip(old.warps_per_cta, base.warps_per_cta)):
                if a != b and (changed.size_per_thread[axis], changed.threads_per_warp[axis]) != (
                        base.size_per_thread[axis], base.threads_per_warp[axis]):
                    return True
        return False


class SharedVariants:
    """One derivation stream per scheduled snapshot, separate materialization per recipe."""

    def __init__(self, space, stats):
        self.space = space
        self.stats = stats
        self.index = AllocationIndex(space.catalog)
        self.rows = None
        self.by_root = defaultdict(list)
        self.any_root = []
        self.stats['unknown_endpoints'] += len(self.index.unknown)
        self.matrix_pins = self._matrix_pins()
        self.matrix_tiles = self._matrix_tiles()
        self.max_tiles = max((prod(capacity) for _, _, capacity in self.matrix_tiles.values()), default=0)
        self.multistage = len(self.matrix_tiles) > 1 and len(self.index.by_root) > 1 and self.max_tiles > 1
        self.interfaces = {}
        # Scoped to this exact scheduled snapshot, including the source, wave and
        # discovery inputs. A different descriptor recipe needs its own trial.
        self.empty_factories = {}

    def _matrix_tiles(self):
        """Independent M/N instruction tiles available to each matrix result."""
        tiles = {}
        for dot in self.space.ownership['matrix_roots']:
            for key, port in role_ports(self.space.graph.operations[dot], 'mma-result'):
                geometry = port.get('matrix_geometry', {})
                capacity = matrix_tile_capacity(port)
                if key[1] != 'result' or not capacity:
                    return {}
                tiles[dot] = key[2], tuple(geometry['instruction_shape'][:2]), capacity
        return tiles

    def _index_interfaces(self, spec, changes, roots):
        # self.rows owns the full specifications for the life of this index.
        # Compare exact endpoint assignments within this snapshot only. This
        # projection is a search decision, never a materialization alias.
        if not roots or not self.matrix_tiles:
            return
        replicated = self.space.catalog['num_warps'] > self.max_tiles
        for dot in self.matrix_tiles.keys() & changes.keys():
            slot, instruction, capacity = self.matrix_tiles[dot]
            layout = parse_mfma(changes[dot]['results'][slot])
            if not layout or layout.instr_shape[:2] != instruction or len(layout.warps_per_cta) != 2:
                return
            replicated |= any(w > n for w, n in zip(layout.warps_per_cta, capacity))
        # A one-instruction tile may deliberately share its accumulator.
        replicated &= self.multistage
        for root in roots:
            endpoints = self.index.by_root[root]
            if self.index.unknown.intersection(endpoints):
                continue
            local = tuple(configuration_key(changes[op]) for op in sorted(endpoints & changes.keys()))
            if local and None not in local:
                self.interfaces[id(spec), root] = local, replicated, (len(roots), len(changes))

    def _reused_operands(self):
        """A single preloaded fragment feeds several dot operations."""
        space = self.space
        consumers = defaultdict(set)
        for dot in space.ownership['matrix_roots']:
            for role in ('mma-lhs', 'mma-rhs'):
                for _, port in role_ports(space.graph.operations[dot], role):
                    consumers[port['value_id'], role].add(dot)
        pins = defaultdict(set)
        for (value, _), dots in consumers.items():
            if len(dots) < 2:
                continue
            reader = space.graph.definitions.get(value)
            if not reader or reader[0] in self.index.unknown:
                continue
            if space.graph.operations[reader[0]]['name'] != 'ttg.local_load':
                continue
            for root in self.index.by_endpoint.get(reader[0], ()):
                alloc = space.graph.operations[root]
                if not any(p.get('tensor') for p in alloc['operands']):
                    continue
                for dot in dots:
                    pins[dot].add(root)
        return pins

    def _matrix_pins(self):
        # A local load fixes a dot operand even when a conversion absorbs all
        # changes at the descriptor. Both supply sides and that dot's own
        # publication are real interfaces to the same fragment.
        space = self.space
        pins = defaultdict(set)
        if space.catalog.get('num_warps') != space.original_wave:
            if (2 * space.catalog.get('num_warps', 0) == space.original_wave and
                    space.ownership.get('owned_reductions')):
                return self._reused_operands()
            return pins
        for dot in space.ownership['matrix_roots']:
            roots, direct = set(), set()
            for role in ('mma-lhs', 'mma-rhs'):
                for _, port in role_ports(space.graph.operations[dot], role):
                    readers = space.dataflow.producers(port['value_id'],
                        lambda op, side, i: op['name'] == 'ttg.local_load')
                    if not readers:
                        payload = space.ownership.get('owned_loads', ())
                        direct.update(space.dataflow.producers(port['value_id'],
                            lambda op, side, i: op['id'] in payload))
                    for reader in readers:
                        if reader not in self.index.unknown:
                            roots.update(self.index.by_endpoint.get(reader, ()))
            if not roots:
                continue
            # With one resident supplier and a direct other operand the
            # descriptor is not on the direct SSA path. Pair their controls
            # only for a unique allocation and a proven downstream reduction.
            if len(roots) == 1 and len(direct) == 1 and space.ownership.get('owned_reductions'):
                pins[next(iter(direct))].update(roots)
            pins[dot].update(roots)
            for terminal in space.ownership['matrix_terminals'].get(dot, ()):
                pins[terminal].update(roots)
            for root in roots:
                for writer in self.index.by_root[root]:
                    op = space.graph.operations[writer]
                    if op['name'] in ('ttg.local_alloc', 'ttg.local_store'):
                        for port in op['operands']:
                            if port.get('tensor') and (producer := space.graph.producer(port['value_id'])):
                                pins[producer[0]].update(roots)
        return pins

    def specifications(self, target, mode):
        if self.rows is None:
            self.rows = tuple(self.space.iter_specifications())
            base = self.space.graph.canonical_assignments
            for spec, family in self.rows:
                roots = set()
                changes = {row['id']: row for row in spec['operations'] if row != base[row['id']]}
                for op in changes:
                    roots.update(self.index.by_endpoint.get(op, ()))
                self._index_interfaces(spec, changes, roots)
                if self.matrix_pins and spec is not self.space.baseline:
                    key = self.space.physical.specification_identity(spec)
                    previous = len(roots)
                    retargeted = self.space.catalog.get('num_warps') != self.space.original_wave
                    for origin in self.space.specification_rules[key].origins:
                        # On the adjacent launch, pair a reused reader only
                        # with a natural dot closure that leaves LDS intact.
                        if retargeted and (previous or origin.rule != Rule.ANCHOR):
                            continue
                        if origin.rule in (Rule.ANCHOR, Rule.MATRIX):
                            for pin in origin.roots:
                                if not retargeted or pin[0] not in changes:
                                    roots.update(self.matrix_pins.get(pin[0], ()))
                    self.stats['matrix_links'] += len(roots) - previous
                if roots:
                    self.any_root.append((spec, family))
                    for root in roots:
                        self.by_root[root].append((spec, family))
        if target is self.space:
            yield from self.rows
            return
        root = mode.partition('@')[2]
        if root and root not in self.index.by_root:
            self.stats['unknown_allocations'] += 1
        relevant = self.by_root[root] if root else self.any_root
        self.stats['descriptor_controls'] += 1
        self.stats['changed_endpoints'] += len(relevant)
        self.stats['independent_pairs_avoided'] += len(self.rows) - 1 - len(relevant)
        for spec, family in (self.rows[0], *relevant):
            key = self.space.physical.specification_identity(spec)
            target.recipe_aliases[key] = {name + ':' + mode for name in self.space.recipe_aliases[key]}
            target.specification_intents[key] = {
                replace(intent, variant=replace(intent.variant, representation=mode))
                for intent in self.space.specification_intents[key]}
            target.specification_rules[key] = self.space.specification_rules[key].via(
                Rule.SHARED, primary=spec is self.space.baseline).trace(Rule.SHARED, mode)
            yield spec, family + ':' + mode

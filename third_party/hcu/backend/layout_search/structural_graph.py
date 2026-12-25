"""Typed, directed SSA corridors used by structural candidate rules.

This is recognition, not layout inference. Unknown operations are boundaries;
SCF channels come only from native control_dataflow, never arity/rank guesses.
Traversal is finite by visited value IDs, not a node-count cutoff. No corpus,
operator name, timing or target layout is consulted.
"""
from collections import defaultdict, deque
from math import prod

_CONTROL = {'scf.for', 'scf.if', 'scf.while', 'scf.yield', 'scf.condition'}


def short_name(op):
    return op.get('name', '').rsplit('.', 1)[-1]


def has_role(op, role, side, index):
    return any(ref.get('side') == side and ref.get('index') == index
               for ref in op.get('semantic_roles', {}).get(role, ()))


def data_ports(op, role):
    for ref in op.get('semantic_roles', {}).get(role, ()):
        ports = op.get('operands' if ref['side'] == 'operand' else 'results', ())
        if ref['index'] < len(ports) and ports[ref['index']].get('tensor'):
            yield ports[ref['index']]


def matrix_tile_capacity(port):
    """Count independent instruction tiles per output axis, including partial tiles."""
    geometry = port.get('matrix_geometry', {})
    instruction = geometry.get('instruction_shape', ())
    repeats = geometry.get('tiles_per_warp', ())
    shape = port.get('shape', ())
    if len(shape) != 2 or len(instruction) < 2 or len(repeats) != 2:
        return ()
    spans = tuple(m * t for m, t in zip(instruction, repeats))
    if min(spans) <= 0 or min(shape) <= 0:
        return ()
    return tuple((n + s - 1) // s for n, s in zip(shape, spans))


def compute_ownership(catalog, graph):
    """Identify payload sources already governed by a coupled compute parent.

    This only selects proposal owners. Natural layouts remain in the closure,
    and every endpoint is still inferred by the native engine. Coordinate
    changes and genuine same-storage sink sources are not width sweeps.
    """
    flow = TensorDataflow(graph)
    operations = graph.operations
    matrices = {op['id'] for op in operations.values() if op.get('kind') == 'coupled-compute'
                and any(p.get('matrix_geometry') or p.get('encoding_kind') == 'mma'
                        for p in data_ports(op, 'mma-result'))}

    def global_memory(op):
        roles = op.get('semantic_roles', {})
        return op.get('kind') == 'soft-memory' and not any(
            name in roles for name in ('shared-source', 'shared-destination')) and \
            op.get('memory_access', {}).get('address_space') != 3 and not any(
                p.get('pointer_address_space') == 3 for p in op.get('operands', ()))

    def loads(value):
        return flow.producers(value, lambda op, side, index:
            global_memory(op) and has_role(op, 'load-value', side, index))

    reductions = {op['id'] for op in operations.values() if op.get('kind') == 'reduction-input'
                  and any(flow.producers(p.get('value_id'), lambda producer, side, index:
                          producer['id'] in matrices) for p in data_ports(op, 'reduce-input'))}
    children = defaultdict(list)
    for op in operations.values(): children[op.get('parent_id')].append(op)
    partials = set()
    for op in operations.values():
        if op.get('kind') != 'reduction-input' or op['id'] in reductions: continue
        inputs, outputs = list(data_ports(op, 'reduce-input')), list(data_ports(op, 'reduce-result'))
        if len(inputs) != 1 or len(outputs) != 1: continue
        p = inputs[0]
        if len(p.get('shape', ())) != 2 or min(p['shape']) <= 1 or \
                len(outputs[0].get('shape', ())) != 1 or not str(p.get('element_type', '')).startswith(('f', 'bf')):
            continue
        if [item['name'] for item in children[op['id']]] == ['arith.addf', 'tt.reduce.return']:
            partials.add(op['id'])

    owned_loads = set(); terminals = {}; bulk = {}; derived_payloads = set()
    for compute in matrices | partials:
        op = operations[compute]
        ports = list(data_ports(op, 'mma-lhs')) + list(data_ports(op, 'mma-rhs')) if compute in matrices else list(data_ports(op, 'reduce-input'))
        producers = defaultdict(set)
        for p in ports:
            for producer in loads(p.get('value_id')):
                producers[producer].add(prod(p['shape']))
        payloads = {producer for producer in producers if any(
            len(p.get('shape', ())) == 2 and min(p['shape']) > 1
            for p in data_ports(operations[producer], 'load-value')) and
            len(operations[producer].get('memory_access', {}).get('varying_axes', (0, 1))) > 1}
        if compute in partials:
            # The Native tensor corridor can include a 1D load followed by
            # reshape/cast into a 2D partial sum. Its payload ownership is the
            # same compute decision, rather than another independent width
            # sweep. Small broadcast scales/indices do not have the complete
            # reduction-input element count and retain their own interface.
            reshaped = {producer for producer in producers if any(
                p.get('tensor') and
                prod(p.get('shape', ())) in producers[producer]
                for p in data_ports(operations[producer], 'load-value'))}
            derived_payloads.update(reshaped - payloads)
            payloads.update(reshaped)
        owned_loads.update(payloads)
        if compute not in matrices: continue
        # Wide floating payloads can retain their own load ownership. Packed
        # byte/integer streams still follow the selected compute coordinates.
        bulk[compute] = sorted(producer for producer in payloads if any(
            p.get('element_bits', 0) >= 16 and str(p.get('element_type', '')).startswith(('f', 'bf')) and
            prod(p['shape']) in producers[producer]
            for p in data_ports(operations[producer], 'load-value')))
        pending = [p.get('value_id') for p in data_ports(op, 'mma-result')]; seen = set(); stores = set()
        while pending:
            value = pending.pop()
            if value in seen: continue
            seen.add(value)
            boundaries = flow.consumers(value, lambda user, side, index:
                user['id'] in reductions or user['id'] in matrices or
                global_memory(user) and has_role(user, 'store-value', side, index))
            for boundary in boundaries:
                if boundary in reductions:
                    pending.extend(p.get('value_id') for p in data_ports(operations[boundary], 'reduce-result'))
                elif boundary not in matrices: stores.add(boundary)
        terminals[compute] = sorted(stores)
    return {'matrix_roots': sorted(matrices), 'partial_sum_roots': sorted(partials),
            'derived_payload_loads': sorted(derived_payloads),
            'owned_loads': sorted(owned_loads), 'owned_reductions': sorted(reductions),
            'matrix_terminals': terminals, 'matrix_bulk_inputs': bulk,
            'owned_stores': sorted({store for stores in terminals.values() for store in stores})}


def restrict_compute_sources(catalog, ownership):
    """Drop redundant width catalogs before spending native closure requests."""
    from .candidate_regions import CandidateFacts
    from .candidate_intents import adapt_source
    from dataclasses import asdict
    facts = CandidateFacts(catalog, ownership=ownership)
    dominated = {op['id'] for op in catalog['operations'] if op['id'] not in ownership.get('derived_payload_loads', ()) and any(
        claim.owner in {'compute-transport', 'compute-publication', 'compute-collective'}
        for claim in facts.owners(op['id']))}
    catalog['candidate_owner_claims'] = facts.record()['claims']
    omitted = catalog.setdefault('preclosure_source_omissions', [])
    for op in catalog['operations']:
        if op['id'] not in dominated: continue
        for side, ports in (('operand', op.get('operands', ())), ('result', op.get('results', ()))):
            for index, p in enumerate(ports):
                if not p.get('tensor'): continue
                retained = []
                for seed in p.get('candidates', ()):
                    if seed['family'] in ('baseline', 'index-coalescing') or (
                            op['id'] in ownership['owned_reductions'] and seed['family'] == 'reduction-record-subgroup'):
                        retained.append(seed)
                    else:
                        omitted.append(dict(category='policy-omitted', phase='preclosure',
                            operation=op['id'], side=side, index=index, seed=seed,
                            intent=asdict(adapt_source(op, dict(p, candidates=(seed,)),
                                (op['id'], side, index, seed['encoding']), seed['family'])),
                            owners=[claim.id for claim in facts.owners(op['id'])],
                            reason='complete-compute-interface', native_validation='not-requested'))
                p['candidates'] = retained


class TensorDataflow:
    def __init__(self, graph):
        self.graph = graph
        self.forward = defaultdict(set)
        self.reverse = defaultdict(set)
        self.tensor_values = {p.get('value_id') for op in graph.operations.values()
                              for p in (*op.get('operands', ()), *op.get('results', ()))
                              if p.get('tensor') and p.get('value_id')}
        for source, target in graph.catalog.get('control_dataflow', ()):
            if source in self.tensor_values and target in self.tensor_values:
                self.forward[source].add(target)
                self.reverse[target].add(source)
        self.unknown_boundaries = set()
        self._components = None
        self._coordinate_components = None

    @staticmethod
    def transferable(op):
        # A tensor pointer/mask/address is not a payload ownership corridor.
        return op.get('kind') == 'transfer' and short_name(op) not in {
            'addptr', 'int_to_ptr', 'ptr_to_int', 'advance', 'make_tensor_ptr'}

    def producers(self, value, predicate):
        queue = deque([value]); seen = set(); found = []
        while queue:
            value = queue.popleft()
            if not value or value in seen:
                continue
            seen.add(value)
            queue.extend(sorted(self.reverse.get(value, ())))
            producer = self.graph.producer(value)
            if producer is None:
                continue
            op_id, side, index = producer
            op = self.graph.operations[op_id]
            if predicate(op, side, index):
                found.append(op_id)
            elif op.get('name') in _CONTROL:
                # Following all loop operands would conflate separate fields
                # and create a false backwards dependency on initializers.
                if not self.reverse.get(value):
                    self.unknown_boundaries.add((op_id, 'control-dataflow-unavailable'))
            elif self.transferable(op):
                queue.extend(p.get('value_id') for p in op.get('operands', ()) if p.get('tensor'))
            else:
                self.unknown_boundaries.add((op_id, 'non-transfer-producer'))
        return tuple(dict.fromkeys(found))

    def consumers(self, value, predicate):
        queue = deque([value]); seen = set(); found = []
        while queue:
            value = queue.popleft()
            if not value or value in seen:
                continue
            seen.add(value)
            queue.extend(sorted(self.forward.get(value, ())))
            for op_id, side, index in self.graph.uses.get(value, ()):
                op = self.graph.operations[op_id]
                if predicate(op, side, index):
                    found.append(op_id)
                elif op.get('name') in _CONTROL:
                    if not self.forward.get(value):
                        self.unknown_boundaries.add((op_id, 'control-dataflow-unavailable'))
                elif self.transferable(op):
                    queue.extend(p.get('value_id') for p in op.get('results', ()) if p.get('tensor'))
                else:
                    self.unknown_boundaries.add((op_id, 'non-transfer-consumer'))
        return tuple(dict.fromkeys(found))

    def component(self, value):
        """A tensor corridor; scalar reductions separate independent phases.

        Used only to coordinate seeds, never as proof of physical equivalence.
        Memory addresses and distinct compute inputs are NOT joined by this
        relation. A separate explicit co-producer rule coordinates the latter.
        """
        return self._component(value, coordinates=False)

    def coordinate_component(self, value):
        """Only identical element coordinates, never a transpose/view alias."""
        return self._component(value, coordinates=True)

    def _component(self, value, *, coordinates):
        cache = self._coordinate_components if coordinates else self._components
        if cache is None:
            parent = {v: v for v in self.tensor_values}
            shapes = {p['value_id']: tuple(p.get('shape', ())) for op in self.graph.operations.values()
                      for p in (*op.get('operands', ()), *op.get('results', ()))
                      if p.get('tensor') and p.get('value_id')} if coordinates else {}
            def root(v):
                while parent[v] != v:
                    parent[v] = parent[parent[v]]; v = parent[v]
                return v
            def union(a, b):
                if a in parent and b in parent:
                    a, b = root(a), root(b)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
            for a, targets in self.forward.items():
                for b in targets:
                    if not coordinates or shapes[a] == shapes[b]: union(a, b)
            for op in self.graph.operations.values():
                if not self.transferable(op):
                    continue
                ports = [p for p in (*op.get('operands', ()), *op.get('results', ()))
                         if p.get('tensor') and p.get('value_id') and
                         p.get('pointer_address_space') is None]
                if coordinates and (not op['name'].startswith(('arith.', 'math.')) and
                        short_name(op) not in {'convert_layout', 'fp_to_fp', 'bitcast'} or
                        len({tuple(p.get('shape', ())) for p in ports}) > 1):
                    continue
                if ports:
                    for p in ports[1:]:
                        union(ports[0]['value_id'], p['value_id'])
            cache = {v: root(v) for v in parent}
            if coordinates: self._coordinate_components = cache
            else: self._components = cache
        return cache.get(value, value)

    @staticmethod
    def contiguous_axis(op):
        """A proven varying, contiguous axis; no inference from load count."""
        access = op.get('memory_access', {})
        shape, contiguous = access.get('shape', ()), access.get('contiguity', ())
        if len(shape) < 2 or len(contiguous) != len(shape):
            return None
        active = [(n, i) for i, (extent, n) in enumerate(zip(shape, contiguous))
                  if extent > 1 and isinstance(n, int) and n > 1]
        if not active:
            return None
        maximum = max(n for n, _ in active)
        axes = [i for n, i in active if n == maximum]
        return axes[0] if len(axes) == 1 else None

    @staticmethod
    def shape_change(op):
        name = short_name(op)
        if name not in {'trans', 'permute', 'reshape', 'join', 'split', 'view'}:
            return False
        inputs = [p.get('shape') for p in op.get('operands', ()) if p.get('tensor')]
        outputs = [p.get('shape') for p in op.get('results', ()) if p.get('tensor')]
        if name in {'trans', 'permute'}:
            import re
            order = op.get('attributes', {}).get('order')
            if isinstance(order, str):
                order = list(map(int, re.findall(r'\d+', order.split(':')[-1])))
            if isinstance(order, (list, tuple)) and order == list(range(len(order))):
                return False
            return True  # Native trans with unavailable legacy attributes.
        return inputs != outputs

    def shape_store_paths(self, value):
        """Keep shape-changing witnesses on the path to their own store.

        Set-union dataflow converges without enumerating paths or imposing an
        arbitrary traversal cap. A transpose on a dead/other branch cannot
        label an unrelated direct load-to-store path as a transpose corridor.
        """
        states = {value: frozenset()}; queue = deque([value]); stores = {}
        def merge(target, witnesses):
            if not target:
                return
            old = states.get(target)
            combined = witnesses if old is None else old | witnesses
            if old is None or combined != old:
                states[target] = combined; queue.append(target)
        while queue:
            current = queue.popleft(); witnesses = states[current]
            for target in self.forward.get(current, ()):
                merge(target, witnesses)
            for op_id, side, index in self.graph.uses.get(current, ()):
                op = self.graph.operations[op_id]
                if has_role(op, 'store-value', side, index):
                    if witnesses:
                        stores.setdefault(op_id, set()).update(witnesses)
                elif self.transferable(op):
                    next_witnesses = witnesses | {op_id} if self.shape_change(op) else witnesses
                    for port in op.get('results', ()):
                        if port.get('tensor'):
                            merge(port.get('value_id'), next_witnesses)
        return {op: tuple(sorted(witnesses)) for op, witnesses in stores.items()}

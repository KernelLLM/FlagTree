"""Conservative positional-axis provenance for candidate proposals.

This is not an address-equality or alias proof. It records which existing SSA
range supplies each tensor position. Independent accesses may share a layout
strategy while their addresses, masks and memory versions remain independent.
Unknown transforms introduce opaque axes; conflicting axes never get unified.
"""
from collections import defaultdict, deque
import re

_AMBIGUOUS = ('ambiguous',)


def integer_attribute(value):
    if isinstance(value, int):
        return value
    match = re.match(r'\s*(-?\d+)', str(value))
    return int(match.group(1)) if match else None


def permutation_attribute(value):
    if isinstance(value, (list, tuple)):
        return tuple(value)
    text = str(value)
    match = re.search(r'array<[^:>]+:\s*([^>]+)>', text)
    if match is None:
        match = re.search(r'dense<\[([^]]+)\]>', text)
    return tuple(map(int, re.findall(r'-?\d+', match.group(1)))) if match else None


class CoordinateIndex:
    def __init__(self, catalog):
        self.shapes = {}
        self.operations = {op['id']: op for op in catalog['operations']}
        definitions = {}
        for op in catalog['operations']:
            for side in ('operands', 'results'):
                for p in op[side]:
                    if p.get('tensor') and p.get('value_id') and p.get('shape'):
                        self.shapes[p['value_id']] = tuple(p['shape'])
                        if side == 'results':
                            definitions[p['value_id']] = op['id']
        edges = defaultdict(set)
        self.states = {}
        controls = {v for pair in catalog.get('control_dataflow', ()) for v in pair}

        def seed(value, axis, token):
            if self.shapes[value][axis] > 1:
                self.states[(value, axis)] = token

        def connect(source, target, pairs=None):
            if source not in self.shapes or target not in self.shapes:
                return
            if pairs is None:
                if self.shapes[source] != self.shapes[target]:
                    return
                pairs = enumerate(range(len(self.shapes[source])))
            for a, b in pairs:
                if self.shapes[source][a] > 1 and self.shapes[target][b] > 1:
                    edges[(source, a)].add((target, b))

        for value, shape in self.shapes.items():
            if value not in definitions and value not in controls:
                for axis in range(len(shape)):
                    seed(value, axis, ('argument', value, axis))
        for source, target in catalog.get('control_dataflow', ()):
            connect(source, target)
        for op in catalog['operations']:
            name = op['name']; attrs = op.get('attributes', {})
            inputs = [p for p in op['operands'] if p.get('value_id') in self.shapes]
            outputs = [p for p in op['results'] if p.get('value_id') in self.shapes]
            for result in outputs:
                value = result['value_id']; shape = self.shapes[value]
                if name == 'tt.make_range':
                    start = integer_attribute(attrs.get('start'))
                    end = integer_attribute(attrs.get('end'))
                    token = ('range', start, end, result.get('element_type')) if start is not None and end is not None else ('range', value, shape[0])
                    seed(value, 0, token); continue
                if name in ('arith.constant', 'tt.splat'):
                    continue
                if name.startswith(('scf.', 'cf.')):
                    if value not in controls:
                        for axis in range(len(shape)):
                            seed(value, axis, ('control-unknown', value, axis))
                    continue
                if name == 'tt.expand_dims' and len(inputs) == 1:
                    axis = integer_attribute(attrs.get('axis'))
                    if axis is not None:
                        connect(inputs[0]['value_id'], value,
                                [(i, i if i < axis else i + 1) for i in range(len(inputs[0]['shape']))])
                        continue
                if name == 'tt.broadcast' and len(inputs) == 1 and len(inputs[0]['shape']) == len(shape):
                    connect(inputs[0]['value_id'], value, [(i, i) for i in range(len(shape))]); continue
                if name == 'tt.trans' and len(inputs) == 1:
                    order = permutation_attribute(attrs.get('order'))
                    if order is not None and sorted(order) == list(range(len(shape))):
                        connect(inputs[0]['value_id'], value, [(a, b) for b, a in enumerate(order)]); continue
                if name == 'tt.reshape' and len(inputs) == 1:
                    before = inputs[0]['shape']; a = [i for i, n in enumerate(before) if n != 1]
                    b = [i for i, n in enumerate(shape) if n != 1]
                    if [before[i] for i in a] == [shape[i] for i in b]:
                        connect(inputs[0]['value_id'], value, list(zip(a, b))); continue
                if name == 'tt.reduce' and inputs:
                    axis = integer_attribute(attrs.get('axis'))
                    if axis is not None and len(inputs[0]['shape']) == len(shape) + 1:
                        connect(inputs[0]['value_id'], value,
                                [(i, i if i < axis else i - 1) for i in range(len(inputs[0]['shape'])) if i != axis])
                        continue
                if name in ('tt.dot', 'tt.dot_scaled') and len(inputs) >= 2 and len(shape) == 2:
                    if len(inputs[0]['shape']) == len(inputs[1]['shape']) == 2:
                        connect(inputs[0]['value_id'], value, [(0, 0)])
                        connect(inputs[1]['value_id'], value, [(1, 1)]); continue
                roles = op.get('semantic_roles', {})
                is_read = any(ref['side'] == 'result' and op['results'][ref['index']].get('value_id') == value
                              for ref in roles.get('load-value', ()))
                if is_read:
                    refs = (*roles.get('address', ()), *roles.get('offsets', ()))
                    addresses = [op['operands' if r['side'] == 'operand' else 'results'][r['index']] for r in refs]
                    sources = [p for p in addresses if p.get('shape') == list(shape)]
                    if sources:
                        for p in sources:
                            connect(p.get('value_id'), value)
                        continue
                if name.startswith(('arith.', 'math.')) or name in (
                        'ttg.convert_layout', 'tt.fp_to_fp', 'tt.bitcast', 'tt.addptr', 'tt.int_to_ptr', 'tt.ptr_to_int', 'tt.atomic_rmw'):
                    for p in inputs:
                        connect(p['value_id'], value)
                    continue
                for axis in range(len(shape)):
                    seed(value, axis, ('opaque', value, axis))
        queue = deque(self.states); queued = set(queue)
        while queue:
            source = queue.popleft(); queued.discard(source)
            state = self.states[source]
            for target in edges[source]:
                old = self.states.get(target)
                new = state if old is None else old if old == state else _AMBIGUOUS
                if old != new:
                    self.states[target] = new
                    if target not in queued:
                        queue.append(target); queued.add(target)

    def axes(self, value):
        return tuple(self.states.get((value, i)) for i in range(len(self.shapes.get(value, ()))))

    @staticmethod
    def known(axis):
        return axis is not None and axis != _AMBIGUOUS and axis[0] == 'range'

    def memory_axes(self, op, p):
        shape = tuple(p.get('shape', ())); axes = [None] * len(shape)
        roles = op.get('semantic_roles', {})
        for ref in (*roles.get('address', ()), *roles.get('offsets', ())):
            address = op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
            if tuple(address.get('shape', ())) != shape:
                continue
            for i, incoming in enumerate(self.axes(address.get('value_id'))):
                if incoming is not None:
                    axes[i] = incoming if axes[i] is None or axes[i] == incoming else _AMBIGUOUS
        return tuple(axes)


def coordinate_requests(catalog, closure, *, coordinates=None, metadata_ports=()):
    """Expose native-proved projections across equal positional range copies.

    The projection's encoding comes from a real expand-dims local relation.
    Targets still require native inference; this is a finite bridge of known
    encodings, not recursive perturbation or layout construction in Python.
    """
    if coordinates is None:
        coordinates = CoordinateIndex(catalog)
    operations = {op['id']: op for op in catalog['operations']}
    metadata_ports = frozenset(metadata_ports)
    projections = defaultdict(dict)
    for relation in closure.local_configurations:
        for config in relation['configurations']:
            op = operations[config['id']]
            if op['name'] != 'tt.expand_dims' or len(config['operands']) != 1 or len(config['results']) != 1:
                continue
            source = op['operands'][0]; axes = coordinates.axes(source.get('value_id'))
            if len(source.get('shape', ())) != 1 or len(axes) != 1 or not coordinates.known(axes[0]):
                continue
            child, parent = config['operands'][0], config['results'][0]
            if child and parent:
                projections[axes[0]].setdefault(child, []).append(
                    {'operation': op['id'], 'parent_encoding': parent,
                     'source_value': source.get('value_id'), 'axis': op.get('attributes', {}).get('axis')})
    requests = {}
    for op in catalog['operations']:
        roles = op.get('semantic_roles', {})
        if op.get('kind') != 'soft-memory' or roles.get('shared-source') or roles.get('shared-destination') or any(
                p.get('pointer_address_space') == 3 for p in op['operands']):
            continue
        for role in ('load-value', 'store-value'):
            for ref in roles.get(role, ()):
                p = op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
                key = op['id'], ref['side'], ref['index']
                axes = coordinates.memory_axes(op, p)
                if len(p.get('shape', ())) != 1 or len(axes) != 1 or not coordinates.known(axes[0]) or \
                        (key not in metadata_ports and not str(p.get('element_type', '')).startswith(('f', 'bf'))):
                    continue
                for encoding, witnesses in projections.get(axes[0], {}).items():
                    if encoding in closure.port_domains.get(key, ()):
                        continue
                    request = (*key, encoding)
                    requests[request] = {'request': list(request), 'family': 'coordinate-projection',
                        'families': ['coordinate-projection'], 'arrivals': [p['encoding']],
                        'encoding_kind': 'slice', 'physical': None, 'mode': 'interface',
                        'coordinate_source': list(axes[0]), 'projection_witnesses': witnesses}
    return list(requests.values())

"""Offline, coordinate-aware layout witness diagnostics.

References never enter the candidate generator. Ordered resource slots are
preserved; only proven unit *coordinate axes* can be removed. Pointer-root
matching is reported separately from physical matching and is not a complete
mathematical/address/call-graph certificate. No GPU or cost model is imported.
"""
from collections import Counter, defaultdict, deque
import json
import re


def stable(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def port(op, ref):
    return op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]


def unit_coordinates(p, permutation=None):
    shape = p['shape']
    physical = p['physical']
    if permutation is not None:
        shape = [shape[i] for i in permutation]
        physical = {name: [[basis[i] for i in permutation] for basis in bases]
                    for name, bases in physical.items()}
    keep = [i for i, extent in enumerate(shape) if extent != 1]
    removed = set(range(len(shape))) - set(keep)
    if set(physical) != {'register', 'lane', 'warp', 'block'}:
        raise ValueError('Missing native physical resource dimensions')
    for bases in physical.values():
        for basis in bases:
            if len(basis) != len(shape) or any(basis[i] != 0 for i in removed):
                raise ValueError('Unit coordinate projection is not proved')
    return [shape[i] for i in keep], {
        resource: [[basis[i] for i in keep] for basis in bases]
        for resource, bases in physical.items()
    }, keep


def pointer_provenance(cat):
    def name(n):
        n = re.sub(r'(_?ptr|_?pointer)$', '', n.lower())
        return 'out' if n == 'output' else n
    args = {a['index']: tuple(sorted(name(n) for n in a.get('source_names', ())))
            for a in cat['arguments'] if any(t in a['type'] for t in ('!tt.ptr<', '!tt.tensordesc<'))}
    functions = {op['id'] for op in cat['operations'] if op['name'] == 'tt.func'}
    provenance = defaultdict(set)
    edges = defaultdict(set)
    descriptors = {p['value_id'] for op in cat['operations']
                   for p in (*op['operands'], *op['results'])
                   if p.get('value_id') and 'memdesc<' in p.get('type', '')}
    for op in cat['operations']:
        for p in (*op['operands'], *op['results']):
            value = p.get('value_id')
            if not value:
                continue
            provenance[value].update(args[i] for i in p.get('source_roots', ()) if i in args)
            for function in functions:
                prefix = function + '.region0.block0.arg'
                if value.startswith(prefix) and value[len(prefix):].isdecimal():
                    index = int(value[len(prefix):])
                    if index in args:
                        provenance[value].add(args[index])
        if not op['name'].startswith(('scf.', 'cf.')):
            for p in op['operands']:
                for q in op['results']:
                    if p.get('value_id') and q.get('value_id'):
                        edges[p['value_id']].add(q['value_id'])
        if op['name'] in ('ttg.memdesc_index', 'ttg.memdesc_subslice', 'ttg.memdesc_trans'):
            # A typed view carries one private storage object's content roots.
            # Reverse edges let writes to a slot reach reads through another
            # descriptor of that same object. This is may-provenance only;
            # neither address equality nor memory-version equality is claimed.
            if op['operands']:
                source = op['operands'][0].get('value_id')
                for p in op['results']:
                    value = p.get('value_id')
                    if source in descriptors and value in descriptors:
                        edges[value].add(source)
        # Preserve the provenance carried through an explicit LDS write.
        # This remains root-set evidence, not memory-version/address equality.
        roles = op.get('semantic_roles', {})
        for destination in roles.get('shared-destination', ()):
            dst = port(op, destination).get('value_id')
            for value in roles.get('store-value', ()):
                src = port(op, value).get('value_id')
                if src and dst:
                    edges[src].add(dst)
    for source, target in cat.get('control_dataflow', ()):
        edges[source].add(target)
        if source in descriptors and target in descriptors:
            edges[target].add(source)
    queue = deque(k for k, v in provenance.items() if v)
    queued = set(queue)
    while queue:
        source = queue.popleft(); queued.discard(source)
        for target in edges[source]:
            delta = provenance[source] - provenance[target]
            if delta:
                provenance[target].update(delta)
                if target not in queued:
                    queue.append(target); queued.add(target)
    return provenance


def observable_operations(cat):
    """Field-sensitive backwards liveness, with effects/control as roots.

    A scf.yield field is observable only through its corresponding live result
    or carried argument. Treating every yield operand as a root falsely demands
    last-iteration reductions whose returned flags/counters are unused.
    Unknown operations remain effect roots; no private-memory DSE is assumed.
    """
    operations = {op['id']: op for op in cat['operations']}
    definitions = {p['value_id']: op['id'] for op in cat['operations']
                   for p in op['results'] if p.get('value_id')}
    reverse = defaultdict(set)
    for source, target in cat.get('control_dataflow', ()):
        reverse[target].add(source)
    live = set(); needed = set(); queue = deque(); controlled = set()
    structured = {'scf.if', 'scf.for', 'scf.while'}
    inert = {'builtin.module', 'tt.func', 'scf.yield', 'scf.condition',
             'cf.br', 'tt.reduce.return', 'tt.scan.return'}
    pure = {'tt.load', 'hcug.buffer_load', 'ttg.local_load', 'ttg.convert_layout',
            'tt.make_range', 'tt.splat', 'tt.broadcast', 'tt.expand_dims', 'tt.reshape',
            'tt.trans', 'tt.join', 'tt.split', 'tt.cat', 'tt.gather', 'tt.bitcast',
            'tt.fp_to_fp', 'tt.addptr', 'tt.int_to_ptr', 'tt.ptr_to_int',
            'tt.reduce', 'tt.scan', 'tt.dot', 'tt.dot_scaled', 'tle.exclusive_cumsum'}

    def require(value):
        if value and value not in needed:
            needed.add(value); queue.append(value)

    def controls(op):
        while op is not None:
            if op['id'] not in controlled:
                controlled.add(op['id'])
                if op['name'] == 'scf.if':
                    live.add(op['id'])
                    for p in op['operands'][:1]: require(p.get('value_id'))
                elif op['name'] == 'scf.for':
                    live.add(op['id'])
                    for p in op['operands'][:3]: require(p.get('value_id'))
                elif op['name'] == 'scf.while':
                    live.add(op['id'])
                    for child in cat['operations']:
                        if child.get('parent_id') == op['id'] and child['name'] == 'scf.condition':
                            for p in child['operands'][:1]: require(p.get('value_id'))
            op = operations.get(op.get('parent_id'))

    def activate(op):
        if op['id'] in live:
            controls(op); return
        live.add(op['id']); controls(op)
        if op['name'] not in structured:
            for p in op['operands']: require(p.get('value_id'))

    for op in cat['operations']:
        name = op['name']; roles = op.get('semantic_roles', {})
        volatile = str(op.get('attributes', {}).get('isVolatile', 'false')).lower() == 'true'
        if roles.get('store-value') or op['kind'] == 'hard-atomic' or volatile or name == 'tt.return':
            activate(op)
        elif name == 'cf.cond_br':
            live.add(op['id']); controls(op)
            for p in op['operands'][:1]: require(p.get('value_id'))
        elif name not in structured | inert | pure and not name.startswith(('arith.', 'math.')):
            activate(op)
    while queue:
        value = queue.popleft()
        for source in reverse.get(value, ()):
            require(source)
        if value in definitions:
            activate(operations[definitions[value]])
        elif '.region' in value:
            owner = operations.get(value.split('.region', 1)[0])
            if owner is not None:
                controls(owner)
    return live


def reduction_coordinates(cat):
    """A canonical iteration convention for plain two-axis sum domains.

    The reduced coordinate precedes the retained coordinate. Only actual
    same-shape pointwise/SCF value relations propagate this convention; views,
    gathers, conflicting reductions and instruction layouts are boundaries.
    This proves the coordinate permutation, not equality of address formulas.
    """
    if any(op.get('kind') == 'coupled-compute' for op in cat['operations']):
        return {}, []
    shapes = {p['value_id']: tuple(p['shape']) for op in cat['operations']
              for p in (*op['operands'], *op['results']) if p.get('tensor') and
              len(p.get('shape', ())) == 2 and min(p['shape']) > 1 and
              p.get('pointer_address_space') is None and p.get('value_id')}
    parent = {v: v for v in shapes}
    def root(value):
        while parent[value] != value:
            parent[value] = parent[parent[value]]; value = parent[value]
        return value
    def union(a, b):
        if a in parent and b in parent and shapes[a] == shapes[b]:
            a, b = root(a), root(b)
            if a != b: parent[max(a, b)] = min(a, b)
    for a, b in cat.get('control_dataflow', ()):
        union(a, b)
    for op in cat['operations']:
        if not (op['name'].startswith(('arith.', 'math.')) or
                op['name'] in ('ttg.convert_layout', 'tt.bitcast', 'tt.fp_to_fp')):
            continue
        values = [p['value_id'] for p in (*op['operands'], *op['results']) if p.get('value_id') in parent]
        for value in values[1:]: union(values[0], value)
    axes = defaultdict(set); anchors = defaultdict(list)
    children = defaultdict(list)
    for op in cat['operations']: children[op.get('parent_id')].append(op['name'])
    for op in cat['operations']:
        if op['name'] != 'tt.reduce' or len(op['operands']) != 1 or children[op['id']] != ['arith.addf', 'tt.reduce.return']:
            continue
        p = op['operands'][0]; value = p.get('value_id')
        if value not in parent or not str(p.get('element_type', '')).startswith(('f', 'bf')):
            continue
        axis = int(str(op['attributes']['axis']).split(':')[0])
        axes[root(value)].add(axis); anchors[root(value)].append(op['id'])
    mappings = {}; proofs = []
    for group, choices in axes.items():
        if len(choices) != 1: continue
        axis = next(iter(choices)); permutation = (axis, 1 - axis)
        values = [value for value in parent if root(value) == group]
        for value in values: mappings[value] = permutation
        if permutation != (0, 1):
            proofs.append({'anchors': anchors[group], 'permutation': list(permutation),
                           'convention': 'reduced-coordinate,retained-coordinate',
                           'value_count': len(values), 'address_equality_certified': False})
    return mappings, proofs


def readonly_descriptor_capabilities(cat):
    """Drop a write permission only when the whole private object is read-only.

    This is a capability qualifier, not a swizzle/dtype/shape normalization.
    Views, control-flow carrying, raw pointers and writes remain conservative
    boundaries. Both spelling variants must identify a unique initialized LDS
    allocation with only typed loads (and optional deallocation).
    """
    uses = defaultdict(list)
    for op in cat['operations']:
        for p in op['operands']:
            if p.get('value_id'): uses[p['value_id']].append(op)
    values = set(); proofs = []
    for op in cat['operations']:
        if op['name'] != 'ttg.local_alloc' or not op.get('semantic_roles', {}).get('store-value'):
            continue
        for p in op['results']:
            value = p.get('value_id')
            if 'memdesc<' not in p.get('type', '') or not value or not uses[value]:
                continue
            if all(user['name'] == 'ttg.local_dealloc' or (
                    user['name'] == 'ttg.local_load' and any(
                        port(user, ref).get('value_id') == value
                        for ref in user.get('semantic_roles', {}).get('shared-source', ())))
                   for user in uses[value]):
                values.add(value)
                if ', mutable>' in p['type']:
                    proofs.append({'allocation': op['id'], 'descriptor': value,
                                   'unique_initializer_typed_reads_only': True,
                                   'unused_write_capability': True})
    return values, proofs


def signatures(cat):
    physical = Counter(); rooted = Counter(); records = {}; unsupported = []
    roots = pointer_provenance(cat)
    observable = observable_operations(cat)
    coordinates, coordinate_proofs = reduction_coordinates(cat)
    readonly_descriptors, descriptor_proofs = readonly_descriptor_capabilities(cat)
    dead = []
    for op in cat['operations']:
        roles = op.get('semantic_roles', {})
        if op['id'] not in observable:
            if roles:
                dead.append({'operation': op['id'], 'name': op['name'],
                             'reason': 'no observable SSA/control use; per-field SCF correspondence'})
            continue
        shared = bool(roles.get('shared-source') or roles.get('shared-destination') or
                      any(port(op, ref).get('pointer_address_space') == 3
                          for ref in roles.get('address', ())))
        address = set()
        for ref in (*roles.get('address', ()), *roles.get('offsets', ())):
            address.update(roots[port(op, ref).get('value_id', '')])
        entries = [(role, ref) for role, refs in roles.items()
                   if role not in ('address', 'mask', 'offsets') for ref in refs]
        if op['kind'] == 'hard-atomic':
            entries += [('atomic-' + side + '-' + str(i), {'side': side, 'index': i})
                        for side, key in [('operand', 'operands'), ('result', 'results')]
                        for i, p in enumerate(op[key]) if p.get('tensor')]
        axis = None
        raw_axis = op.get('attributes', {}).get('axis')
        if raw_axis is not None:
            axis = int(str(raw_axis).split(':')[0])
            inputs = [port(op, ref) for ref in roles.get('reduce-input', ())]
            inputs += [port(op, ref) for ref in roles.get('scan-input', ())]
            if inputs and 'physical' in inputs[0]:
                permutation = coordinates.get(inputs[0].get('value_id'))
                if permutation is not None:
                    axis = permutation.index(axis)
                keep = unit_coordinates(inputs[0], permutation)[2]
                axis = keep.index(axis) if axis in keep else 'unit-axis'
        for role, ref in entries:
            p = port(op, ref)
            info = {'operation': op['id'], 'name': op['name'], 'role': role}
            if p.get('tensor'):
                if 'physical' not in p:
                    unsupported.append(dict(info, type=p.get('type')))
                    continue
                shape, layout, keep = unit_coordinates(p, coordinates.get(p.get('value_id')))
                # Scalar/tensor spelling is interchangeable only for an
                # all-unit domain with all coordinate components proved zero.
                if not shape:
                    continue
                dtype = ref.get('logical_dtype', p.get('element_type'))
                instruction = re.findall(r'(?:version|instrShape|isTransposed|mmacLayout|kWidth)\s*=\s*(\[[^\]]*\]|[^,}>]+)', p.get('encoding', ''))
                space = 'shared' if shared else 'global' if role in ('load-value', 'store-value') else 'compute'
                key = stable([role, space, shape, dtype, instruction,
                              axis if role.startswith(('reduce', 'scan')) else None, layout])
                info.update(shape=shape, original_shape=p['shape'], dtype=dtype,
                            space=space, physical=layout, encoding=p.get('encoding'))
            elif role in ('shared-source', 'shared-destination') and 'memdesc<' in p.get('type', ''):
                descriptor = p['type']
                if p.get('value_id') in readonly_descriptors:
                    descriptor = descriptor.replace(', mutable>', '>')
                key = stable([role, 'shared-descriptor', re.sub(r'\s+', '', descriptor)])
                info.update(type=p['type'], space='shared')
            else:
                continue
            physical[key] += 1
            source = sorted(roots[p.get('value_id', '')])
            rooted[stable([key, sorted(address), source])] += 1
            records[key] = dict(info, address_roots=sorted(address), data_roots=source)
    return {'num_warps': cat['num_warps'], 'physical': physical, 'rooted': rooted,
            'records': records, 'unsupported': unsupported, 'dead_anchors': dead,
            'coordinate_normalizations': coordinate_proofs,
            'descriptor_capability_normalizations': descriptor_proofs}


def compare(target, candidate):
    if 'physical' not in target:
        target = signatures(target)
    if 'physical' not in candidate:
        candidate = signatures(candidate)
    same_topology = target['num_warps'] == candidate['num_warps']
    missing = target['physical'] - candidate['physical'] if same_topology else target['physical']
    rooted_missing = target['rooted'] - candidate['rooted'] if same_topology else target['rooted']
    return {'same_topology': same_topology, 'wanted': sum(target['physical'].values()),
            'layout_applicable':bool(target['physical']),
            'no_tensor_layout_contract':not target['physical'] and not candidate['physical']
                and not target['unsupported'] and not candidate['unsupported'],
            'matched': sum(target['physical'].values()) - sum(missing.values()),
            'layout_match': bool(target['physical']) and not missing and not target['unsupported'],
            'pointer_roots_match': bool(target['physical']) and not missing and not rooted_missing and not target['unsupported'],
            'complete_operator_certificate': False,
            'missing': [dict(target['records'][key], count=count) for key, count in missing.items()],
            'unsupported': target['unsupported'], 'dead_reference_anchors': target.get('dead_anchors', []),
            'reference_coordinate_normalizations': target.get('coordinate_normalizations', []),
            'candidate_coordinate_normalizations': candidate.get('coordinate_normalizations', []),
            'reference_descriptor_capability_normalizations': target.get('descriptor_capability_normalizations', []),
            'candidate_descriptor_capability_normalizations': candidate.get('descriptor_capability_normalizations', [])}

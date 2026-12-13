"""Offline candidate/reference signatures; never imported by candidate policy.

Typed ports and ABI source roots distinguish equal-shaped memory operations.
Descriptor field-count differences do not change the identity of their base.
"""
from collections import Counter
import json


def physical_key(kind, tensor):
    physical = tensor['physical']
    aliases = {'register': 'reg_bases', 'lane': 'lane_bases', 'warp': 'warp_bases', 'block': 'block_bases'}
    bases = {name: physical.get(name, physical.get(alias, [])) for name, alias in aliases.items()}
    # Only extent-one axes may be projected. Keep every ordered basis, including
    # zeros and their multiplicity, and compare the actual wave count outside
    # this signature. A unit-axis view is not permission to change the launch.
    shape = tensor['shape']
    axes = [index for index, extent in enumerate(shape) if extent != 1]
    if len(axes) != len(shape):
        for dimension, vectors in bases.items():
            if any(len(vector) != len(shape) for vector in vectors):
                raise ValueError('Physical basis rank does not match tensor shape')
            bases[dimension] = [[vector[axis] for axis in axes] for vector in vectors]
        shape = [shape[axis] for axis in axes]
    def dtype_name(name):
        name = str(name).removeprefix('torch.')
        return {'float16':'fp16','f16':'fp16','float32':'fp32','f32':'fp32',
                'float64':'fp64','f64':'fp64','bfloat16':'bf16','int8':'i8','uint8':'u8',
                'int16':'i16','int32':'i32','int64':'i64','bool':'i1'}.get(name,name)
    return json.dumps([kind, shape, dtype_name(tensor.get('element_type', tensor.get('dtype'))), bases],
                      sort_keys=True, separators=(',', ':'))


def catalog_anchors(catalog, trace_roots=False):
    def role_signatures(op, role):
        result = []
        for ref in op.get('semantic_roles', {}).get(role, ()):
            port = op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
            if not port.get('tensor'): continue
            if 'physical' not in port or 'element_type' not in port:
                raise ValueError('Native typed physical port evidence is incomplete')
            result.append({'shape':port['shape'],'element_type':ref.get('logical_dtype',port['element_type']),
                           'physical':port['physical']})
        return result
    values = []
    abi = {argument['index']: tuple(sorted(set(argument.get('source_names', ()))))
           for argument in catalog.get('arguments', ())}
    pointer_slots = {}
    by_name = {}
    for argument in catalog.get('arguments', ()):
        if argument.get('type', '').startswith(('!tt.ptr<', 'tensor<')):
            by_name.setdefault(abi[argument['index']], []).append(argument['index'])
    for names, indices in by_name.items():
        for slot, index in enumerate(sorted(indices)):
            pointer_slots[index] = names + (('pointer-slot:' + str(slot),) if len(indices) > 1 else ())
    def roots(indices):
        result = []
        for index in indices:
            names = abi.get(index)
            if not names: raise ValueError('A pointer ABI root has no source-name provenance')
            # Software descriptors can lower into different numbers of fields.
            # Canonicalize the native pointer root by its exported formal name,
            # never by the unstable flattened ABI index.
            result.append(pointer_slots.get(index, names))
        return sorted(set(result))
    def address_roots(op):
        return roots({root for role in ('address', 'offsets', 'shared-source', 'shared-destination')
                      for ref in op.get('semantic_roles', {}).get(role, ())
                      for root in op['operands' if ref['side'] == 'operand' else 'results'][ref['index']].get('source_roots', ())})
    def shared(op):
        roles = op.get('semantic_roles', {})
        return bool(roles.get('shared-source') or roles.get('shared-destination') or any(
            op['operands' if ref['side'] == 'operand' else 'results'][ref['index']].get('pointer_address_space') == 3
            for ref in roles.get('address', ())))
    def tensors(op, role):
        result = role_signatures(op, role)
        if not trace_roots: return result
        refs = [ref for ref in op.get('semantic_roles', {}).get(role, ())
                if op['operands' if ref['side'] == 'operand' else 'results'][ref['index']].get('tensor')]
        for tensor, ref in zip(result, refs):
            port = op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
            if 'source_roots' not in port: raise ValueError('Native ABI-root provenance is unavailable')
            tensor['source_roots'] = (address_roots(op) if ref.get('logical_dtype') and role == 'load-value'
                                      else roots(port['source_roots']))
        return result
    def key(kind, tensor, op):
        physical = physical_key(kind, tensor)
        if not trace_roots: return physical
        return json.dumps([physical, tensor['source_roots'] if trace_roots is True else None,
                           address_roots(op), shared(op)], separators=(',', ':'))
    for op in catalog['operations']:
        # Pipeline-created LDS reads/writes have no pre-pipeline counterpart.
        # Their full space/root/ownership contract is checked after lowering.
        if trace_roots == 'address' and shared(op): continue
        for role, kind in (('load-value', 'load'), ('store-value', 'store'), ('reduce-input', 'reduce')):
            values.extend(key(kind, tensor, op) for tensor in tensors(op, role))
        if op['name'] == 'tt.dot':
            dot = [(role, key('dot-port', tensor, op)) for role in ('mma-lhs', 'mma-rhs', 'mma-result')
                   for tensor in tensors(op, role)]
            if dot:
                values.append(json.dumps(['dot', dot if trace_roots else sorted(item[1] for item in dot)]))
    return Counter(values)


"""Generic model context from launch metadata, without operator/name adapters.

ABI positions and scalar values are binding/provenance only. The native producer
derives physical scale facts; raw argument values are never predictor columns.
"""
import json
import math
import re
import sys
from functools import lru_cache
from itertools import combinations
from contextvars import ContextVar

SCHEMA = 'hcu-layout-execution-context-v1'
OPTION = 'layout_execution_context'
MAX_EXACT = 2**53 - 1
BUFFER_DESCRIPTOR_BYTES = 2**31 - 2
# Host cached kernels rebuild only the reinterpret proofs that were present
# in their original binding. This one-shot override is thread/context-local
# and never changes option fields, source signatures or default cache keys.
_REINTERPRET_REBIND_PATHS = ContextVar('layout_reinterpret_rebind_paths', default=None)


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def canonical_grid(grid):
    if grid is None:
        return None
    if not isinstance(grid, (tuple, list)) or not 1 <= len(grid) <= 3:
        raise ValueError('model context needs a one to three dimensional launch grid')
    values = list(grid) + [1] * (3 - len(grid))
    if any(type(x) is not int or not 0 <= x <= 2**31 - 1 for x in values):
        raise ValueError('model context grid must contain nonnegative i32 integers')
    if math.prod(values) > MAX_EXACT:
        raise ValueError('model context CTA count exceeds exact feature range')
    return values


def _get(args, path):
    value = args[path[0]]
    for index in path[1:]:
        if _is_descriptor(value):
            value = _descriptor_fields(value)[index]
        else:
            value = value[index]
    return value


def _is_descriptor(value):
    return all(hasattr(value, name) for name in ('base', 'shape', 'strides', 'block_shape', 'padding'))


def _descriptor_fields(value, block_shape=None):
    """Match HCU's descriptor-to-pointer pass and launcher, including duplicate ports.

    This context is enabled by the HCU backend, which rewrites descriptors before
    the layout slot. Opaque hardware descriptor ABIs need a separate contract.
    """
    if not _is_descriptor(value):
        raise ValueError('model descriptor binding changed type')
    shape, strides, block = list(value.shape), list(value.strides), list(value.block_shape)
    rank = len(shape)
    if (not 1 <= rank <= 5 or len(strides) != rank or len(block) != rank or
            any(type(x) is not int or not 0 < x < 2**31 for x in shape) or
            any(type(x) is not int or not 0 <= x <= MAX_EXACT for x in strides) or
            any(type(x) is not int or x <= 0 or x & (x - 1) for x in block) or
            strides[-1] != 1 or value.padding not in ('zero', 'nan') or
            (block_shape is not None and block != block_shape)):
        raise ValueError('invalid descriptor metadata for decomposed HCU ABI')
    return [value.base, *shape, *strides, value.padding == 'nan', *shape, *strides]


def _raw_tensor(value, *, include_allocation=True):
    if not all(hasattr(value, name) for name in ('shape', 'stride', 'element_size')):
        return None
    shape = [int(x) for x in value.shape]
    strides = [int(x) for x in value.stride()]
    size = int(value.element_size())
    if len(shape) != len(strides) or len(shape) > 32 or size not in (1, 2, 4, 8, 16):
        raise ValueError('invalid tensor metadata in model execution context')
    if any(x < 0 or x > MAX_EXACT for x in shape + strides):
        raise ValueError('tensor metadata exceeds supported exact nonnegative range')
    span = 0 if not math.prod(shape) else 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    if max(math.prod(shape), span) * size > MAX_EXACT:
        raise ValueError('tensor byte extent exceeds exact feature range')
    metadata = dict(shape=shape, strides=strides, element_bytes=size)
    torch = sys.modules.get('torch')
    if (include_allocation and torch is not None and type(value) is getattr(torch, 'Tensor', None)
            and span and value.storage_offset() == 0):
        allocation_bytes = value.untyped_storage().nbytes()
        if span * size <= allocation_bytes <= BUFFER_DESCRIPTOR_BYTES:
            metadata['base_allocation_bytes'] = allocation_bytes
    return metadata


def _reinterpret_shape(shape, strides, source_bytes, abi_bytes):
    # The last dimension is an adjacent byte extent. Every outer step must
    # be integral in the new ABI unit as well. Do not invent a logical view
    # for a noncontiguous or fractional interpretation.
    if (not shape or len(shape) != len(strides) or not all(n > 0 for n in shape) or
            strides[-1] != 1 or shape[-1] * source_bytes % abi_bytes or
            any(stride * source_bytes % abi_bytes for stride in strides[:-1])):
        raise ValueError('reinterpretation has no exact adjacent ABI-element view')
    result_shape = list(shape[:-1]) + [shape[-1] * source_bytes // abi_bytes]
    result_strides = [stride * source_bytes // abi_bytes for stride in strides[:-1]] + [1]
    if (any(n < 0 or n > MAX_EXACT for n in result_shape + result_strides) or
            max(math.prod(result_shape), 1 + sum((n - 1) * s for n, s in zip(result_shape, result_strides))) * abi_bytes > MAX_EXACT):
        raise ValueError('reinterpretation extent exceeds exact model range')
    return result_shape, result_strides


def _tensor(value, *, include_allocation=True, check_reinterpret=False):
    metadata = _raw_tensor(value, include_allocation=include_allocation)
    if metadata is None or not check_reinterpret:
        return metadata
    from .jit import TensorWrapper
    if type(value) is not TensorWrapper:
        return metadata
    from triton._utils import canonicalize_dtype, get_primitive_bitwidth
    try:
        abi_dtype = canonicalize_dtype(value.dtype)
        abi_bits = get_primitive_bitwidth(abi_dtype)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError('unsupported reinterpretation ABI dtype in model context') from exc
    abi_bytes = max(1, (abi_bits + 7) // 8)
    if abi_bytes == metadata['element_bytes']:
        # Ordinary same-width reinterpretation already has the correct byte
        # view, and retains its previous metadata/cache contract.
        return metadata
    torch = sys.modules.get('torch')
    base = value.base
    if torch is None or type(base) is not getattr(torch, 'Tensor', None):
        raise ValueError('width-changing reinterpretation needs a real TensorWrapper storage tensor')
    physical = _raw_tensor(base, include_allocation=include_allocation)
    if physical is None or any(physical[key] != metadata[key] for key in ('shape', 'strides', 'element_bytes')):
        raise ValueError('reinterpretation wrapper does not describe its source byte view')
    try:
        source_dtype = canonicalize_dtype(base.dtype)
        source_bits = get_primitive_bitwidth(source_dtype)
        address, source_address = value.data_ptr(), base.data_ptr()
        storage = base.untyped_storage()
        storage_bytes = storage.nbytes()
        storage_base = storage.data_ptr()
        offset_bytes = source_address - storage_base
        if offset_bytes != base.storage_offset() * physical['element_bytes']:
            raise ValueError('reinterpretation source storage offset is inconsistent')
    except (AttributeError, KeyError, RuntimeError, TypeError, NotImplementedError) as exc:
        raise ValueError('reinterpretation source storage metadata unavailable') from exc
    source_bytes = physical['element_bytes']
    if (source_bits != source_bytes * 8 or abi_bits != abi_bytes * 8 or not abi_bits or
            address != source_address or address <= 0 or storage_base <= 0 or address % abi_bytes or offset_bytes < 0 or
            offset_bytes % abi_bytes or storage_bytes <= offset_bytes or storage_bytes > MAX_EXACT):
        raise ValueError('reinterpretation requires a same naturally aligned byte address and known storage range')
    shape = physical['shape']; strides = physical['strides']
    result_shape, result_strides = _reinterpret_shape(shape, strides, source_bytes, abi_bytes)
    source_span = (1 + sum((n - 1) * s for n, s in zip(shape, strides))) * source_bytes
    if offset_bytes + source_span > storage_bytes:
        raise ValueError('reinterpretation source byte view exceeds actual storage')
    result = dict(shape=result_shape, strides=result_strides, element_bytes=abi_bytes,
        reinterpret_storage=dict(binding='triton.runtime.TensorWrapper', same_address=True,
            source_dtype=source_dtype, abi_dtype=abi_dtype, element_bytes=source_bytes,
            shape=shape, strides=strides, storage_offset_bytes=offset_bytes, storage_bytes=storage_bytes))
    if 'base_allocation_bytes' in physical:
        result['base_allocation_bytes'] = physical['base_allocation_bytes']
    return result


def _validate_reinterpret_storage(tensor):
    from triton._utils import canonicalize_dtype, get_primitive_bitwidth
    proof = tensor['reinterpret_storage']
    keys = {'binding','same_address','source_dtype','abi_dtype','element_bytes','shape','strides','storage_offset_bytes','storage_bytes'}
    if (type(proof) is not dict or set(proof) != keys or proof['binding'] != 'triton.runtime.TensorWrapper' or
            proof['same_address'] is not True or type(proof['source_dtype']) is not str or type(proof['abi_dtype']) is not str):
        raise ValueError('invalid reinterpretation source storage proof')
    try:
        if canonicalize_dtype(proof['source_dtype'])!=proof['source_dtype'] or canonicalize_dtype(proof['abi_dtype'])!=proof['abi_dtype']:
            raise ValueError('noncanonical reinterpretation storage dtype')
        source_bits = get_primitive_bitwidth(proof['source_dtype'])
        abi_bits = get_primitive_bitwidth(proof['abi_dtype'])
    except KeyError as exc:
        raise ValueError('unknown reinterpretation storage dtype') from exc
    source_bytes, abi_bytes = proof['element_bytes'], tensor['element_bytes']
    shape, strides = proof['shape'], proof['strides']
    if (type(source_bytes) is not int or source_bytes not in (1,2,4,8,16) or source_bytes == abi_bytes or
            source_bits != source_bytes * 8 or abi_bits != abi_bytes * 8 or not abi_bits or
            type(shape) is not list or type(strides) is not list or not 0 < len(shape) <= 32 or len(shape)!=len(strides) or
            any(type(n) is not int or not 0 < n <= MAX_EXACT for n in shape) or
            any(type(s) is not int or not 0 <= s <= MAX_EXACT for s in strides)):
        raise ValueError('invalid source view of reinterpretation')
    result_shape, result_strides = _reinterpret_shape(shape, strides, source_bytes, abi_bytes)
    if (result_shape, result_strides) != (tensor['shape'],tensor['strides']):
        raise ValueError('reinterpretation source and ABI byte views are not equivalent')
    size, offset = proof['storage_bytes'], proof['storage_offset_bytes']
    span = (1+sum((n-1)*s for n,s in zip(shape,strides)))*source_bytes
    if (type(size) is not int or type(offset) is not int or not 0<=offset<size<=MAX_EXACT or offset%abi_bytes or
            offset%source_bytes or offset+span>size or
            ('base_allocation_bytes' in tensor and (offset or tensor['base_allocation_bytes']!=size))):
        raise ValueError('reinterpretation proof does not fit source storage')


def _snapshot(template, values, *, include_allocation=True, check_reinterpret=False):
    row = {k: v for k, v in template.items() if k not in ('value', 'tensor')}
    value = _get(values, row['path'])
    kind = row['kind']
    if kind == 'integer':
        bits, unsigned = row['bits'], row['unsigned']
        if type(value) not in (int, bool):
            raise ValueError('integer model binding changed type')
        value = int(value)
        lo, hi = (0, 2**bits - 1) if unsigned else (-(2**(bits-1)), 2**(bits-1)-1)
        if not lo <= value <= hi or abs(value) > MAX_EXACT:
            raise ValueError('integer model binding outside exact ABI range')
        row['value'] = value
    elif kind == 'pointer':
        row['tensor'] = _tensor(value, include_allocation=include_allocation, check_reinterpret=check_reinterpret)
    return row


def _storage_separation(rows, values):
    pointers = [row for row in rows if row['kind'] == 'pointer' and row['tensor'] is not None]
    if len(pointers) > 64:
        return []
    intervals = []
    for row in pointers:
        value = _get(values, row['path'])
        storage_api = getattr(value, 'untyped_storage', None)
        device = getattr(value, 'device', None)
        if storage_api is None or getattr(device, 'type', None) != 'cuda':
            continue
        try:
            storage = storage_api()
            address, base, size = value.data_ptr(), storage.data_ptr(), storage.nbytes()
        except (AttributeError, RuntimeError, TypeError, NotImplementedError):
            continue
        if base > 0 and size > 0 and base <= address < base + size:
            intervals.append((row['index'], device, base, base + size))
    # Retain only canonical ABI relations. The binding and cache never contain addresses.
    return [[i, j] for (i, a_device, a_start, a_end), (j, b_device, b_start, b_end)
            in combinations(intervals, 2)
            if a_device == b_device and (a_end <= b_start or b_end <= a_start)]


def bind_context(bound_args, specialization, grid, *, check_storage=False, check_reinterpret=False):
    values = list(bound_args.values())
    arguments = []
    reinterpret_paths = _REINTERPRET_REBIND_PATHS.get()
    if reinterpret_paths is not None:
        # Consume the override for this binding only. Nested launches during
        # compilation have their ordinary backend-selected capture policy.
        _REINTERPRET_REBIND_PATHS.set(None)

    def visit(spec, path):
        # JIT specialization trees store (type, attributes) at scalar leaves.
        if not (isinstance(spec, tuple) and len(spec) == 2 and isinstance(spec[0], str)):
            for index, item in enumerate(spec):
                visit(item, path + [index])
            return
        typename = spec[0]
        if typename == 'constexpr':
            return
        if typename.startswith('tensordesc'):
            match = re.fullmatch(r'tensordesc<([^\[\]<>]+)\[([0-9, ]+)\]>', typename)
            if not match:
                raise ValueError('unsupported descriptor specialization in model context')
            block = [int(x.strip()) for x in match[2].split(',')]
            _descriptor_fields(_get(values, path), block)
            rank = len(block)
            leaves = ['*' + match[1]] + ['i64'] * (2 * rank) + ['i1'] + ['i32'] * rank + ['i64'] * rank
            for index, leaf in enumerate(leaves):
                visit((leaf, None), path + [index])
            return
        integer = re.fullmatch(r'([iu])(1|8|16|32|64)', typename)
        row = dict(index=len(arguments), path=path,
                   kind='integer' if integer else 'pointer' if typename.startswith('*') else 'other')
        if integer:
            row.update(bits=int(integer[2]), unsigned=integer[1] == 'u' or integer[2] == '1')
        eligible_view = row['kind'] == 'pointer' and (
            tuple(path) in reinterpret_paths if reinterpret_paths is not None else check_reinterpret is True)
        if eligible_view:
            try:
                bound = _snapshot(row, values, check_reinterpret=True)
                proof = (bound.get('tensor') or {}).get('reinterpret_storage')
                if proof is not None and (not typename.startswith('*') or typename[1:].removeprefix('k') != proof['abi_dtype']):
                    raise ValueError('reinterpretation wrapper dtype disagrees with launch specialization')
            except ValueError:
                # An unproved byte view keeps exactly its old raw metadata.
                # Native ABI validation may skip the model, without preventing
                # this otherwise supported ordinary kernel launch.
                bound = _snapshot(row, values)
        else:
            bound = _snapshot(row, values)
        arguments.append(bound)

    for index, item in enumerate(specialization):
        visit(item, [index])
    doc = dict(schema=SCHEMA, origin='jit.bound_args+grid',
               launch_arity=len(values), grid=canonical_grid(grid), arguments=arguments)
    if check_storage:
        doc['storage_separation'] = _storage_separation(arguments, values)
    payload = _encode(doc)
    _validate_encoded_context(payload)
    return payload


def parse_context(payload):
    if type(payload) is not str or len(payload) > 65536:
        raise ValueError('invalid model execution context serialization')
    doc = json.loads(payload)
    required = {'schema', 'origin', 'launch_arity', 'grid', 'arguments'}
    if (type(doc) is not dict or set(doc) not in (required, required | {'storage_separation'})
            or doc['schema'] != SCHEMA or doc['origin'] != 'jit.bound_args+grid'
            or type(doc['launch_arity']) is not int or not 0 <= doc['launch_arity'] <= 1024
            or type(doc['arguments']) is not list or len(doc['arguments']) > 1024):
        raise ValueError('invalid generic model execution context')
    if canonical_grid(doc['grid']) != doc['grid']:
        raise ValueError('model context grid is not canonical')
    paths = set()
    for index, row in enumerate(doc['arguments']):
        if type(row) is not dict or row.get('index') != index or row.get('kind') not in ('integer', 'pointer', 'other'):
            raise ValueError('invalid model context ABI binding')
        path = row.get('path')
        if (type(path) is not list or not 1 <= len(path) <= 32 or
                any(type(x) is not int or not 0 <= x < 1024 for x in path) or
                path[0] >= doc['launch_arity'] or tuple(path) in paths):
            raise ValueError('invalid model context argument path')
        paths.add(tuple(path))
        common = {'index', 'path', 'kind'}
        if row['kind'] == 'integer':
            if (set(row) != common | {'bits', 'unsigned', 'value'} or
                    row['bits'] not in (1, 8, 16, 32, 64) or type(row['unsigned']) is not bool or
                    type(row['value']) is not int):
                raise ValueError('invalid model context integer')
            lo, hi = (0, 2**row['bits'] - 1) if row['unsigned'] else (-(2**(row['bits']-1)), 2**(row['bits']-1)-1)
            if not lo <= row['value'] <= hi or abs(row['value']) > MAX_EXACT:
                raise ValueError('model context integer exceeds exact ABI range')
        elif row['kind'] == 'pointer':
            if set(row) != common | {'tensor'}:
                raise ValueError('invalid model context pointer')
            t = row['tensor']
            if t is not None:
                keys = {'shape', 'strides', 'element_bytes'}
                optional = {'base_allocation_bytes','reinterpret_storage'}
                if type(t) is not dict or not keys <= set(t) <= keys | optional:
                    raise ValueError('invalid model context tensor')
                class Metadata:
                    shape = t['shape']
                    def stride(self): return t['strides']
                    def element_size(self): return t['element_bytes']
                if _tensor(Metadata()) != {k: t[k] for k in keys}:
                    raise ValueError('noncanonical model tensor metadata')
                if 'reinterpret_storage' in t:
                    _validate_reinterpret_storage(t)
                if 'base_allocation_bytes' in t:
                    allocation_bytes = t['base_allocation_bytes']
                    span = 1 + sum((n - 1) * stride for n, stride in zip(t['shape'], t['strides']))
                    if (type(allocation_bytes) is not int or not math.prod(t['shape']) or
                            not span * t['element_bytes'] <= allocation_bytes <= BUFFER_DESCRIPTOR_BYTES):
                        raise ValueError('invalid base allocation extent')
        elif set(row) != common:
            raise ValueError('invalid model context opaque argument')
    if 'storage_separation' in doc:
        relations = doc['storage_separation']
        if type(relations) is not list or len(relations) > 2016:
            raise ValueError('invalid model context storage separation')
        previous = [-1, -1]
        for pair in relations:
            if (type(pair) is not list or len(pair) != 2 or any(type(i) is not int for i in pair) or
                    not 0 <= pair[0] < pair[1] < len(doc['arguments']) or pair <= previous or
                    any(doc['arguments'][i].get('tensor') is None for i in pair)):
                raise ValueError('invalid model context storage separation pair')
            previous = pair
    if _encode(doc) != payload:
        raise ValueError('model execution context is not canonical')
    return doc


@lru_cache(maxsize=128)
def _validate_encoded_context(payload):
    # The serialized payload is immutable. Actual arguments were sampled
    # above on this launch, including any required storage relationships.
    parse_context(payload)


def _matches_bindings(doc, args):
    rows = doc['arguments']
    current = []
    for row in rows:
        tensor = row.get('tensor') or {}
        proof_bound = 'reinterpret_storage' in tensor
        if proof_bound:
            try:
                actual = _snapshot(row, args, include_allocation='base_allocation_bytes' in tensor,
                                   check_reinterpret=True)
            except ValueError:
                return False
        else:
            actual = _snapshot(row, args, include_allocation='base_allocation_bytes' in tensor)
        current.append(actual)
    return (current == rows and
            ('storage_separation' not in doc or _storage_separation(rows, args) == doc['storage_separation']))


def _validate_launch_context(doc, args, grid):
    if len(args) != doc['launch_arity'] or canonical_grid(list(grid)) != doc['grid']:
        raise ValueError('model execution context launch/grid mismatch')
    if not _matches_bindings(doc, args):
        raise ValueError('model execution context launch argument metadata mismatch')


def validate_launch(payload, args, grid):
    _validate_launch_context(parse_context(payload), args, grid)


def bind_storage_views(doc, args):
    """Snapshot relative pointer views without storing raw addresses in cache keys."""
    pointers = [row for row in doc['arguments'] if row['kind'] == 'pointer']
    if not pointers or len(pointers) > 64:
        return ''
    groups = {}
    views = []
    for row in pointers:
        value = _get(args, row['path'])
        device = getattr(value, 'device', None)
        if getattr(device, 'type', None) != 'cuda' or row['tensor'] is None:
            return ''
        try:
            storage = value.untyped_storage()
            base, address, size = storage.data_ptr(), value.data_ptr(), storage.nbytes()
        except (AttributeError, RuntimeError, TypeError, NotImplementedError):
            return ''
        offset = address - base
        tensor = row['tensor']
        span = (1 + sum((n - 1)*s for n,s in zip(tensor['shape'], tensor['strides'])))*tensor['element_bytes']
        if base <= 0 or not 0 <= offset < size <= BUFFER_DESCRIPTOR_BYTES or offset + span > size:
            return ''
        for other_device, other_base, other_size in groups:
            if device != other_device or (base, size) == (other_base, other_size):
                continue
            if max(base, other_base) < min(base + size, other_base + other_size):
                return ''
        group = groups.setdefault((device,base,size), len(groups))
        views.append(dict(index=row['index'], group=group, offset_bytes=offset, allocation_bytes=size))
    return _encode(views)


def rebind_compiled_kernel(kernel, grid, args, backend=None):
    """Specialize a host-cached kernel again when its actual workload changes.

    Custom host caches may reuse a CompiledKernel across grids or tensor
    metadata. Keep the low-level guard strict, and use the ordinary JIT cache
    to obtain a model-scored specialization for this complete launch binding.
    """
    payload = getattr(kernel.metadata, OPTION, '')
    if not payload:
        return None
    doc = parse_context(payload)
    if len(args) != doc['launch_arity']:
        raise ValueError('model execution context launcher ABI mismatch')
    actual_grid = canonical_grid(list(grid))
    storage = getattr(kernel.metadata, 'layout_storage_context', '')
    if (actual_grid == doc['grid'] and _matches_bindings(doc, args)
            and (not storage or bind_storage_views(doc, args) == storage)):
        return None
    source = kernel.src
    if not hasattr(source, 'fn') or len(source.fn.arg_names) != len(args):
        raise ValueError('model execution context requires matching ASTSource binding')
    if backend is None:
        from triton.compiler import make_backend
        backend = make_backend(kernel.metadata.target)
    if (not (getattr(backend, 'uses_layout_execution_context', lambda: False)() or
             getattr(backend, 'uses_default_layout', lambda _: False)({})) or
            backend.hash() != kernel._layout_rebind_backend_hash):
        raise ValueError('model execution context cannot rebind under a different compile policy')
    from dataclasses import fields
    options = {field.name: getattr(kernel.metadata, field.name)
               for field in fields(type(backend.parse_options({})))
               if hasattr(kernel.metadata, field.name) and
               field.name not in ('layout_execution_context', 'layout_workload_context', 'layout_storage_context')}
    arguments = dict(zip(source.fn.arg_names, args))
    for name, value in options.items():
        if name in arguments and arguments[name] != value:
            raise ValueError('source argument and compiler option disagree: ' + name)
        arguments[name] = value
    # warmup=True compiles or finds a specialization without launching it.
    # Reuse the actual proof policy from the stored context, even if the
    # caller now runs with a different experimental capture environment.
    proof_paths = frozenset(tuple(row['path']) for row in doc['arguments']
                            if 'reinterpret_storage' in (row.get('tensor') or {}))
    token = _REINTERPRET_REBIND_PATHS.set(proof_paths)
    try:
        rebound = source.fn.run(grid=actual_grid, warmup=True, **arguments)
    finally:
        _REINTERPRET_REBIND_PATHS.reset(token)
    if rebound is None:
        raise ValueError('model execution context recompilation returned no kernel')
    if getattr(rebound, '_layout_rebind_backend_hash', None) != kernel._layout_rebind_backend_hash:
        raise ValueError('model execution context JIT cache contains a different compile policy')
    validate_launch(getattr(rebound.metadata, OPTION, ''), args, actual_grid)
    return rebound


def guard_launcher(launcher, source, payload, storage=''):
    doc = parse_context(payload)
    if not hasattr(source, 'fn') or len(source.fn.arg_names) != doc['launch_arity']:
        raise ValueError('model execution context requires matching ASTSource binding')
    def checked(*args):
        if len(args) != 9 + doc['launch_arity']:
            raise ValueError('model execution context launcher ABI mismatch')
        _validate_launch_context(doc, args[9:], args[:3])
        if storage and bind_storage_views(doc, args[9:]) != storage:
            raise ValueError('model storage view mismatch')
        return launcher(*args)
    return checked

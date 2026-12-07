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

SCHEMA = 'hcu-layout-execution-context-v1'
OPTION = 'layout_execution_context'
MAX_EXACT = 2**53 - 1
BUFFER_DESCRIPTOR_BYTES = 2**31 - 2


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


def _tensor(value, *, include_allocation=True):
    try:
        shape = getattr(value, 'shape', None)
        stride = getattr(value, 'stride', None)
        element_size = getattr(value, 'element_size', None)
        if shape is None or not callable(stride) or not callable(element_size):
            return None
        shape = [int(x) for x in shape]
        strides = [int(x) for x in stride()]
        size = int(element_size())
    except (AttributeError, OverflowError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError('invalid tensor metadata in model execution context') from error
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


def _snapshot(template, values, *, include_allocation=True):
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
        row['tensor'] = _tensor(value, include_allocation=include_allocation)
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


def bind_context(bound_args, specialization, grid, *, check_storage=False):
    values = list(bound_args.values())
    arguments = []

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
        arguments.append(_snapshot(row, values))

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
                if type(t) is not dict or set(t) not in (keys, keys | {'base_allocation_bytes'}):
                    raise ValueError('invalid model context tensor')
                class Metadata:
                    shape = t['shape']
                    def stride(self): return t['strides']
                    def element_size(self): return t['element_bytes']
                if _tensor(Metadata()) != {k: t[k] for k in keys}:
                    raise ValueError('noncanonical model tensor metadata')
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
    return ([_snapshot(row, args, include_allocation='base_allocation_bytes' in (row.get('tensor') or {}))
             for row in rows] == rows and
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
    report = getattr(kernel.metadata, 'layout_analytic_search', None)
    if report and 'wave_generation' in report and 'initial_num_warps' in report:
        # Metadata num_warps describes the selected executable. Recompilation
        # must start from the original width to preserve its ordinary baseline.
        options['num_warps'] = report['initial_num_warps']
    arguments = dict(zip(source.fn.arg_names, args))
    for name, value in options.items():
        if name in arguments and arguments[name] != value:
            raise ValueError('source argument and compiler option disagree: ' + name)
        arguments[name] = value
    # warmup=True compiles or finds a specialization without launching it.
    rebound = source.fn.run(grid=actual_grid, warmup=True, **arguments)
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

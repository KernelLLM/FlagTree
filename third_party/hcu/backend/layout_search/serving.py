"""Opt-in offline layout preparation for ordinary single-launch JIT callers."""
from enum import Enum
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from triton import knobs
from triton._common_ir import ENABLED
from triton.runtime._layout_region import LayoutTuneError
from .contracts import identity
from .frontend import TensorRegistry, invocation_identity

_LOG = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _config():
    mode = os.getenv('TRITON_HCU_LAYOUT_MODE', 'replay')
    if mode not in ('capture', 'replay') or ENABLED:
        raise LayoutTuneError('Single launches require capture or replay mode and FLAGTREE_COMMON_IR=0')
    rules = json.loads(Path(knobs.layout_launches).read_text())
    if not isinstance(rules, dict):
        raise LayoutTuneError('Expected a mapping of JIT kernel names to filters')
    for filters in rules.values():
        if not isinstance(filters, dict) or not filters or not all(
                isinstance(values, list) and values for values in filters.values()):
            raise LayoutTuneError('Each launch filter needs a nonempty list of allowed values')
    return mode, rules, Path(knobs.cache.dir) / 'hcu-launches'


def _matches(values, filters):
    for selector, allowed in filters.items():
        name, shape, axis = selector.partition('.shape.')
        value = values.get(name)
        if shape:
            import torch
            if not isinstance(value, torch.Tensor) or not axis.isdecimal() or int(axis) >= value.ndim:
                return False
            value = value.shape[int(axis)]
        if type(value) not in (int, str, float, bool) or not any(
                type(value) is type(item) and value == item for item in allowed):
            return False
    return True


def single_launch(jit, grid, values, options):
    from triton.language import dtype
    constants = {k: v for k, v in values.items() if isinstance(v, (dtype, Enum))}

    def operation(arguments):
        jit[grid](**arguments, **constants, **options)

    return operation, {'arguments': {k: v for k, v in values.items() if k not in constants}}


def launch_key(jit, kernel, values, grid, options):
    from .prepared_cache import deployment_identity
    registry = TensorRegistry()
    inputs = registry.convert(values)
    signature = invocation_identity(jit, inputs, grid, options, jit_identity=kernel.hash)
    return identity((deployment_identity(), jit.module, jit.__name__, signature,
                     tuple(t.untyped_storage().nbytes() for t in registry.objects)))


def _capture(path, name, kernel, grid, values, options):
    """Detach parameters once, preserving views and storage alias relationships."""
    import torch
    from triton.language import dtype
    tensors, arguments, types, enums = {}, {}, {}, {}
    for key, value in values.items():
        if isinstance(value, torch.Tensor):
            if id(value) not in tensors:
                tensors[id(value)] = value.detach()
            arguments[key] = tensors[id(value)]
        elif isinstance(value, dtype):
            types[key] = value.name
        elif isinstance(value, Enum):
            enums[key] = (type(value).__module__, type(value).__qualname__, value.name)
        else:
            arguments[key] = value
    record = dict(name=name, compile_hash=kernel.hash, grid=grid, options=options,
                  values=arguments, types=types, enums=enums)
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as stream:
        torch.save(record, stream)
        stream.flush()
        try:
            os.link(stream.name, path)
        except FileExistsError:
            return
    _LOG.info('Captured %s %s', name, path.stem)


def captured_arguments(jit, sample):
    from triton.language import dtype
    values = dict(sample['values'])
    for key, name in sample['types'].items():
        if key in values:
            raise ValueError('Conflicting constexpr field')
        values[key] = dtype(name)
    if sample.get('enums'):
        classes = {(cls.__module__, cls.__qualname__): cls for cls in jit.fn.__globals__.values()
                   if isinstance(cls, type) and issubclass(cls, Enum)}
        for key, (module, name, member) in sample['enums'].items():
            enum = classes.get((module, name))
            if (key in values or jit.arg_names.index(key) not in jit.constexprs
                    or enum is None or member not in enum.__members__):
                raise ValueError(f'Unknown enum constexpr {key}')
            values[key] = enum[member]
    if set(values) != set(jit.arg_names):
        raise ValueError('Capture ABI changed')
    return {key: values[key] for key in jit.arg_names}


def _load(path, jit, grid, values, options):
    from .automatic_fixture import AutomaticFixture
    from .prepared_cache import load_prepared_operator_isolated
    from .outcome import dispatch_mode

    manifest = path / 'prepared.json'
    if not manifest.is_file() or json.loads(manifest.read_text())['deployment'] == 'original_host':
        return None
    operation, inputs = single_launch(jit, grid, values, options)
    prepared = load_prepared_operator_isolated(operation, inputs, path, fixture=AutomaticFixture(inputs))
    if dispatch_mode(prepared.bundle.choice) != 'bound_calls':
        return None
    site, = prepared.extraction.graph.calls
    kernels, _ = prepared._load()
    selected = kernels[site.id]
    binder = prepared._argument_binders[site.id]
    if selected is None or binder.structured_names:
        return None
    # Keep the verified launcher, never any of the tensors used to load it.
    return selected[site.grid], binder, selected.hash


def _signature(values, device, grid):
    """Cheap process-local key scoped to one compiled JIT specialization."""
    import torch
    from triton.language import dtype
    objects, storages = {}, {}
    parts = [device, grid]
    for value in values.values():
        if isinstance(value, torch.Tensor):
            if (value.device.type != 'cuda' or value.device.index != device
                    or value.layout != torch.strided or value.is_conj() or value.is_neg()):
                return None
            storage = value.untyped_storage()
            parts.append((objects.setdefault(id(value), len(objects)),
                          storages.setdefault(storage._cdata, len(storages)), storage.nbytes(),
                          value.dtype, value.shape, value.stride(), value.storage_offset(), value.data_ptr() % 16))
        elif isinstance(value, (dtype, Enum)) and value.name is not None:
            parts.append((type(value), value.name))
        elif type(value) in (int, bool, str, type(None)):
            parts.append((type(value), value))
        elif type(value) is float:
            from struct import pack
            parts.append((float, pack('!d', value)))
        else:
            return None
    return tuple(parts)


def dispatch(jit, kernel, grid, values, kwargs, stream):
    mode, rules, root = _config()
    name = f'{jit.module}.{jit.__name__}'
    if name not in rules or not hasattr(kernel, 'options') or not _matches(values, rules[name]):
        return False
    import torch
    from triton.runtime.driver import driver
    device = driver.active.get_current_device()
    if ((mode == 'capture' and device != 0) or kernel.metadata.num_ctas != 1
            or jit.launch_metadata or stream != torch.cuda.current_stream(device).cuda_stream):
        return False
    grid = tuple(grid)
    key = _signature(values, device, grid)
    if key is None:
        return False
    cache = kernel.__dict__.setdefault('_hcu_launch_cache', {})
    if key not in cache:
        if len(cache) >= 32 or torch.cuda.is_current_stream_capturing():
            return False
        if any(isinstance(values[k], Enum) and i not in jit.constexprs for i, k in enumerate(jit.arg_names)):
            return False
        options = {k: v for k, v in kwargs.items() if k not in values}
        implementation = None
        try:
            digest = launch_key(jit, kernel, values, grid, options)
            if mode == 'capture':
                path = root / 'samples' / (digest + '.pt')
                if not path.exists():
                    _capture(path, name, kernel, grid, values, options)
            else:
                implementation = _load(root / 'prepared' / digest, jit, grid, values, options)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as error:
            _LOG.warning('HCU launch preparation failed for %s: %s', name, error)
        cache[key] = implementation
    if cache[key] is None:
        return False
    launch, binder, variant = cache[key]
    # Keep execution outside recovery. A failed launch may have written outputs.
    launch(*binder.bind(values), stream=stream)
    reported = kernel.__dict__.setdefault('_hcu_reported_variants', set())
    if variant not in reported:
        reported.add(variant)
        _LOG.info('HCU layout launched %s %s on device %s', name, variant, device)
    return True

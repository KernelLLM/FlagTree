"""Opt-in offline layout preparation for ordinary single-launch JIT callers."""
from collections import OrderedDict
from enum import Enum
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from triton import knobs
from triton._common_ir import ENABLED
from triton.runtime import _layout_region as region
from .contracts import identity
from .frontend import TensorRegistry, invocation_identity

_LOG = logging.getLogger(__name__)
_CACHE_LIMIT = 256


@lru_cache(maxsize=1)
def _config():
    mode = os.getenv('TRITON_HCU_LAYOUT_MODE', 'replay')
    if mode not in ('capture', 'replay') or ENABLED or not region.launches:
        raise region.LayoutTuneError('Single launches require capture or replay mode and FLAGTREE_COMMON_IR=0')
    index = region.replay_index if mode == 'replay' else None
    return mode, region.launch_filters(), Path(knobs.cache.dir) / 'hcu-launches', index


def single_launch(jit, grid, values, options):
    from triton.language import dtype
    constants = {k: v for k, v in values.items() if isinstance(v, (dtype, Enum))}

    def operation(arguments):
        jit[grid](**arguments, **constants, **options)

    return operation, {'arguments': {k: v for k, v in values.items() if k not in constants}}


def launch_key(jit, kernel, values, grid, options):
    registry = TensorRegistry()
    inputs = registry.convert(values)
    sizes = tuple(t.untyped_storage().nbytes() for t in registry.objects)
    return _launch_key(jit, kernel.hash, inputs, sizes, grid, options)


def _launch_key(jit, compiled, inputs, sizes, grid, options):
    from .prepared_cache import deployment_identity
    signature = invocation_identity(jit, inputs, grid, options, jit_identity=compiled)
    return identity((deployment_identity(), jit.module, jit.__name__, signature, sizes))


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


def _matcher(jit, kernel):
    if not hasattr(kernel, '_hcu_matcher'):
        from .replay import bind
        bind(jit, kernel)
    return getattr(kernel, '_hcu_matcher', None)


def direct_runner(kernel, grid, ordinary):
    """A framework can retain the compiled kernel and bypass JITFunction.run."""
    from triton.runtime.driver import driver
    jit = kernel.src.fn
    if not hasattr(jit, 'arg_names'):
        return ordinary
    _, _, _, index = _config()
    options = getattr(kernel, '_hcu_launch_options', None)
    if not index and options is None:
        return ordinary

    def run(*args, stream=None):
        if (not region.internal_launch.get() and region.active_layout_region.get() is None
                and region.prepared_launch.get() is None and not jit.pre_run_hooks
                and not jit.launch_metadata and len(args) == len(jit.arg_names)):
            if stream is None:
                stream = driver.active.get_current_stream(driver.active.get_current_device())
            if index:
                match = _matcher(jit, kernel)
                if match is not None and match(grid, args, stream, None):
                    return
            elif dispatch(jit, kernel, grid, dict(zip(jit.arg_names, args)), options, stream):
                return
        return ordinary(*args, stream=stream)

    return run


def _remember(cache, key, implementation):
    # Bound both hits and misses. Keep a local reference across the launch
    # so another thread evicting a key cannot retire an in-flight module.
    cache[key] = implementation
    if len(cache) > _CACHE_LIMIT:
        cache.popitem(last=False)


def dispatch(jit, kernel, grid, values, kwargs, stream):
    mode, rules, root, index = _config()
    name = f'{jit.module}.{jit.__name__}'
    if name not in rules or jit.launch_metadata or kernel.metadata.num_ctas != 1:
        return False
    if index:
        match = _matcher(jit, kernel)
        return match is not None and match(grid, tuple(values.values()), stream, kwargs)
    if not hasattr(kernel, '_hcu_launch_options'):
        kernel._hcu_launch_options = {k: v for k, v in kwargs.items() if k not in values}
    if not region._matches(values, rules[name]):
        return False
    import torch
    from triton.runtime.driver import driver
    device = driver.active.get_current_device()
    if (mode == 'capture' and device != 0) or stream != torch.cuda.current_stream(device).cuda_stream:
        return False
    grid = tuple(grid)
    key = _signature(values, device, grid)
    if key is None:
        return False
    cache = getattr(kernel, '_hcu_launch_cache', None)
    if cache is None:
        cache = kernel.__dict__.setdefault('_hcu_launch_cache', OrderedDict())
    try:
        implementation = cache[key]
    except KeyError:
        if torch.cuda.is_current_stream_capturing():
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
        _remember(cache, key, implementation)
    if implementation is None:
        return False
    launch, binder, variant = implementation
    # Keep execution outside recovery. A failed launch may have written outputs.
    launch(*binder.bind(values), stream=stream)
    reported = kernel.__dict__.setdefault('_hcu_reported_variants', set())
    if variant not in reported:
        reported.add(variant)
        _LOG.info('HCU layout launched %s %s on device %s', name, variant, device)
    return True

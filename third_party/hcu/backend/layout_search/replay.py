"""Verified single-launch replay. Only the matcher and stream guard run on a hot call."""
from collections import defaultdict
from dataclasses import asdict
from enum import Enum
import fcntl
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import struct
import subprocess
import sysconfig
import tempfile
import threading

from triton import knobs
from triton.runtime.driver import driver
from triton.runtime._layout_region import _matches
from . import serving
from .contracts import ContractError, TensorSpec, identity
from .frontend import TensorRegistry, invocation_identity, official_specialization
from .prepared_cache import _inside, deployment_identity, read_prepared_bundle

_SCHEMA = 'hcu-single-launch.v1'
_SOURCE = Path(__file__).with_suffix('.cpp')
_LOG = logging.getLogger(__name__)
_LOCK = threading.Lock()
_TABLES = {}
_PREPARATION_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, ImportError,
                       RuntimeError, OverflowError, struct.error, subprocess.CalledProcessError)


@lru_cache(maxsize=1)
def native():
    """Build only for indexed deployments, against the worker's installed torch."""
    import torch
    from triton.runtime.build import _build, _load_module_from_path, platform_key
    from triton.runtime.cache import get_cache_manager

    root = Path(torch.__file__).resolve().parent
    abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
    name = '_hcu_replay'
    filename = name + sysconfig.get_config_var('EXT_SUFFIX')
    key = identity((_SOURCE.read_text(), filename, platform_key(), str(root), str(torch.__version__),
                    torch.version.git_version, torch.version.hip, abi))
    cache = get_cache_manager(key)
    locks = Path(knobs.cache.dir) / 'hcu-launches'
    locks.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (locks / (key + '.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = cache.get_file(filename)
        if not path:
            with tempfile.TemporaryDirectory() as tmp:
                built = _build(name, str(_SOURCE), tmp, [str(root / 'lib')],
                               [str(root / 'include'), str(root / 'include/torch/csrc/api/include')],
                               ['torch_python', 'torch_cpu', 'c10', 'stdc++'],
                               ['-std=c++17', '-fvisibility=hidden', f'-D_GLIBCXX_USE_CXX11_ABI={abi}'])
                path = cache.put(Path(built).read_bytes(), filename, binary=True)
    return _load_module_from_path(name, path)


def _describe(values):
    """Persist metadata only, including the distinct object and storage partitions."""
    import torch
    from triton.language import dtype
    registry = TensorRegistry()
    arguments = {}
    for name, value in values.items():
        if isinstance(value, torch.Tensor):
            desc = asdict(registry.convert(value))
            desc.update(shape=list(desc['shape']), strides=list(desc['strides']))
            arg = dict(tensor=desc, bytes=value.untyped_storage().nbytes(), residue=value.data_ptr() % 16,
                       dtype=str(value.dtype).removeprefix('torch.'))
        elif isinstance(value, dtype):
            arg = dict(constexpr=value.name)
        elif isinstance(value, Enum):
            arg = dict(enum=[type(value).__module__, type(value).__qualname__, value.name])
        elif type(value) is float:
            arg = dict(bits=struct.pack('!d', value).hex())
        elif type(value) in (bool, int, str, type(None)):
            arg = value
        else:
            raise ContractError('Unsupported positional argument')
        arguments[name] = arg
    return arguments


def export_entry(root, jit, kernel, grid, values, options):
    """Require the original private-input reload before permitting offline export."""
    from .compiler import file_sha256
    grid = tuple(grid)
    if (list(values) != list(jit.arg_names) or serving._signature(values, driver.active.get_current_device(), grid) is None
            or any(isinstance(v, Enum) and i not in jit.constexprs for i, v in enumerate(values.values()))
            or any(type(v) not in (int, bool, str, float, type(None)) for v in options.values())):
        raise ContractError('Unsupported indexed launch')
    digest = serving.launch_key(jit, kernel, values, grid, options)
    directory = Path(root) / digest
    manifest = file_sha256(directory / 'prepared.json')
    selected = serving._load(directory, jit, grid, values, options)
    if selected is None:
        raise ContractError('No verified flat replacement to export')
    _, binder, variant = selected
    return dict(digest=digest, manifest=manifest, variant=variant, name=f'{jit.module}.{jit.__name__}',
                compiled=kernel.hash, grid=list(grid), options=options, names=list(jit.arg_names),
                order=list(binder.positions(jit.arg_names)), arguments=_describe(values))


def write_index(destination, entries):
    path = Path(destination)
    index = dict(schema=_SCHEMA, deployment=deployment_identity(), adapter=identity(_SOURCE.read_text()),
                 entries=entries)
    index['identity'] = identity(index)
    output = tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False)
    try:
        with output:
            json.dump(index, output, allow_nan=False)
        os.replace(output.name, path)
    finally:
        Path(output.name).unlink(missing_ok=True)


def _plan(root, row):
    """Build all native launch checks from the verified variant, never from index hints."""
    from .compiler import file_sha256
    from .launch_facts import check_launch_facts
    from .runtime import ArgumentBinder, exported_variant_abi, load_selected_variant

    directory = _inside(root, row['digest'])
    if file_sha256(directory / 'prepared.json') != row['manifest']:
        raise ContractError('Replay manifest changed')
    record, graph, bundle = read_prepared_bundle(directory)
    site, = graph.calls
    variant = bundle.artifacts[site.id]
    frontend_path = f'frontend/{site.id}/frontend.json'
    grid = tuple(row['grid'])
    if (record['deployment'] != 'bound_calls' or frontend_path not in record['files']
            or record['artifacts'][site.id] == f'frontend/{site.id}/official' or variant.id != row['variant']
            or not 1 <= len(grid) <= 3 or grid + (1,) * (3 - len(grid)) != site.grid):
        raise ContractError('Replay entry does not cover the selected launch')
    frontend = json.loads(_inside(directory, frontend_path).read_text())
    if frontend['jit_identity']['compile_hash'] != row['compiled']:
        raise ContractError('Replay specialization changed')
    check_launch_facts(variant, site, {c.name: c for c in graph.controls})
    order = ArgumentBinder(exported_variant_abi(variant.directory), row['names']).positions(row['names'])
    if list(order) != row['order']:
        raise ContractError('Replay ABI changed')
    selected = load_selected_variant(variant.directory)
    physical, integers, checks, spans = selected.launch_plan(site.grid)
    for index, expected in integers:
        actual = row['arguments'][row['names'][order[index]]]
        if type(actual) is not int or actual != expected:
            raise ContractError('Replay scalar violates the launch certificate')
    nonempty, disjoint = set(), []
    for proof in checks:
        accessed = [order[i] for i in proof['read_arguments']]
        for index in proof['write_arguments']:
            dst = order[index]
            disjoint.extend((dst, src) for src in accessed)
            accessed.append(dst)
        nonempty.update(accessed)
    plan = dict(grid=site.grid, order=order, options=row['options'], launch=selected.bind_checked_launch(physical),
                nonempty=sorted(nonempty), disjoint=disjoint, spans=[(order[i], n) for i, n in spans])
    return frontend['jit_identity'], frontend['invocation_identity'], plan


def _load_table(index, rules, root):
    target = driver.active.get_current_target()
    if (target.backend, target.arch, target.warp_size) != ('hip', 'gfx936', 64):
        raise ContractError('Indexed HCU launches require gfx936 and Wave64')
    data = json.loads(Path(index).read_text())
    if (data.pop('identity') != identity(data) or data['schema'] != _SCHEMA
            or data['deployment'] != deployment_identity() or data['adapter'] != identity(_SOURCE.read_text())):
        raise ContractError('Stale or corrupt HCU replay index')
    table = defaultdict(list)
    for row in data['entries']:
        if row['name'] not in rules:
            continue
        try:
            specialization, invocation, plan = _plan(root, row)
        except _PREPARATION_ERRORS as error:
            _LOG.warning('Skipping HCU replay entry %s: %s', row.get('digest'), error)
            continue
        table[row['compiled']].append((row, specialization, invocation, plan))
    if table:
        native()
    return dict(table)


def preload():
    """Publish once per worker/device. A failed index stays disabled until restart."""
    import torch
    mode, rules, root, index = serving._config()
    if mode != 'replay' or not index:
        raise ContractError('No HCU replay index configured')
    key = os.getpid(), driver.active.get_current_device(), index
    if key in _TABLES:
        return _TABLES[key]
    if torch.cuda.is_current_stream_capturing():
        return None
    with _LOCK:
        if key not in _TABLES:
            try:
                _TABLES[key] = _load_table(index, rules, (root / 'prepared').resolve())
            except _PREPARATION_ERRORS:
                _TABLES[key] = {}
                raise
        return _TABLES[key]


def _restore(jit, row):
    import torch
    from .host import dtype_name
    values, types, enums, sizes, guards = {}, {}, {}, {}, {}
    if set(row['arguments']) != set(jit.arg_names):
        raise ContractError('Replay signature changed')
    for name in jit.arg_names:
        arg = row['arguments'][name]
        if not isinstance(arg, dict):
            values[name] = arg
        elif 'tensor' in arg:
            data = arg['tensor']
            spec = TensorSpec(**dict(data, shape=tuple(data['shape']), strides=tuple(data['strides'])))
            dtype = getattr(torch, arg['dtype'])
            if not isinstance(dtype, torch.dtype) or dtype_name(dtype) != spec.dtype:
                raise ContractError('Inconsistent tensor dtype')
            values[name] = spec
            if sizes.setdefault(spec.name, arg['bytes']) != arg['bytes']:
                raise ContractError('Inconsistent storage capacity')
            guards[name] = dict(data, dtype=dtype, bytes=arg['bytes'], residue=arg['residue'])
        elif 'bits' in arg:
            values[name], = struct.unpack('!d', bytes.fromhex(arg['bits']))
        elif 'enum' in arg:
            enums[name] = arg['enum']
        else:
            types[name] = arg['constexpr']
    inputs = serving.captured_arguments(jit, dict(values=values, types=types, enums=enums))
    return inputs, tuple(sizes.values()), [guards.get(name, value) for name, value in inputs.items()]


def _make_matcher(jit, kernel, device):
    table = preload()
    rows = table.get(kernel.hash, ()) if table is not None else ()
    if not rows or kernel.metadata.num_ctas != 1 or jit.launch_metadata or jit.pre_run_hooks:
        return None
    specialization, _ = official_specialization(kernel)
    name = f'{jit.module}.{jit.__name__}'
    filters = serving._config()[1][name]
    plans = []
    for row, saved, invocation, plan in rows:
        if row['name'] != name or saved != specialization or row['names'] != list(jit.arg_names):
            continue
        inputs, capacities, arguments = _restore(jit, row)
        grid, options = row['grid'], row['options']
        if (invocation_identity(jit, inputs, grid, options, jit_identity=specialization) != invocation
                or serving._launch_key(jit, kernel.hash, inputs, capacities, grid, options) != row['digest']):
            raise ContractError('Replay input contract or dependencies changed')
        if _matches(inputs, filters, tensor_type=TensorSpec):
            plans.append(dict(plan, arguments=arguments))
    if not plans:
        return None
    matcher = native().Matcher(device, set(jit.arg_names), plans)
    process = os.getpid()

    def match(grid, args, stream, kwargs):
        # The caller may change streams while evaluating a callable grid.
        if (os.getpid() != process or device != driver.active.get_current_device()
                or stream != driver.active.get_current_stream(device)):
            return False
        return matcher(tuple(grid), args, stream, kwargs)

    return match


def bind(jit, kernel):
    """Only preparation can fall back on exceptions. Never retry a launch."""
    try:
        import torch
        if torch.cuda.is_current_stream_capturing():
            return
        kernel._hcu_matcher = _make_matcher(jit, kernel, driver.active.get_current_device())
    except _PREPARATION_ERRORS as error:
        _LOG.warning('HCU replay unavailable for %s: %s', kernel.name, error)
        kernel._hcu_matcher = None

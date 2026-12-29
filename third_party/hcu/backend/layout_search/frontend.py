"""Export the TTIR produced by ordinary JIT on real inputs.

TensorSpec describes graph bindings only; it never supplies JIT specialization.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
import json
from .contracts import (ArgumentBinding, ContractError, ControlBinding, ControlOrigin,
                        KernelCall, TensorSpec, UnsupportedScope, identity)
from .sources import KernelSource
from .candidates import write_record as _write_json
from .compiler import file_sha256


@dataclass(frozen=True)
class DescriptorSpec:
    base: TensorSpec
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    block_shape: tuple[int, ...]
    padding: str = 'zero'

    def __post_init__(self):
        if self.padding not in ('zero', 'nan'):
            raise ContractError('Unknown descriptor padding')
        if not all(isinstance(x, tuple) for x in (self.shape, self.strides, self.block_shape)):
            raise ContractError('Descriptor metadata must be immutable')
        if not (len(self.shape) == len(self.strides) == len(self.block_shape)):
            raise ContractError('Descriptor metadata ranks differ')
        if self.base.alignment < 16:
            raise ContractError('Descriptor source needs a proven 16-byte alignment')


@dataclass(frozen=True)
class FrontendExport:
    call: KernelCall
    source: KernelSource
    controls: tuple[ControlBinding, ...]
    tensors: tuple[TensorSpec, ...]
    public_abi: tuple[dict, ...]
    frontend_identity: str
    jit_identity: dict | None = None
    occurrence_record: Path | None = None
    written_arguments: tuple[int, ...] = ()


def bind_frontend_abi(abi, values, *, callsite, descriptor_expansions=None):
    """Pure binding of actual exported source names to metadata origins."""
    expansions = descriptor_expansions or {}
    groups = {}
    for argument in abi:
        matches = [name for name in dict.fromkeys(argument['source_names']) if name in values]
        if len(matches) != 1:
            raise UnsupportedScope('Actual frontend ABI has a missing/ambiguous source name')
        groups.setdefault(matches[0], []).append(argument)
    bindings = []; controls = {}; tensors = {}
    for name, ports in groups.items():
        value = values[name]
        if isinstance(value, DescriptorSpec):
            if name not in expansions:
                raise UnsupportedScope('Structured argument needs the actual frontend codec')
            fields = tuple(expansions[name])
        elif isinstance(value, (tuple, list)):
            raise UnsupportedScope('Nested tuple ABI requires a frontend type codec')
        else:
            fields = (value,)
        if len(fields) != len(ports):
            raise ContractError('Frontend codec and actual public ABI have different field counts')
        for ordinal, (formal, field) in enumerate(zip(ports, fields)):
            if isinstance(field, TensorSpec):
                if not formal['type'].startswith('!tt.ptr<'):
                    raise ContractError('Frontend tensor binding does not target a public pointer')
                old = tensors.setdefault(field.name, field)
                if old != field: raise ContractError('Conflicting tensor metadata identity')
                bindings.append(ArgumentBinding(formal['index'], tensor=field.name))
            elif field is None:
                if not formal['type'].startswith('!tt.ptr<'):
                    raise ContractError('Null argument does not target a pointer')
                bindings.append(ArgumentBinding(formal['index'], null_pointer=True))
            else:
                if isinstance(field, ControlBinding):
                    control = field
                elif type(field) in (int, float, bool):
                    descriptor = isinstance(value, DescriptorSpec)
                    control = ControlBinding('%s:%s:field%d' % (callsite, name, ordinal), field,
                        ControlOrigin.DERIVED_METADATA if descriptor else ControlOrigin.COMPILE_CONSTANT,
                        ('frontend_descriptor_codec:' if descriptor else 'frozen_launch_argument:') + name)
                else:
                    raise UnsupportedScope('Unsupported public frontend field: ' + type(field).__name__)
                old = controls.setdefault(control.name, control)
                if old != control: raise ContractError('Conflicting scalar control identity')
                if formal['type'].startswith('!tt.ptr<'):
                    raise ContractError('A scalar origin cannot provide a public pointer')
                bindings.append(ArgumentBinding(formal['index'], scalar=control.name))
    ordered = tuple(sorted(bindings, key=lambda binding: binding.index))
    if [binding.index for binding in ordered] != list(range(len(abi))):
        raise ContractError('Frontend binding must cover every public ABI field exactly once')
    return ordered, tuple(controls.values()), tuple(tensors.values())



def invocation_identity(jit_function, values, grid, options, *, jit_identity=None):
    """Fingerprint a frozen frontend invocation without compiling or a driver.

    The normal JIT dependency key includes called device functions and their
    captured constants; hashing only the entry function's source is insufficient.
    Object addresses, tensor payloads and saved operator timing are not inputs.
    """
    def normalize(value):
        if type(value) is float:
            import math
            import struct
            if not math.isfinite(value):
                # Kernel constexpr values may legitimately be +/-inf or NaN.
                # Preserve their exact bits in this frontend dependency key;
                # public scalar ControlBinding validation remains unchanged.
                return ('kernel-constexpr-ieee754-f64', struct.pack('!d', value).hex())
        if type(value) in (tuple, list):
            items = [normalize(item) for item in value]
            return tuple(items) if type(value) is tuple else items
        if type(value) is dict:
            return {key: normalize(item) for key, item in value.items()}
        if type(value).__module__ == 'triton.language.core' and type(value).__name__ == 'dtype':
            return ('triton.dtype', value.name)
        return value
    bound = jit_function.signature.bind(**values); bound.apply_defaults()
    key = jit_function.cache_key
    if not isinstance(key, str) or not key:
        raise ContractError('Frozen frontend needs the real JIT dependency key')
    return identity((key, normalize(dict(bound.arguments)), tuple(grid), normalize(dict(options or {})),
                     jit_identity))


class TensorRegistry:
    """Describe actual views/aliases for graph binding, without specializing them."""
    def __init__(self):
        self.tensors = {}
        self.storages = {}
        self.objects = []  # Keep captured allocations alive; Python/storage IDs cannot be reused.

    def convert(self, value):
        from triton.tools.tensor_descriptor import TensorDescriptor
        if isinstance(value, (TensorSpec, DescriptorSpec, ControlBinding)):
            raise UnsupportedScope('JIT layout export requires real inputs, not metadata specifications')
        if isinstance(value, TensorDescriptor):
            return DescriptorSpec(self.convert(value.base), tuple(value.shape), tuple(value.strides),
                                  tuple(value.block_shape), value.padding)
        if hasattr(value, 'untyped_storage'):
            from .host import dtype_name
            if getattr(value.device, 'type', None) != 'cuda':
                raise UnsupportedScope('JIT layout search requires real HCU device tensors')
            key = id(value)
            if key in self.tensors:
                from .operator import StorageBindings, validate_metadata
                validate_metadata(self.tensors[key], value, StorageBindings())
                actual_storage = self.storages.get(value.untyped_storage()._cdata)
                if actual_storage != self.tensors[key].storage:
                    raise UnsupportedScope('A captured tensor changed its underlying storage')
            if key not in self.tensors:
                storage = value.untyped_storage()
                storage_key = storage._cdata
                storage_name = self.storages.setdefault(storage_key, 'storage%d' % len(self.storages))
                pointer = value.data_ptr()
                alignment = min(pointer & -pointer, 16) if pointer else 16
                self.tensors[key] = TensorSpec('tensor%d' % len(self.tensors), tuple(value.shape),
                    dtype_name(value.dtype), tuple(value.stride()), storage_name, value.storage_offset(),
                    alignment=alignment)
                self.objects.append(value)
            return self.tensors[key]
        if isinstance(value, tuple): return tuple(self.convert(item) for item in value)
        if isinstance(value, list): return [self.convert(item) for item in value]
        if isinstance(value, dict): return {name: self.convert(item) for name, item in value.items()}
        return value


def run_official_jit(jit_function, args, grid, kwargs, *, warmup=False):
    """Enter the unmodified normal JIT path with the caller's actual arguments."""
    from triton.runtime._layout_region import outside_layout_region
    with outside_layout_region():
        return resolve_official_kernel(jit_function.run(*args, grid=grid, warmup=warmup, **kwargs))


def resolve_official_kernel(kernel):
    if hasattr(kernel, 'result'):
        kernel = kernel.result()
    if kernel is None:
        raise ContractError('Official JIT did not produce a compiled kernel')
    return kernel


@lru_cache(maxsize=8)
def _specialization_backend(target):
    from triton.compiler.compiler import make_backend
    return make_backend(target)


def official_specialization(kernel, launch_options=None):
    """Use Triton's source and compile cache key, including its environment."""
    import hashlib
    from triton.compiler.compiler import ASTSource
    from triton.runtime.cache import get_cache_key
    from triton._C.libtriton import get_cache_invalidating_env_vars
    if not isinstance(kernel.src, ASTSource):
        raise UnsupportedScope('Layout search requires an ordinary Triton JIT specialization')
    target = kernel.metadata.target
    if (target.backend, target.arch, target.warp_size) != ('hip', 'gfx936', 64):
        raise UnsupportedScope('JIT layout search supports gfx936/Wave64 only')
    # A warmed-up JIT entry may predate capture. Rebuild typed HIP options
    # from its metadata and verify the full key before accepting the export.
    from triton.backends.hcu.compiler_hcu import HIPOptions
    backend = _specialization_backend(target)
    values = kernel.metadata._asdict()
    for name, field in HIPOptions.__dataclass_fields__.items():
        if isinstance(field.default, tuple) and isinstance(values.get(name), list):
            values[name] = tuple(values[name])
    # JSON erases the distinction between an explicit list and a tuple.
    # Preserve the actual argument when supplied, including on JIT cache hits.
    for name, value in (launch_options or {}).items():
        if name in HIPOptions.__dataclass_fields__ and isinstance(value, (list, tuple)):
            values[name] = value
    options = backend.parse_options(values)
    from triton.runtime._distributed import DistributedRtContext
    if (DistributedRtContext().is_lite_mode or getattr(kernel.src.fn, 'pre_run_hooks', ())
            or any(getattr(kernel.metadata, key, None) for key in
                   ('kernel_init_hooks', 'tle_node_buffer_bindings', 'hcu_tle_raw', 'use_nvshmem', 'use_dushmem'))):
        raise UnsupportedScope('Host hooks or distributed ABI require ordinary JIT')
    if not all(stage in kernel.asm for stage in ('ttir', 'ttgir', 'hsaco')):
        raise UnsupportedScope('Layout search needs the complete ordinary JIT product')
    environment = dict(get_cache_invalidating_env_vars())
    compile_key = get_cache_key(kernel.src, backend, options, environment)
    expected_hash = hashlib.sha256(compile_key.encode('utf-8')).hexdigest()
    if expected_hash != kernel.hash:
        raise ContractError('Official JIT cache predates the compilation environment; use a fresh process')
    from .compiler import toolchain_identity
    toolchain = toolchain_identity(backend, options)
    return {'source_hash': kernel.src.hash(), 'compile_hash': kernel.hash,
            'target': asdict(target), 'environment': environment,
            'toolchain': toolchain}, dict(options.__dict__)


@dataclass(frozen=True)
class _SpecializationExport:
    source: KernelSource
    ttir_sha256: str
    public_abi: tuple[dict, ...]
    frontend_identity: str
    written_arguments: tuple[int, ...]


def _export_specialization(kernel, packed_options, directory, *, reference=None):
    from triton._C.libtriton import ir, hcu
    from triton.compiler.compiler import make_backend
    backend = make_backend(kernel.metadata.target)
    context = ir.context(); ir.load_dialects(context); backend.load_dialects(context)
    path = directory / 'kernel.ttir'
    from .compiler import check_search_scope
    check_search_scope(kernel.asm['ttir'])
    check_search_scope(kernel.asm['ttgir'])
    path.write_text(kernel.asm['ttir'])
    module = ir.parse_mlir_module(str(path), context); module.context = context
    if not module.verify(): raise ContractError('Official JIT TTIR failed verification')
    abi = tuple(json.loads(hcu.layout.arguments(module)))
    digest = file_sha256(path)
    binding = digest
    evidence = None
    if reference is not None:
        if kernel.src.hash() != reference.frontend_identity or abi != reference.public_abi:
            raise UnsupportedScope('Warp specialization changes the captured AST source or public ABI')
        original = ir.parse_mlir_module(str(reference.source.ttir), context)
        original.context = context
        operations = set()
        original.walk(lambda op: operations.add(op.get_name()))
        if (operations.intersection(('tt.elementwise_inline_asm', 'gpu.thread_id', 'gpu.lane_id', 'gpu.subgroup_id'))
                or any('warp_specialize' in op for op in operations)):
            raise UnsupportedScope('Source observes the physical thread topology')
        binding = reference.call.specialization
        if file_sha256(reference.source.ttir) != binding:
            raise ContractError('Captured TTIR changed before warp specialization')
        if digest != binding:
            # Source locations can differ on a valid ordinary-cache hit.
            # Assertion diagnostics make their locations observable.
            if operations.intersection(('tt.assert', 'cf.assert')) or original.str_nodebug() != module.str_nodebug():
                raise UnsupportedScope('Warp specialization changes the captured TTIR')
        evidence = {'compiled_ttir_sha256': digest, 'ast_source_hash': kernel.src.hash(),
                    'same_public_abi': True, 'same_ttir': 'bytes' if binding == digest else 'native-nondebug-ir'}
    export_official_variant(kernel, directory / 'official', binding, abi, **(
        {'warp_binding': evidence} if evidence is not None else {}))
    writes = tuple(hcu.layout.written_arguments(module))
    return _SpecializationExport(KernelSource(path, packed_options), digest, abi, kernel.src.hash(), writes)


def export_jit_specialization(jit_function, values, grid, directory, *, callsite, options=None,
                              grid_provenance='official_jit:actual_launch',
                              compiled_kernel=None, tensor_registry=None, _specializations=None):
    """Run official JIT on real inputs, then export its exact compiled TTIR.

    The internal capture path supplies the kernel it has just executed. Direct
    callers execute one ordinary launch here. Errors propagate before search.
    Preparation can modify inputs exactly as the original operator does.
    """
    from triton.runtime.jit import JITFunction
    from triton.tools.tensor_descriptor import TensorDescriptor
    if not isinstance(jit_function, JITFunction):
        raise UnsupportedScope('An ordinary JITFunction with real inputs is required')
    registry = tensor_registry or TensorRegistry()
    binding = jit_function.signature.bind(**values); binding.apply_defaults()
    values = dict(binding.arguments)
    descriptions = {name: registry.convert(value) for name, value in values.items()}
    directory = Path(directory).resolve()
    if directory.exists() and any(directory.iterdir()):
        raise ContractError('Frontend exports must use a fresh immutable directory')
    if compiled_kernel is None:
        compiled_kernel = run_official_jit(jit_function, (), grid, dict(values, **dict(options or {})))
    if _specializations is None:
        import torch
        torch.cuda.synchronize()  # Standalone export still observes device errors before returning.
    # Captured exports only inspect metadata and compiler artifacts. The host
    # extractor waits for its launches once, before the fixture can be restored.
    jit_identity, packed_options = official_specialization(compiled_kernel, options)
    if compiled_kernel.src.fn is not jit_function:
        raise ContractError('Official specialization belongs to a different JIT function')
    key = identity(jit_identity)
    spec = _specializations.get(key) if _specializations is not None else None
    directory.mkdir(parents=True, exist_ok=True)
    if spec is None:
        spec = _export_specialization(compiled_kernel, packed_options, directory)
    abi = spec.public_abi
    descriptor_expansions = {}
    metadata = getattr(compiled_kernel.metadata, 'tensordesc_meta', None) or []
    descriptor_index = 0
    for name, value in values.items():
        if isinstance(value, TensorDescriptor):
            from triton.backends.hcu.driver import make_tensordesc_arg
            meta = metadata[descriptor_index] if metadata else None
            descriptor_index += 1
            fields = make_tensordesc_arg(value, (packed_options['num_warps'],), meta)
            descriptor_expansions[name] = [registry.convert(field) for field in fields]
    bindings, controls, tensors = bind_frontend_abi(abi, descriptions, callsite=callsite,
                                                   descriptor_expansions=descriptor_expansions)
    buffers = tuple(dict.fromkeys(binding.tensor for binding in bindings if binding.tensor is not None))
    actual_grid = tuple(grid) + (1,) * (3 - len(grid))
    call = KernelCall(callsite, spec.ttir_sha256, buffers, actual_grid, grid_provenance, arguments=bindings)
    occurrence_record = directory / 'frontend.json'
    record = {'schema': 'hcu-frontend-export.v2', 'call': asdict(call),
        'options': spec.source.options, 'controls': [asdict(control) for control in controls],
        'tensors': [asdict(tensor) for tensor in tensors], 'arguments': abi,
        'frontend_identity': spec.frontend_identity, 'jit_identity': jit_identity,
        'official_execution': 'passed', 'candidate_gpu_execution': False,
        'invocation_identity': invocation_identity(jit_function, descriptions, grid, options,
                                                  jit_identity=jit_identity)}
    owner = spec.source.ttir.parent
    if owner != directory:
        if owner.parent != directory.parent:
            raise ContractError('Captured specialization must belong to the same frontend directory')
        record['specialization_callsite'] = owner.name
    _write_json(occurrence_record, record)
    if _specializations is not None:
        _specializations[key] = spec
    return FrontendExport(call, spec.source, controls, tensors, abi, spec.frontend_identity, jit_identity,
                          occurrence_record, spec.written_arguments)


def export_official_variant(kernel,directory,source_sha256,abi, *, warp_binding=None):
    """Retain the exact already successful ordinary JIT product."""
    from .compiler import _file_identity, seal_variant_artifact
    directory=Path(directory);directory.mkdir()
    variant=identity(('official-jit.v1',kernel.hash))
    metadata=dict(kernel.metadata._asdict())
    metadata.update(target=asdict(kernel.metadata.target),hash=variant,
        layout_plan_id=variant,layout_search_source_sha256=source_sha256)
    if warp_binding is not None:
        metadata['layout_warp_binding'] = warp_binding
    files={'final.ttgir':kernel.asm['ttgir'],'kernel.llir':kernel.asm['llir'],
        'kernel.amdgcn':kernel.asm['amdgcn'],'kernel-abi.json':json.dumps(abi)}
    for name,value in files.items():(directory/name).write_text(value)
    seal_variant_artifact(directory,variant,metadata,
        {'passed':True,'decisions':[],'failures':[],'origin':'official_jit'},
        {'official_jit_reuse':0},'isa',
        compilation_identity=identity(('official-jit',kernel.hash)),source_identity=source_sha256)
    binary=kernel.asm['hsaco'];(directory/'kernel.hsaco').write_bytes(binary)
    _write_json(directory/'binary-manifest.json',{'variant_id':variant,
        'sha256':_file_identity(directory/'kernel.hsaco')})

"""Explicit HCU variant lowering; no candidate GPU execution or legacy RLC.

This is the per-kernel artifact engine for a whole-operator coordinator, not a
replacement that chooses independent per-kernel winners. The region/selection
layer decides which complete operator plan may execute.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from collections import OrderedDict
from functools import lru_cache
import hashlib
import json
import re
import os
from pathlib import Path
import time
from .contracts import ContractError, identity, canonical_value
from .audit import PRIMARY_ROLES, capture_expectations, audit_lowered_anchors, edited_anchor_roles


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=32)
def _content_identity(path, device, inode, size, mtime_ns, ctime_ns):
    return file_sha256(path)


def _file_identity(path):
    path = Path(path).resolve(); stat = path.stat()
    return _content_identity(str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def check_search_scope(text):
    # Check both the original TLE op and TTGIR attributes. A later pass may
    # remove the op or even the attribute without preserving its boundary.
    if any(tag in text for tag in ('tle.gpu.set_layout', 'tle.set_layout',
                                   'tle.explicit_encoding', 'tle.explicit_memory_encoding',
                                   'tle.dsl_region', 'tle.raw.', 'tle.node_buffer_bindings',
                                   'tt.distributed.', 'hcu.layout.candidate', 'hcu.layout.frozen')):
        from .contracts import UnsupportedScope
        raise UnsupportedScope('Explicit or distributed layout requires the official specialization')


def planning_point():
    # Keep the conversion edges used by the matrix/SCF and collective
    # frontiers. Alternate cuts are only for isolated diagnostic runs.
    cut = os.environ.get("HCU_LAYOUT_PLANNING_POINT", "mma")
    if cut not in ("mma", "before-mls", "hoist"):
        raise ValueError("Unknown HCU layout planning point")
    return cut


def pipeline_identity():
    """Bind process-local sessions and persistent artifacts to one cut."""
    from triton import knobs
    return {'policy': 'hcu-single-region.v2',
            'cut': planning_point(),
            'knobs': {name: getattr(knobs.hcu, name, None) for name in (
                'use_buffer_ops', 'use_buffer_atomics', 'buffer_ops_analyze_small_tensor_range',
                'use_block_pingpong', 'use_in_thread_transpose', 'use_async_copy',
                'global_prefetch', 'local_prefetch', 'scalarize_packed_fops')}}


def toolchain_identity(backend, options):
    libraries = {name: _file_identity(path) for name, path in options.extern_libs}
    result = {'clang': _file_identity(backend.path_to_rocm_clang()), 'device_libraries': libraries}
    if hasattr(backend, 'path_to_rocm'):
        root = Path(backend.path_to_rocm())
        for tool in ('dcc/bin/dcc', 'amdgcn/bitcode/asanrtl.bc', 'amdgcn/bitcode/libnvshmem_device.bc'):
            if (root / tool).is_file():
                result[tool] = _file_identity(root / tool)
        if 'flagcx' in libraries:
            manifest = Path(dict(options.extern_libs)['flagcx']).with_name('metadata.json')
            if manifest.is_file():
                result['flagcx_manifest'] = _file_identity(manifest)
    return result


def codegen_inputs(backend, options):
    from triton._C.libtriton import get_cache_invalidating_env_vars
    from triton.runtime.cache import triton_key
    return {'triton': triton_key(),
            'pipeline': pipeline_identity(), 'toolchain': toolchain_identity(backend, options),
            'options': options.__dict__, 'environment': get_cache_invalidating_env_vars()}


def executable_identity(assembly_sha256, abi, metadata):
    metadata = dict(metadata)
    for name in ('hash', 'layout_plan_id', 'layout_search_source_sha256'): metadata.pop(name, None)
    return identity((assembly_sha256, abi, metadata))


class CandidateLoweringError(RuntimeError):
    pass


@dataclass(frozen=True)
class LoweredVariant:
    id: str
    directory: Path
    metadata: dict
    certificate: dict
    cache_hit: bool
    stage: str = 'isa'


def write_hashed_file(path, text):
    data = text.encode()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def seal_variant_artifact(directory,variant,metadata,certificate,times,stage,*,
                          compilation_identity,source_identity,structural_mode='identity',
                          source_stage='ttir',cache_events=(),written_digests=None):
    """One artifact format for ordinary JIT and searched continuations."""
    directory=Path(directory)
    digests = dict(written_digests or {})
    for name, record in (('compiler-metadata.json', metadata), ('lowered-certificate.json', certificate),
                         ('lowering-times.json', times)):
        digests[name] = write_hashed_file(directory / name, json.dumps(record, indent=2))
    files={p.name:digests.get(p.name) or file_sha256(p) for p in directory.iterdir() if p.is_file()
           and p.name not in ('manifest.json','manifest.json.tmp','failure.json')}
    record={'schema':'hcu-variant-artifact.v1',
        'status':'complete' if stage=='isa' else 'ttgir_ready',
        'structural_mode':structural_mode,'variant_id':variant,
        'compilation_identity':compilation_identity,'source_ttir_sha256':source_identity,
        'gpu_execution':False,'files':files,'times':times,'cache_events':list(cache_events)}
    if source_stage!='ttir':
        record['source_stage']=source_stage
        record['source_ir_sha256']=record.pop('source_ttir_sha256')
    temporary=directory/'manifest.json.tmp'
    temporary.write_text(json.dumps(record,indent=2));temporary.replace(directory/'manifest.json')
    return LoweredVariant(variant,directory,dict(metadata),certificate,False,stage)


def cached_codegen_stage(cache, codegen_identity, name, source, metadata, compute):
    trace = {key: metadata[key] for key in ('hash', 'layout_plan_id', 'layout_search_source_sha256') if key in metadata}
    semantic = {key: value for key, value in metadata.items() if key not in trace}
    def build():
        text = compute()
        if not isinstance(text, str) or not text.strip(): raise CandidateLoweringError('Empty ' + name + ' compiler output')
        clean = {key: value for key, value in metadata.items() if key not in trace}
        return {'output': text.encode(), 'metadata.json': json.dumps(canonical_value(clean), sort_keys=True).encode()}
    # LLVM/ISA code generation consumes the final IR, options, metadata and
    # toolchain, not the earlier planning recipe. Variant ownership still
    # binds the full compilation_identity in every artifact manifest.
    files, hit = cache.resolve(name, {'codegen_identity': codegen_identity,
        'input_sha256': hashlib.sha256(source.encode()).hexdigest(), 'typed_metadata': canonical_value(semantic)}, build)
    if hit:
        from .serde import restore_canonical
        restored = restore_canonical(json.loads(files['metadata.json']))
        metadata.clear()
        metadata.update(restored)
        metadata.update(trace)
    return files['output'].decode()


def publish_verified_variant(compiler, specification, prepared, receipt):
    """Publish the checked final TTGIR once, directly from generation."""
    variant = identity(('hcu-variant.v1', compiler.compilation_identity, specification))
    directory = Path(receipt['canonical_ttgir']).parent / 'artifacts' / variant
    directory.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, file_key, digest_key in (('materialized.ttgir', 'materialized_ttgir', 'materialized_sha256'),
                                      ('final.ttgir', 'canonical_ttgir', 'canonical_sha256'),
                                      ('verification.json', 'final_verification', 'final_verification_sha256')):
        destination = directory / name
        if destination.exists():
            if file_sha256(destination) != receipt[digest_key]:
                raise ContractError('Published candidate evidence changed: ' + str(destination))
        else:
            os.link(receipt[file_key], destination)
        digests[name] = receipt[digest_key]
    metadata = dict(prepared['metadata'], hash=variant, layout_plan_id=variant,
                    layout_search_source_sha256=compiler.source_identity)
    metadata['name'] = prepared['entry_symbol']
    context = {'options': dict(compiler.options.__dict__), 'codegen_inputs': compiler.codegen_inputs,
               'typed_metadata': metadata,
               'codegen_identity': compiler.codegen_identity}
    for name, record in (('plan.json', specification), ('kernel-abi.json', prepared['arguments']),
                         ('continuation.json', canonical_value(context))):
        digests[name] = write_hashed_file(directory / name, json.dumps(record))
    return seal_variant_artifact(directory, variant, metadata, prepared['certificate'], prepared['times'],
        'ttgir', compilation_identity=compiler.compilation_identity, source_identity=compiler.source_identity,
        structural_mode=compiler.structural_mode, source_stage=compiler.source_stage, written_digests=digests)


class ContinuationSession:
    """Bounded codegen contexts owned by one serial Native worker.

    Modules are deliberately not cached: make_llir mutates its input. Contexts
    and dialect registrations survive between candidates with the same options.
    """
    def __init__(self, capacity=8):
        self.capacity = capacity
        self.contexts = OrderedDict()

    def acquire(self, continuation):
        from triton._C.libtriton import ir
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        from .stage_cache import StageCache
        key = continuation['codegen_identity']
        if identity(continuation['codegen_inputs']) != key:
            raise ContractError('Codegen context identity changed')
        cached = self.contexts.get(key)
        if cached is None:
            backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
            options = backend.parse_options(continuation['options'])
        else:
            backend, options, _, _ = cached
        expected = {k:v for k,v in continuation['codegen_inputs'].items() if k != 'official_jit'}
        if identity(codegen_inputs(backend, options)) != identity(expected):
            raise ContractError('Codegen environment differs from verified TTGIR')
        if cached is None:
            context = ir.context(); ir.load_dialects(context); backend.load_dialects(context)
            cached = backend, options, context, StageCache()
            self.contexts[key] = cached
            if len(self.contexts) > self.capacity:
                self.contexts.popitem(last=False)
        self.contexts.move_to_end(key)
        return cached


def continue_variant_isa(source, artifact_root, *, progress=None, session=None):
    """Only final IR and codegen context cross this boundary, never a search plan."""
    import fcntl
    import tempfile
    from .artifacts import read_verified_variant

    original = read_verified_variant(source, stage='ttgir')
    if original.stage == 'isa':
        return original
    from .serde import restore_canonical
    context = restore_canonical(json.loads((original.directory/'continuation.json').read_text()))
    codegen = (session or ContinuationSession()).acquire(context)
    parent = Path(artifact_root) / 'isa'
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / original.id
    with (parent / (original.id + '.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (destination / 'manifest.json').exists():
            existing = read_verified_variant(destination)
            if existing.id != original.id or any(file_sha256(destination/name) != file_sha256(original.directory/name)
                    for name in ('final.ttgir', 'kernel-abi.json', 'continuation.json')):
                raise ContractError('Cached executable does not match the scored TTGIR and ABI')
            return existing
        with tempfile.TemporaryDirectory(prefix='.lower-', dir=parent) as temporary:
            directory = Path(temporary) / original.id
            directory.mkdir()
            _lower_verified_isa(original, directory, progress, context, codegen)
            if destination.exists():
                # Recover partial directories produced by the old publisher.
                destination.rename(Path(temporary) / 'incomplete')
            directory.rename(destination)
        return replace(read_verified_variant(destination), cache_hit=False)


def _lower_verified_isa(original, directory, progress, context, codegen):
    from triton._C.libtriton import ir

    started = time.monotonic()
    backend, options, native_context, cache = codegen
    for name in ('final.ttgir', 'kernel-abi.json', 'continuation.json'):
        os.link(original.directory/name, directory/name)
    manifest = json.loads((original.directory/'manifest.json').read_text())
    metadata = deepcopy(context['typed_metadata'])
    if json.loads(json.dumps(metadata)) != original.metadata:
        raise ContractError('TTGIR continuation metadata differs from its sealed context')
    times = {'continuation_prepare':time.monotonic()-started}
    cache_start = len(cache.events)
    def stage(name, text, compute):
        begin = time.monotonic()
        if progress is not None: progress(name,'running',times)
        try:
            value=cached_codegen_stage(cache,context['codegen_identity'],name,text,metadata,compute)
        except Exception as error:
            (directory/'failure.json').write_text(json.dumps({'stage':name,'reason':str(error),'completed_stages':times}))
            if progress is not None: progress(name,'failed',times)
            raise
        times[name]=time.monotonic()-begin
        if progress is not None: progress(name,'complete',times)
        return value
    def lower_llvm():
        # A stage cache hit does not need a parsed, mutable ModuleOp at all.
        module = ir.parse_mlir_module(str(directory/'final.ttgir'), native_context)
        module.context = native_context
        return backend.make_llir(module, metadata, options, _layout_candidate=True)
    llvm = stage('llvm', (directory/'final.ttgir').read_text(), lower_llvm)
    (directory/'kernel.llir').write_text(llvm)
    assembly = stage('amdgcn', llvm, lambda: backend.make_amdgcn(llvm, metadata, options))
    (directory/'kernel.amdgcn').write_text(assembly)
    (directory/'ttgir-origin.json').write_text(json.dumps({'directory':str(original.directory)}))
    return seal_variant_artifact(directory, original.id, metadata, original.certificate, times, 'isa',
        compilation_identity=manifest['compilation_identity'],
        source_identity=metadata['layout_search_source_sha256'],
        structural_mode=manifest.get('structural_mode','identity'),
        source_stage=manifest.get('source_stage','ttir'), cache_events=cache.events[cache_start:])


SHARED_RECIPES = ('shared-interfaces', 'shared-no-phase', 'shared-bank-phase', 'shared-rotating', 'shared-padded', 'shared-linear')
POST_PREFIX_RECIPES = ('use-ownership', 'scalar-views', *SHARED_RECIPES)


class KernelCompiler:
    native_materialization_supported = True
    materialize_returns_verified = True
    candidate_normalization_supported = True

    def __init__(self, source_ttir, options=None, *, candidate_cap=64, candidate_mode=False, original_pipeline=False, late_pipeline=False,
                 structural_mode='identity', source_stage='ttir', heuristic_facts=False, prefix=None):
        if source_stage not in ('ttir', 'ttgir'):
            raise ContractError('Unknown kernel source stage')
        if source_stage == 'ttgir' and (late_pipeline or structural_mode != 'identity'):
            raise ContractError('Encoded snapshots use their captured pipeline and identity structure')
        self.source_stage = source_stage
        constructor_started = time.monotonic()
        # Imports here are deliberate: importing the package/CPU contracts does
        # not query a GPU or load the native extension.
        import triton
        from triton._C.libtriton import ir, hcu, get_cache_invalidating_env_vars
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        from triton.runtime.cache import triton_key
        self.constructor_started = constructor_started
        self.constructor_times = {'imports':time.monotonic()-constructor_started}
        begin = time.monotonic()
        self.ir, self.hcu = ir, hcu
        self.candidate_normalization_supported = all(hasattr(hcu.layout, name) for name in
            ('canonicalize_physical_encodings', 'check_capabilities', 'reconcile_casts',
             'prepare_in_place', 'cse_in_place'))
        self.backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
        parsed_options = dict(options or {})
        if structural_mode == 'matrix-kpack':
            pack = parsed_options.get('kpack', 1)
            if pack not in (1, 2):
                raise ContractError('Alternate matrix packing requires kpack=1 or 2')
            parsed_options['kpack'] = 3 - pack
        self.options = self.backend.parse_options(parsed_options)
        self.source = Path(source_ttir).resolve()
        self.source_identity = _file_identity(self.source)
        if not original_pipeline:
            self.backend.layout_cut(self.options)
            check_search_scope(self.source.read_text())
        recipe, separator, allocation = structural_mode.partition('@')
        if separator and (recipe not in SHARED_RECIPES or not re.fullmatch(r'op[0-9]+', allocation)):
            raise ContractError('Unknown private allocation for shared layout')
        if recipe not in ('identity', 'inputs', 'outputs', 'all', 'chains', 'matrix-kpack', *POST_PREFIX_RECIPES):
            raise ContractError('Unknown candidate recipe')
        if structural_mode != 'identity' and (original_pipeline or not candidate_mode or
                                              (late_pipeline and recipe not in SHARED_RECIPES)):
            raise ContractError('Candidate recipe is incompatible with the requested pipeline')
        if prefix is None:
            self.context = ir.context()
            ir.load_dialects(self.context)
            self.backend.load_dialects(self.context)
            module = ir.parse_mlir_module(str(self.source), self.context)
            module.context = self.context
        else:
            if (recipe not in POST_PREFIX_RECIPES or source_stage != 'ttir' or
                    prefix.structural_mode != 'identity' or prefix.source != self.source or
                    prefix.source_identity != self.source_identity or prefix.options != self.options or
                    prefix.original_pipeline or prefix.late_pipeline != late_pipeline):
                raise ContractError('Candidate prefix belongs to a different compilation')
            self.context = prefix.context
        self.structural_mode = structural_mode
        self.structural_proof = None
        self.structural_ttir = None
        self.structural_source_ir = None
        self.structural_ir_stage = 'ttir'
        post_structure = structural_mode == 'use-ownership'
        self.deferred_scalar_views = structural_mode == 'scalar-views'
        self.deferred_shared_interfaces = recipe in SHARED_RECIPES
        self.structural_modes = ()
        self.structural_analysis_error = None
        self.structural_analysis = None
        self.observable_state_proof = None
        self.observable_state_ttir = None
        if prefix is not None:
            self.observable_state_proof = prefix.observable_state_proof
            self.observable_state_ttir = prefix.observable_state_ttir
            self.structural_source_ir = self.observable_state_ttir
        elif source_stage == 'ttir' and candidate_mode and not original_pipeline:
            if not hasattr(hcu.layout, 'canonicalize_observable_state'):
                raise ContractError('Candidate construction requires native observable-state support')
            module, proof = hcu.layout.canonicalize_observable_state(module)
            module.context = self.context
            self.observable_state_proof = json.loads(proof)
            if self.observable_state_proof.get('changed'):
                self.observable_state_ttir = module.str()
                # Later structural proofs start from this canonical TTIR,
                # while the original ABI/source identity remains unchanged.
                self.structural_source_ir = self.observable_state_ttir
        if structural_mode not in ('identity', 'matrix-kpack') and not post_structure and not self.deferred_scalar_views and not self.deferred_shared_interfaces:
            module, raw = hcu.layout.pack_static_fields(module, structural_mode)
            module.context = self.context
            self.structural_proof = json.loads(raw)
            if not self.structural_proof['groups']:
                raise ContractError('No proven field groups for the requested structural mode')
            self.structural_ttir = module.str()
        elif structural_mode == 'identity' and source_stage == 'ttir' and candidate_mode and not original_pipeline and not late_pipeline:
            # A finite graph proposal, not a second layout search. Each
            # proposed graph will run the SAME anchor closure and coordinator.
            try:
                preview, raw = hcu.layout.pack_static_fields(module, 'all')
                preview.context = self.context
                self.structural_analysis = json.loads(raw)
                kinds = {g['kind'] for g in self.structural_analysis['groups']}
                self.structural_modes = (('inputs', 'outputs', 'all') if kinds == {'load', 'store'} else
                                         ('inputs',) if kinds == {'load'} else
                                         ('outputs',) if kinds == {'store'} else ())
            except ValueError as error:
                self.structural_analysis_error = str(error)
            try:
                preview, raw = hcu.layout.pack_static_fields(module, 'chains')
                preview.context = self.context
                chains = json.loads(raw)
                if chains['groups']:
                    self.structural_modes += ('chains',)
                    if self.structural_analysis is None:
                        self.structural_analysis = {'groups': [], 'rejected': []}
                    self.structural_analysis['parallel_reduction_chains'] = chains
            except ValueError as error:
                self.structural_analysis_error = (self.structural_analysis_error or '') + '; chains: ' + str(error)
        initial_metadata = dict(self.options.__dict__)
        self.constructor_times['context_parse']=time.monotonic()-begin
        begin=time.monotonic()
        self.original_pipeline = original_pipeline
        self.late_pipeline = late_pipeline
        if original_pipeline and late_pipeline: raise ContractError('Original and mutable late stages are distinct')
        if late_pipeline and prefix is None:
            module = hcu.layout.mark_lineage(module); module.context = self.context
        if prefix is not None:
            self.planning = prefix.planning
            initial_metadata = deepcopy(prefix.initial_metadata)
        elif source_stage == 'ttgir':
            # The source is an actual final snapshot, not TTIR to optimize a
            # second time. A proved rank-one pointwise topology change still
            # enters the SAME native closure/coordinator, without a pipeline.
            if module.get_int_attr('ttg.threads-per-warp') != 64 or \
                    module.get_int_attr('ttg.num-ctas') not in (None, 1):
                raise ContractError('Encoded snapshot requires gfx936/Wave64 and one CTA')
            if module.get_int_attr('ttg.num-warps') != self.options.num_warps:
                if original_pipeline:
                    raise ContractError('Original encoded snapshot retains its captured topology')
                module = hcu.layout.retarget_pointwise_topology(module, self.options.num_warps)
                module.context = self.context
                self.encoded_topology_retargetable = True
            else:
                self.encoded_topology_retargetable = (not original_pipeline and
                    hcu.layout.supports_pointwise_topology(module))
            self.planning = hcu.layout.clone(module) if original_pipeline else hcu.layout.prepare(module)
            initial_metadata['tensordesc_meta'] = self.planning.get_tensordesc_metadata()
        elif original_pipeline and (self.source.parent/'official/manifest.json').is_file():
            from .artifacts import read_verified_variant
            official=read_verified_variant(self.source.parent/'official')
            if official.metadata['layout_search_source_sha256']!=self.source_identity or \
                    official.metadata['num_warps']!=self.options.num_warps:
                raise ContractError('Official TTGIR belongs to another source/topology')
            self.planning=ir.parse_mlir_module(str(official.directory/'final.ttgir'),self.context)
            self.planning.context=self.context
            initial_metadata['tensordesc_meta']=self.planning.get_tensordesc_metadata()
        elif late_pipeline or original_pipeline:
            self.planning = self.backend.make_ttgir(module, initial_metadata, self.options)
        else:
            self.planning = self.backend.make_layout_planning_ttgir(
                module, initial_metadata, self.options, candidate_mode=candidate_mode)
        self.planning.context = self.context
        if post_structure:
            self.structural_source_ir = self.planning.str()
            self.planning, raw = hcu.layout.pack_static_fields(self.planning, structural_mode)
            self.planning.context = self.context
            self.structural_proof = json.loads(raw)
            if not self.structural_proof['groups']:
                raise ContractError('No proved use interfaces for the requested structural mode')
            self.structural_ttir = self.planning.str()
            self.structural_ir_stage = 'ttgir'
        elif structural_mode == 'identity' and source_stage == 'ttir' and candidate_mode and not original_pipeline and not late_pipeline:
            for mode in ('use-ownership', 'scalar-view-potential'):
                try:
                    preview, raw = hcu.layout.pack_static_fields(self.planning, mode)
                    preview.context = self.context
                    proof = json.loads(raw)
                    if proof['groups']:
                        selected_mode = 'scalar-views' if mode == 'scalar-view-potential' else mode
                        self.structural_modes += (selected_mode,)
                        if self.structural_analysis is None:
                            self.structural_analysis = {'groups': [], 'rejected': []}
                        self.structural_analysis.setdefault('use_interfaces', {})[mode] = proof
                except ValueError as error:
                    self.structural_analysis_error = (self.structural_analysis_error or '') + '; ' + mode + ': ' + str(error)
        if structural_mode == 'identity' and late_pipeline and candidate_mode:
            preview, raw = hcu.layout.pack_static_fields(self.planning, 'shared-interface-potential')
            preview.context = self.context
            shared = json.loads(raw)
            if shared['groups']:
                self.structural_modes += ('shared-interfaces',)
                for group in shared['groups']:
                    root = group.get('allocation_root')
                    if root is None:
                        continue
                    variants = ['shared-no-phase']
                    if len(shared['groups']) > 1:
                        variants.append('shared-interfaces')
                    for field, name in (('bank_phase_supported', 'shared-bank-phase'), ('rotating_supported', 'shared-rotating'), ('padding_supported', 'shared-padded'),
                                        ('linear_supported', 'shared-linear')):
                        if group.get(field):
                            variants.append(name)
                    self.structural_modes += tuple(f'{variant}@{root}' for variant in variants)
                if self.structural_analysis is None:
                    self.structural_analysis = {'groups': [], 'rejected': []}
                self.structural_analysis['shared_interfaces'] = shared
        self.initial_metadata = dict(initial_metadata)
        if not self.planning.verify(): raise ContractError('Planning snapshot is invalid')
        self.constructor_times['planning']=time.monotonic()-begin
        begin=time.monotonic()
        same_snapshot = prefix is not None and prefix.planning is self.planning
        self.session = None
        if same_snapshot:
            self.session = prefix.session
            self.catalog = dict(prefix.catalog)
        elif hasattr(hcu.layout, 'planning_session') and not original_pipeline:
            self.session = hcu.layout.planning_session(self.planning)
            self.catalog = json.loads(self.session.catalog(0 if heuristic_facts else candidate_cap, not heuristic_facts))
        elif original_pipeline:
            self.catalog = json.loads(hcu.layout.facts(self.planning))
        elif heuristic_facts:
            self.catalog = json.loads(hcu.layout.analyze(self.planning, 0, emit_candidates=False))
        else:
            self.catalog = json.loads(hcu.layout.analyze(self.planning, candidate_cap))
        self.catalog['structural_mode'] = structural_mode
        self.catalog['source_stage'] = source_stage
        if self.structural_proof is not None:
            self.catalog['structural_proof'] = self.structural_proof
        if self.observable_state_proof is not None:
            self.catalog['observable_state_proof'] = self.observable_state_proof
        self.infer_many = None
        if self.session:
            self.inference_session = self.session.infer
            self._guidance_session = self.session.guide
            self.infer_many = self._infer_many
            self.materialization_session = self.session.materialize
        else:
            session = getattr(hcu.layout, 'inference_session', None)
            self.inference_session = session(self.planning) if session is not None else None
            materializer = getattr(hcu.layout, 'materialization_session', None)
            self.materialization_session = (materializer(self.planning)
                if materializer is not None and not original_pipeline else None)
        from .candidate_records import MaterializationEncoder
        from .native import baseline_materialization
        self.materialization_encoder = MaterializationEncoder(
            baseline_materialization(self.catalog) if self.session else None, session=self.session,
            layout_links=self.catalog.get('layout_links', ()))
        self.constructor_times['catalog_index']=time.monotonic()-begin
        begin=time.monotonic()
        self.snapshot_counts = {'ttir_parses': int(prefix is None and source_stage == 'ttir'),
                                'prefix_runs': int(prefix is None and source_stage == 'ttir' and not original_pipeline),
                                'native_snapshots': int(self.session is not None and not same_snapshot)}
        self.has_catalog_seeds = (prefix.has_catalog_seeds if same_snapshot else not heuristic_facts)
        self.triton_version = triton.__version__
        codegen = codegen_inputs(self.backend, self.options)
        toolchain = codegen['toolchain']
        frontend_path = self.source.parent / 'frontend.json'
        if source_stage == 'ttir' and frontend_path.is_file():
            frontend = json.loads(frontend_path.read_text())
            if frontend.get('schema') == 'hcu-frontend-export.v2':
                if frontend['call']['specialization'] != self.source_identity:
                    raise ContractError('Official JIT export source changed')
                official = frontend['jit_identity']
                if (official['environment'] != codegen['environment'] or
                        official['toolchain'] != toolchain):
                    raise ContractError('Compilation environment differs from the official JIT baseline')
                codegen['official_jit'] = frontend['jit_identity']
        self.codegen_inputs = codegen
        self.codegen_identity = identity(codegen)
        compilation_inputs = dict(codegen,
            source_ttir_sha256=self.source_identity, candidate_mode=candidate_mode,
            original_pipeline=original_pipeline, late_pipeline=late_pipeline,
            structural_mode=structural_mode,
            structural_fingerprint=(self.structural_proof or {}).get('transformed_fingerprint'),
            observable_state_fingerprint=(self.observable_state_proof or {}).get('transformed_fingerprint'))
        if source_stage != 'ttir': compilation_inputs['source_stage'] = source_stage
        self.compilation_identity = identity(compilation_inputs)
        self.constructor_times['strong_identity']=time.monotonic()-begin
        self.constructor_seconds = time.monotonic() - self.constructor_started
        from .stage_cache import StageCache
        self.stage_cache = StageCache()

    def _infer_many(self, requests):
        encoder = self.materialization_encoder
        encoder.intern(encoding for *_, encoding in requests)
        return self.session.infer_many([(op, side, index, encoder.index(encoding))
                                        for op, side, index, encoding in requests])

    def infer(self, operation, side, index, encoding):
        if self.inference_session is not None:
            return self.inference_session(operation, side, index, encoding)
        return self.hcu.layout.infer(self.planning, operation, side, index, encoding)

    def seed_catalog(self):
        # Keep the immutable planning snapshot, inference and materializer.
        # Seed and terminal facts can be requested independently of verification.
        catalog = dict(self.catalog)
        if not self.has_catalog_seeds:
            self.catalog.update(json.loads(self.session.catalog(0, True) if self.session else
                                           self.hcu.layout.analyze(self.planning, 0)))
            self.has_catalog_seeds = True
            catalog = dict(self.catalog)
        return catalog

    def guide(self, operation, side, index, encoding):
        if not hasattr(self, '_guidance_session'):
            self._guidance_session = self.hcu.layout.guidance_session(self.planning)
        return json.loads(self._guidance_session(operation, side, index, encoding))

    def materialize(self, specification):
        verified = False
        if self.original_pipeline:
            # The ordinary full pipeline already contains lowered backend ops
            # outside the searchable prefix. Its baseline is immutable, not a
            # request to run the prefix rewriter over final pipeline internals.
            from .native import baseline_materialization
            if specification != baseline_materialization(self.catalog):
                raise ContractError('The original full-pipeline candidate cannot be edited')
            module = self.hcu.layout.clone(self.planning)
        else:
            materializer = getattr(self, 'materialization_session', None)
            if materializer is not None:
                encoded = self.materialization_encoder.encode(specification)
                module = materializer(json.dumps(encoded, separators=(',', ':')))
            else:
                module = self.hcu.layout.materialize(
                    self.planning, json.dumps(specification, separators=(',', ':')))
                module.context = self.context
                module = self.hcu.layout.cse_preserving_origins(module)
            # Both native entry points verify the cleaned result. A deferred
            # structural rewrite below invalidates this particular check.
            verified = True
        if getattr(self, 'deferred_scalar_views', False) or getattr(self, 'deferred_shared_interfaces', False):
            module.context = self.context
            self.structural_source_ir = module.str()
            mode = 'scalar-views' if self.deferred_scalar_views else self.structural_mode
            module, raw = self.hcu.layout.pack_static_fields(module, mode)
            self.structural_proof = json.loads(raw)
            if self.deferred_shared_interfaces and not self.structural_proof['groups']:
                raise CandidateLoweringError('No private LDS descriptor changed')
            self.structural_ttir = module.str()
            self.structural_ir_stage = 'ttgir'
            verified = False
        module.context = self.context
        if 'dot_supply' in specification:
            from .dot_supply import apply_supply
            module = apply_supply(self, module, specification['dot_supply'])
            verified = False
        if not verified and not module.verify():
            raise CandidateLoweringError('Materialized candidate failed native verification')
        return module

    def write_structural_evidence(self, directory):
        directory = Path(directory)
        from .stage_cache import token, read_stable
        # Static proofs belong to the compiler snapshot. Deferred rewrites
        # replace these fields for each candidate and must not share them.
        key = (token(self.source), getattr(self, 'structural_ttir', None),
               getattr(self, 'structural_source_ir', None),
               json.dumps(getattr(self, 'structural_proof', None), sort_keys=True))
        cached = getattr(self, '_structural_evidence', None)
        if cached is not None and cached[0] == key:
            for name, original in cached[1].items():
                destination = directory / name
                if destination != original and not destination.exists():
                    os.link(original, destination)
            return
        before = read_stable(self.source)
        if hashlib.sha256(before).hexdigest() != self.source_identity:
            raise ContractError('Original TTIR changed before structural evidence export')
        written = {}
        def write(name, data):
            path = directory / name
            path.write_bytes(data)
            written[name] = path
        observable = getattr(self, 'observable_state_proof', None)
        canonical = getattr(self, 'observable_state_ttir', None)
        if observable is not None and canonical is not None:
            after = canonical.encode()
            write('observable-state-source.ttir', before)
            write('observable-state-transformed.ttir', after)
            write('observable-state-proof.json', json.dumps(dict(
                observable, original_source_ttir_sha256=self.source_identity,
                transformed_ir_sha256=hashlib.sha256(after).hexdigest(),
                compilation_identity=self.compilation_identity), indent=2, sort_keys=True).encode())
        proof = getattr(self, 'structural_proof', None)
        if proof is None:
            self._structural_evidence = key, written
            return
        after = self.structural_ttir.encode()
        stage = getattr(self, 'structural_ir_stage', 'ttir')
        structural_source = (getattr(self, 'structural_source_ir', None) or before.decode()).encode()
        write('structural-source.' + stage, structural_source)
        write('structural-transformed.' + stage, after)
        record = dict(proof, original_source_ttir_sha256=self.source_identity,
                      source_ir_stage=stage, source_ir_sha256=hashlib.sha256(structural_source).hexdigest(),
                      transformed_ir_sha256=hashlib.sha256(after).hexdigest(),
                      compilation_identity=self.compilation_identity)
        if stage == 'ttir':
            record.update(source_ttir_sha256=self.source_identity,
                          transformed_ttir_sha256=hashlib.sha256(after).hexdigest())
        write('structural-proof.json', (json.dumps(record, indent=2) + '\n').encode())
        self._structural_evidence = key, written

    def _cached_variant(self, directory, variant, require_survival, stage):
        manifest_path = directory / 'manifest.json'
        if not manifest_path.is_file():
            raise CandidateLoweringError('Incomplete artifact directory needs an explicit retry workspace: ' + str(directory))
        from .stage_cache import read_stable
        manifest = json.loads(read_stable(manifest_path))
        ready = manifest.get('status') == 'complete'
        partial = manifest.get('status') == 'ttgir_ready'
        if not ready and not partial: raise ContractError('Incomplete artifact manifest')
        required = {'plan.json', 'planning.ttgir', 'materialized.ttgir', 'materialized-expectations.json',
                    'final.ttgir', 'lowered-certificate.json', 'compiler-metadata.json', 'lowering-times.json'}
        if stage == 'isa' and ready: required |= {'kernel.llir', 'kernel.amdgcn'}
        if manifest.get('schema') != 'hcu-variant-artifact.v1' or manifest.get('variant_id') != variant or \
                manifest.get('compilation_identity') != self.compilation_identity or not required <= set(manifest.get('files', {})):
            raise ContractError('Incomplete or foreign artifact manifest')
        for name, expected in manifest['files'].items():
            if Path(name).name != name or name in ('.', '..'):
                raise ContractError('Unsafe artifact manifest path')
            if hashlib.sha256(read_stable(directory / name)).hexdigest() != expected:
                raise ContractError('A content-addressed artifact was modified: ' + name)
        for name in ('final.ttgir',) + (('kernel.llir', 'kernel.amdgcn') if stage == 'isa' and ready else ()):
            if not (directory / name).stat().st_size: raise ContractError('Cached compiler evidence is empty')
        metadata = json.loads((directory / 'compiler-metadata.json').read_text())
        certificate = json.loads((directory / 'lowered-certificate.json').read_text())
        if require_survival and not certificate['passed']:
            raise CandidateLoweringError('Cached variant did not preserve selected anchors')
        if stage == 'isa' and not ready: return None
        return LoweredVariant(variant, directory, metadata, certificate, True, 'isa' if ready else 'ttgir')

    def prepare_selected_ir(self, specification, metadata=None, *, directory=None,
                            require_survival=True):
        """Reach the actual final TTGIR and check every selected physical anchor.

        Candidate equivalence is decided after the same suffix used by normal
        lowering. Planning graphs with different conversion routes, temporary
        values or pipeline entry stages are not distinct executable candidates
        when this complete verified continuation yields identical IR/metadata.
        """
        if metadata is None:
            metadata = deepcopy(getattr(self, 'initial_metadata', self.options.__dict__))
            metadata.update(triton_version=self.triton_version,
                            target={'backend': 'hip', 'arch': 'gfx936', 'warp_size': 64})
        times = {}
        begin = time.monotonic()
        module = self.materialize(specification)
        times['native_materialize'] = time.monotonic() - begin
        begin = time.monotonic()
        materialized_ir = module.str()
        anchor_facts = getattr(self.hcu.layout, 'anchor_facts', None)

        def facts(current, origins):
            return json.loads(anchor_facts(current, PRIMARY_ROLES, tuple(origins)) if anchor_facts is not None
                              else self.hcu.layout.facts(current, PRIMARY_ROLES))

        edited = edited_anchor_roles(self.catalog, specification)
        if getattr(self, 'structural_mode', None) == 'matrix-kpack':
            matrix = {op['id']: set(op['semantic_roles']) & set(PRIMARY_ROLES)
                      for op in self.catalog['operations'] if op['name'] == 'tt.dot'
                      and any(port.get('matrix_geometry') for port in op['results'])}
            if not matrix:
                raise CandidateLoweringError('Alternate instruction packing produced no matrix contract')
            edited.update(matrix)
        if not self.original_pipeline:
            # Materialization validated *all* requested tensor ports in C++
            # before CSE. Include even unchanged execution anchors here.
            for op in self.catalog['operations']:
                roles = set(op.get('semantic_roles', ())).intersection(PRIMARY_ROLES)
                if roles and any(port.get('tensor') for side in ('operands', 'results') for port in op[side]):
                    edited[op['id']] = roles
        supply = specification.get('dot_supply')
        if supply:
            for origin in supply['descriptors']:
                if origin.startswith('supply'):
                    edited[origin] = {'load-value'}
        materialized = facts(module, edited)
        expected = capture_expectations(self.catalog, specification, materialized, edited=edited)
        times['materialized_facts'] = time.monotonic() - begin
        if directory is not None:
            directory = Path(directory)
            self.write_structural_evidence(directory)
            (directory / 'materialized.ttgir').write_text(materialized_ir)
            (directory / 'materialized-expectations.json').write_text(json.dumps(expected, indent=2))
        times['materialize'] = times['native_materialize'] + times['materialized_facts']
        begin = time.monotonic()
        if not self.original_pipeline and not getattr(self, 'late_pipeline', False) and \
                getattr(self, 'source_stage', 'ttir') == 'ttir':
            try:
                module = self.backend.make_layout_suffix(module, metadata, self.options)
            except RuntimeError as error:
                if str(error) != 'PassManager::run failed':
                    raise
                # The binding reports a failed MLIR pass (and emits the
                # reproducer to the worker log). Reject this materialization
                # so independent candidates can still complete verification.
                raise CandidateLoweringError(f'Candidate TTGIR suffix rejected by MLIR: {error}') from error
            module.context = self.context
        times['native_suffix'] = time.monotonic() - begin
        begin = time.monotonic()
        physical_normalization = None
        physical_normalization_ir = None
        if not self.original_pipeline:
            if not self.candidate_normalization_supported:
                raise ContractError('Candidate normalization requires the matching private native build')
            normalized, proof = self.hcu.layout.canonicalize_physical_encodings(module)
            normalized.context = self.context
            physical_normalization = json.loads(proof)
            if physical_normalization.get('changed'):
                physical_normalization_ir = module.str(), normalized.str()
            module = normalized
            if directory is not None:
                (directory / 'physical-encoding-proof.json').write_text(json.dumps(physical_normalization, indent=2))
                if physical_normalization_ir is not None:
                    (directory / 'physical-encoding-before.ttgir').write_text(physical_normalization_ir[0])
                    (directory / 'physical-encoding-after.ttgir').write_text(physical_normalization_ir[1])
            # Normalization verifies physical/coupled types and capabilities.
            # CSE changes only SSA identities and exact convert round trips;
            # its Native return contract verifies the cleaned module again.
            times['physical_canonicalization'] = time.monotonic() - begin
            cse_begin = time.monotonic()
            self.hcu.layout.cse_in_place(module)
            try:
                self.hcu.layout.finish_candidate(module)
            except ValueError as error:
                raise CandidateLoweringError(str(error)) from error
            self.backend._ttgir_metadata(module, metadata)
            times['normalization_cse'] = time.monotonic() - cse_begin
        # Original materialization is an already verified immutable clone.
        times['normalization_verify'] = time.monotonic() - begin
        begin = time.monotonic()
        lowered = facts(module, expected)
        certificate = asdict(audit_lowered_anchors(expected, lowered))
        if supply or getattr(self, 'deferred_shared_interfaces', False):
            expected_shared = supply['descriptors'] if supply else {
                origin: group['new_encoding'] for group in self.structural_proof['groups']
                for origin in group.get('origins', ())}
            if not expected_shared:
                raise CandidateLoweringError('Private allocation lacks a verifiable origin')
            shared = json.loads(self.hcu.layout.anchor_facts(module, (), tuple(expected_shared)))
            from .audit import check_shared_allocations
            try:
                check_shared_allocations(expected_shared, shared)
            except ContractError as error:
                raise CandidateLoweringError(str(error)) from error
            certificate['shared_allocations'] = expected_shared
            metadata['layout_shared_allocations'] = expected_shared
        if not self.original_pipeline:
            certificate['frozen_assignment'] = identity(specification)
            certificate['pipeline'] = pipeline_identity()
            if not certificate['decisions'] and not certificate.get('shared_allocations'):
                raise CandidateLoweringError('No execution anchor survived the complete layout plan')
        final_ir = module.str()
        if directory is not None:
            (directory / 'final.ttgir').write_text(final_ir)
            (directory / 'kernel-abi.json').write_text(json.dumps(lowered['arguments'], indent=2))
            (directory / 'lowered-certificate.json').write_text(json.dumps(certificate, indent=2))
        times['final_facts_audit'] = time.monotonic() - begin
        times['suffix'] = sum(times[k] for k in ('native_suffix','normalization_verify','final_facts_audit'))
        if require_survival and not certificate['passed']:
            error = CandidateLoweringError('Selected layout changed/disappeared in the suffix')
            error.survival_certificate = certificate
            raise error
        # Assert lowering uses source file/line in its runtime error message.
        # Keep full locations for these observable diagnostics; other native
        # debug locations/name prefixes are not codegen semantic decisions.
        location_sensitive = lowered.get('has_location_sensitive_op')
        if location_sensitive is None:
            location_sensitive = 'tt.assert' in final_ir or 'cf.assert' in final_ir
        names = re.findall(r'tt\.func\s+(?:public\s+)?@([a-zA-Z_][a-zA-Z0-9_]*)', final_ir)
        if len(names) != 1: raise ContractError('Expected one final TTGIR entry symbol')
        return dict(module=module, metadata=metadata, materialized_ir=materialized_ir,
                    final_ir=final_ir, entry_symbol=names[0],
                    expectations=expected, certificate=certificate,
                    arguments=lowered['arguments'], times=times,
                    physical_normalization=physical_normalization,
                    physical_normalization_ir=physical_normalization_ir,
                    semantic_ir=final_ir if location_sensitive else module.str_nodebug(),
                    semantic_ir_representation='native-full-ir-with-observable-locations.v1'
                        if location_sensitive else 'native-op-print-without-debug-locations.v1')

    def lower_ttgir(self, specification, artifact_root, *, require_survival=True):
        return self.lower(specification, artifact_root, require_survival=require_survival, stage='ttgir')

    def lower(self, specification, artifact_root, *, require_survival=True, stage='isa', prepared_verification=None):
        if stage not in ('ttgir', 'isa'): raise ContractError('Unknown lowering stage')
        if specification.get('module_fingerprint') != self.catalog['module_fingerprint']:
            raise ContractError('The plan belongs to another immutable planning snapshot')
        variant = identity(('hcu-variant.v1', self.compilation_identity, specification))
        directory = Path(artifact_root) / variant
        if not directory.exists() and prepared_verification is not None:
            self._restore_verified(specification,directory,variant,prepared_verification)
        continuing = directory.exists()
        if continuing:
            cached = self._cached_variant(directory, variant, require_survival, stage)
            if cached is not None: return cached
        from .stage_cache import StageCache
        cache = getattr(self, 'stage_cache', None) or StageCache()
        self.stage_cache = cache
        result = []
        def compute():
            previous = cache.peek('variant-isa', {'compilation_identity':self.compilation_identity,'variant_id':variant}) if stage=='ttgir' else None
            if previous is not None:
                begin=time.monotonic()
                manifest=json.loads(previous['variant-manifest.json'])
                if manifest.get('variant_id')!=variant or manifest.get('compilation_identity')!=self.compilation_identity or manifest.get('status')!='complete':
                    raise ContractError('Foreign ISA-to-TTGIR cache entry')
                for name,digest in manifest['files'].items():
                    if name not in previous or hashlib.sha256(previous[name]).hexdigest()!=digest:
                        raise ContractError('ISA-to-TTGIR cache content changed')
                directory.mkdir(parents=True,exist_ok=True)
                for name,data in previous.items():
                    if name not in ('variant-manifest.json','kernel.llir','kernel.amdgcn','compiler-metadata.json','lowering-times.json'):
                        (directory/name).write_bytes(data)
                metadata=json.loads(previous['compiler-metadata.json'])
                certificate=json.loads(previous['lowered-certificate.json'])
                if require_survival and not certificate.get('passed'):raise CandidateLoweringError('Cached layout did not survive')
                artifact=self._seal_variant(directory,variant,metadata,certificate,{'cache_restore':time.monotonic()-begin},'ttgir')
                artifact=LoweredVariant(artifact.id,artifact.directory,artifact.metadata,artifact.certificate,True,'ttgir')
            else:
                artifact = self._compile_variant(specification, directory, variant, require_survival, stage)
            result.append(artifact)
            # The cache's own manifest is separate from the variant manifest.
            return {('variant-manifest.json' if f.name == 'manifest.json' else f.name): f.read_bytes()
                    for f in directory.iterdir() if f.is_file() and f.name not in ('failure.json',)}
        files, hit = cache.resolve('variant-' + stage, {'compilation_identity': self.compilation_identity,
                                                       'variant_id': variant}, compute)
        if not hit: return result[0]
        directory.mkdir(parents=True, exist_ok=True)
        # Publish the manifest last. Never overwrite a different completed set.
        for name, data in files.items():
            if name == 'variant-manifest.json': continue
            destination = directory / name
            if destination.exists() and destination.read_bytes() != data and not (continuing and name in ('compiler-metadata.json', 'lowering-times.json')):
                raise ContractError('Shared artifact conflicts with an existing run: ' + name)
            destination.write_bytes(data)
        temporary = directory / 'manifest.json.tmp'
        temporary.write_bytes(files['variant-manifest.json']); temporary.replace(directory / 'manifest.json')
        return self._cached_variant(directory, variant, require_survival, stage)

    def _stage(self, name, source, metadata, compute):
        return cached_codegen_stage(self.stage_cache, self.codegen_identity,
                                    name, source, metadata, compute)

    def _restore_verified(self,specification,directory,variant,receipt):
        """Continue the exact final TTGIR already checked during discovery."""
        from .verified_candidates import MaterializationIndex
        from .serde import restore_canonical
        from .stage_cache import read_stable,sha
        from .domains import _typed_plan
        if receipt['compilation_identity']!=self.compilation_identity or receipt['plan_id']!=_typed_plan(self,specification).id:
            raise ContractError('Verified continuation belongs to another compiler snapshot')
        MaterializationIndex().find_or_add(receipt['plan_id'],receipt)
        proof=json.loads(read_stable(receipt['final_verification']))
        context=restore_canonical(proof['context'])
        if context['codegen_identity']!=self.codegen_identity:
            raise ContractError('Verified continuation codegen context changed')
        materialized=read_stable(receipt['materialized_ttgir'])
        if sha(materialized)!=receipt['materialized_sha256']:
            raise ContractError('Verified materialization changed')
        begin=time.monotonic();directory.mkdir(parents=True)
        metadata=dict(context['metadata'],hash=variant,layout_plan_id=variant,
            layout_search_source_sha256=self.source_identity)
        payload={'plan.json':json.dumps(specification),'planning.ttgir':self.planning.str(),
            'materialized.ttgir':materialized.decode(),
            'materialized-expectations.json':json.dumps(proof['expectations']),
            'final.ttgir':read_stable(receipt['canonical_ttgir']).decode(),
            'kernel-abi.json':json.dumps(context['arguments'])}
        for name,text in payload.items():(directory/name).write_text(text)
        self.write_structural_evidence(directory)
        names=re.findall(r'tt\.func\s+(?:public\s+)?@([a-zA-Z_][a-zA-Z0-9_]*)',payload['final.ttgir'])
        if len(names)!=1:raise ContractError('Expected one verified TTGIR entry symbol')
        metadata['name']=names[0]
        self._seal_variant(directory,variant,metadata,proof['physical_survival'],
            {'verified_continuation':time.monotonic()-begin},'ttgir')

    def _seal_variant(self, directory, variant, metadata, certificate, times, stage):
        return seal_variant_artifact(directory,variant,metadata,certificate,times,stage,
            compilation_identity=self.compilation_identity,source_identity=self.source_identity,
            structural_mode=getattr(self,'structural_mode','identity'),
            source_stage=getattr(self,'source_stage','ttir'),
            cache_events=list(self.stage_cache.events[-3:]))

    def _compile_variant(self, specification, directory, variant, require_survival, requested_stage):
        times = {}; stage = 'materialize'; begin = time.monotonic()
        try:
            if directory.exists():
                prepared = self._cached_variant(directory, variant, require_survival, 'ttgir')
                if prepared is None: raise ContractError('Variant is not ready for ISA continuation')
                metadata, certificate = dict(prepared.metadata), prepared.certificate
                times = json.loads((directory / 'lowering-times.json').read_text())
                module = self.ir.parse_mlir_module(str(directory / 'final.ttgir'), self.context)
                module.context = self.context
                if not module.verify(): raise CandidateLoweringError('Cached final TTGIR is invalid')
            else:
                directory.mkdir(parents=True)
                (directory / 'plan.json').write_text(json.dumps(specification, indent=2))
                (directory / 'planning.ttgir').write_text(self.planning.str())
                metadata = deepcopy(getattr(self, 'initial_metadata', self.options.__dict__))
                metadata.update(hash=variant, triton_version=self.triton_version,
                                target={'backend': 'hip', 'arch': 'gfx936', 'warp_size': 64},
                                layout_plan_id=variant, layout_search_source_sha256=self.source_identity)
                prepared = self.prepare_selected_ir(specification, metadata,
                    directory=directory, require_survival=require_survival)
                module, certificate = prepared['module'], prepared['certificate']
                times.update(prepared['times'])
            if requested_stage == 'ttgir':
                names = re.findall(r'tt\.func\s+(?:public\s+)?@([a-zA-Z_][a-zA-Z0-9_]*)', module.str())
                if len(names) != 1: raise ContractError('Expected one actual TTGIR entry symbol')
                metadata['name'] = names[0]
                return self._seal_variant(directory, variant, metadata, certificate, times, 'ttgir')
            stage = 'llvm'; begin = time.monotonic()
            llvm = self._stage('llvm', (directory / 'final.ttgir').read_text(), metadata,
                               lambda: self.backend.make_llir(module, metadata, self.options, _layout_candidate=True))
            (directory / 'kernel.llir').write_text(llvm)
            times[stage] = time.monotonic() - begin
            stage = 'amdgcn'; begin = time.monotonic()
            assembly = self._stage('amdgcn', llvm, metadata,
                                   lambda: self.backend.make_amdgcn(llvm, metadata, self.options))
            (directory / 'kernel.amdgcn').write_text(assembly)
            times[stage] = time.monotonic() - begin
            return self._seal_variant(directory, variant, metadata, certificate, times, 'isa')
        except Exception as error:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'failure.json').write_text(json.dumps({'stage': stage,
                'error_type': type(error).__name__, 'reason': str(error), 'times': times}, indent=2))
            raise

    def finalize_binary(self,lowered:LoweredVariant):
        return finalize_variant_binary(lowered,backend=self.backend,options=self.options,
            cache=getattr(self,'stage_cache',None))

def verified_binary_path(directory,variant_id):
    directory=Path(directory);destination=directory/'kernel.hsaco'
    manifest = directory / 'binary-manifest.json'
    if not manifest.is_file():
        return None
    if not destination.is_file():
        raise ContractError('Published binary is missing')
    record=json.loads(manifest.read_text())
    if destination.stat().st_size==0 or record.get('variant_id')!=variant_id or record.get('sha256')!=_file_identity(destination):
        raise ContractError('Binary changed or belongs to another variant')
    return destination


def finalize_variant_binary(lowered,*,backend=None,options=None,cache=None):
    """One cached-binary check and linker path for all compiler entry points."""
    import fcntl
    directory = lowered.directory
    cached = verified_binary_path(directory, lowered.id)
    if cached is not None:
        return cached
    with (directory.parent / (directory.name + '.binary.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = verified_binary_path(directory, lowered.id)
        if cached is not None:
            return cached
        return _link_variant_binary(lowered, backend, options, cache)


def _link_variant_binary(lowered, backend, options, cache):
    directory = lowered.directory
    destination = directory/'kernel.hsaco'
    binary_manifest = directory/'binary-manifest.json'
    if backend is None:
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        backend=HIPBackend(GPUTarget('hip','gfx936',64))
        options=backend.parse_options(dict(lowered.metadata))
    assembly = (directory / 'kernel.amdgcn').read_text()
    metadata = dict(lowered.metadata)
    from .stage_cache import StageCache
    cache = cache or StageCache()
    compiler_identity = json.loads((directory / 'manifest.json').read_text()).get('compilation_identity')
    if not compiler_identity: raise ContractError('Binary cache requires a compiler identity')
    def build_binary():
        value = backend.make_hsaco(assembly, metadata, options)
        if not value: raise CandidateLoweringError('The selected HSACO is empty')
        return {'binary': value}
    files, cache_hit = cache.resolve('hsaco', {'compilation_identity': compiler_identity,
        'assembly_sha256': hashlib.sha256(assembly.encode()).hexdigest(),
        'options': options.__dict__}, build_binary)
    binary = files['binary']
    temporary = directory / 'kernel.hsaco.tmp'; temporary.write_bytes(binary); temporary.replace(destination)
    record = {'variant_id': lowered.id, 'sha256': _file_identity(destination), 'gpu_execution': False,
              'hsaco_stage_cache_hit': cache_hit}
    temporary = directory / 'binary-manifest.json.tmp'; temporary.write_text(json.dumps(record, indent=2))
    temporary.replace(binary_manifest)
    return destination

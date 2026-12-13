"""Explicit source-based HCU operator preparation and selected-only JIT replay."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import inspect
from pathlib import Path
import textwrap
import threading
import time
from . import _require_enabled
from .contracts import ContractError, ControlBinding, TensorSpec, UnsupportedScope
from .frontend import DescriptorSpec, official_specialization, resolve_official_kernel
from .host import binding_snapshot, dtype_name
from .jit_capture import JITHostExtractor
from .search import COMPILE_MODES, OperatorSearch, WinnerBundle
from .selection import Choice
from .budget import check_deadline
from .outcome import record_selection, record_benchmark, terminal_report


class StorageBindings:
    """Invocation-local bijection between captured storage names and live handles."""

    __slots__ = ('_by_name', '_by_handle')

    def __init__(self):
        self._by_name = {}
        self._by_handle = {}

    def bind(self, name, handle, path):
        existing = self._by_name.get(name)
        if existing == handle:
            return
        if existing is not None or handle in self._by_handle:
            raise ContractError('Prepared storage alias relationship changed at ' + path)
        self._by_name[name] = handle
        self._by_handle[handle] = name


def validate_metadata(expected, actual, storages, *, path='entry', expected_device=None):
    """Metadata/pointer facts only; never .item(), tensor equality or a GPU op."""
    if isinstance(expected, TensorSpec):
        if expected_device is not None:
            device = getattr(actual, 'device', None)
            if getattr(device, 'type', None) != 'cuda' or getattr(device, 'index', None) != expected_device:
                raise ContractError('Prepared input/temporary is not on the current HCU device at ' + path)
        try:
            shape = tuple(actual.shape); strides = tuple(actual.stride())
            dtype = dtype_name(actual.dtype)
            offset = actual.storage_offset()
            actual_storage = actual.untyped_storage()
            storage = getattr(actual_storage, '_cdata', None)
            if storage is None:
                storage = actual_storage.data_ptr()
                if not storage: raise UnsupportedScope('Zero-byte storage alias identity needs a real storage handle')
            pointer = actual.data_ptr()
        except (AttributeError, TypeError) as error:
            raise ContractError('A real strided tensor is required at ' + path) from error
        if (shape, strides, dtype, offset) != (expected.shape, expected.strides, dtype_name(expected.dtype), expected.offset):
            raise ContractError('Prepared tensor metadata changed at ' + path)
        if pointer % expected.alignment:
            raise ContractError('Prepared pointer alignment no longer holds at ' + path)
        storages.bind(expected.storage, storage, path)
        return
    if isinstance(expected, DescriptorSpec):
        validate_metadata(expected.base, actual.base, storages, path=path + '.base', expected_device=expected_device)
        if (tuple(actual.shape), tuple(actual.strides), tuple(actual.block_shape), actual.padding) != (
                expected.shape, expected.strides, expected.block_shape, expected.padding):
            raise ContractError('Prepared descriptor metadata changed at ' + path)
        return
    if isinstance(expected, ControlBinding): expected = expected.value
    if type(expected) in (tuple, list):
        if type(actual) is not type(expected) or len(expected) != len(actual):
            raise ContractError('Prepared container structure changed at ' + path)
        for index, (left, right) in enumerate(zip(expected, actual)):
            validate_metadata(left, right, storages, path=path + ':' + str(index), expected_device=expected_device)
        return
    if type(expected) is dict:
        if type(actual) is not dict or set(expected) != set(actual):
            raise ContractError('Prepared mapping keys changed at ' + path)
        for key, value in expected.items(): validate_metadata(value, actual[key], storages, path=path + ':' + str(key), expected_device=expected_device)
        return
    if binding_snapshot(expected) != binding_snapshot(actual):
        raise ContractError('Prepared scalar/source argument changed at ' + path)


def check_source_guards(extraction, *, source_cache=None):
    for kind, owner, name, expected in extraction.guards:
        if kind == 'mapping':
            if name not in owner or binding_snapshot(owner[name]) != expected:
                raise ContractError('Operator global/source binding changed: ' + str(name))
        elif kind == 'cell':
            if binding_snapshot(owner.cell_contents) != expected:
                raise ContractError('Operator captured metadata changed: ' + str(name))
        elif kind == 'function-source':
            if source_cache is not None:
                from .stage_cache import token
                filename = inspect.getsourcefile(owner)
                generation = token(Path(filename).resolve()) if filename and Path(filename).is_file() else None
                previous = source_cache.get(id(owner))
                if previous is not None:
                    if previous[0] is not owner.__code__:
                        raise ContractError('Operator/helper code changed since preparation')
                    if generation is not None and previous[1] == generation:
                        continue
            if textwrap.dedent(inspect.getsource(owner)) != expected:
                raise ContractError('Operator/helper source changed since preparation')
            if source_cache is not None:
                source_cache[id(owner)] = owner.__code__, generation
        elif kind == 'jit-source':
            if owner.src != expected: raise ContractError('JIT source changed since operator preparation')
        else:
            raise ContractError('Unrecognized prepared source guard')
    # Same JIT device-source global guard as normal JIT, but preflight every
    # callee before any operator kernel executes (not halfway through the region).
    for function in {id(fn):fn for fn in extraction.jit_functions}.values():
        if function.used_global_vals:
            from triton.runtime.jit import _check_global_values
            _check_global_values(function.used_global_vals)



class PreparedInvocation:
    def __init__(self, prepared, kernels, abis, storages, *, device=None):
        self.prepared = prepared; self.kernels = kernels; self.abis = abis
        self.position = 0; self.storages = storages; self.device = device
        self.controls = {control.name: control for control in prepared.extraction.graph.controls}
        self.tensors = {tensor.name: tensor for tensor in prepared.extraction.graph.tensors}
        from .runtime import ArgumentBinder
        self.binders = getattr(prepared, '_argument_binders', None)
        if self.binders is None:
            self.binders = {call.id:ArgumentBinder(abis[call.id], function.signature.parameters)
                for call, function in zip(prepared.extraction.graph.calls, prepared.extraction.jit_functions)}
        self.checked_specializations = {}

    def run_jit(self, function, args, grid, warmup, kwargs):
        if warmup:
            raise UnsupportedScope('Warmup/autotuning inside a committed operator is not a kernel occurrence')
        calls = self.prepared.extraction.graph.calls
        if self.position >= len(calls): raise ContractError('Unexpected extra kernel occurrence; no automatic replay')
        expected_function = self.prepared.extraction.jit_functions[self.position]
        if function is not expected_function:
            raise ContractError('The real kernel callee differs from the captured source occurrence')
        call = calls[self.position]
        export = self.prepared.extraction.exports[self.position]
        kernel = self.kernels[call.id]
        names = function.signature.parameters
        expected_jit = getattr(export, 'jit_identity', None)
        bind_official = expected_jit is not None or kernel is None
        if bind_official:
            from triton.runtime._layout_region import outside_layout_region
            # Use the real JIT binder (including pre-run hooks) once. The
            # original launcher, if used, must see precisely these arguments.
            with outside_layout_region():
                bound = function._bind_launch(args, dict(kwargs), warmup=False)
                if bound is None:
                    raise ContractError('Official JIT did not produce a compiled kernel')
                official, values, specialization, stream = bound
                official = resolve_official_kernel(official)
            if expected_jit is not None:
                key = id(official)
                if key not in self.checked_specializations:
                    self.checked_specializations[key] = official, official_specialization(official)[0]
                if self.checked_specializations[key][1] != expected_jit:
                    raise ContractError('Official JIT specialization changed; prepare a new operator')
        else:
            # Metadata-only extraction can bind a selected native ABI without JIT.
            kernel_keywords = {key: value for key, value in kwargs.items() if key in names}
            binding = function.signature.bind(*args, **kernel_keywords); binding.apply_defaults()
            values = dict(binding.arguments)
        options = {key: value for key, value in kwargs.items() if key not in names}
        original_options = self.prepared.extraction.sources[call.id].options
        for key, value in options.items():
            if key not in original_options or binding_snapshot(value) != binding_snapshot(original_options[key]):
                raise ContractError('Frozen non-search launch option changed: ' + key)
        if callable(grid):
            if bind_official:
                with outside_layout_region():
                    grid = grid(values)
            else:
                grid = grid(values)
        grid = tuple(grid)
        actual_grid = grid + (1,) * (3 - len(grid))
        if actual_grid != call.grid: raise ContractError('Actual launch grid differs from the prepared metadata graph')
        artifact = self.prepared.bundle.artifacts[call.id]
        abi = self.abis[call.id]
        binder = self.binders[call.id]
        descriptor_expansions = {}
        # Actual compiler/launcher descriptor codec, never a callee-name table.
        # Scalar/pointer-only calls stay independent of descriptor driver imports.
        if binder.structured_names:
            from triton.tools.tensor_descriptor import TensorDescriptor
            from triton.backends.hcu.driver import make_tensordesc_arg
            metadata = artifact.metadata.get('tensordesc_meta') or []
            descriptor_index = 0
            for name, value in values.items():
                if isinstance(value, TensorDescriptor):
                    meta = metadata[descriptor_index] if metadata else None
                    descriptor_index += 1
                    descriptor_expansions[name] = lambda argument, meta=meta: make_tensordesc_arg(
                        argument, (artifact.metadata['num_warps'],), meta)
        native = binder.bind(values, expansions=descriptor_expansions)
        for argument in call.arguments:
            actual = native[argument.index]
            if argument.tensor is not None:
                validate_metadata(self.tensors[argument.tensor], actual, self.storages, path=call.id + ':arg' + str(argument.index), expected_device=self.device)
            elif argument.scalar is not None:
                expected = self.controls[argument.scalar].value
                if type(actual) is not type(expected) or actual != expected:
                    raise ContractError('Actual scalar/descriptor ABI value differs from prepared graph')
            elif actual is not None and actual != 0:
                raise ContractError('Expected a null native pointer')
        # Increment the ledger before launch: an actual GPU failure must not
        # trigger a candidate/baseline retry after observable writes occurred.
        self.position += 1
        if kernel is None:
            with outside_layout_region():
                return function._launch_bound(official, grid, values, specialization, stream)
        kernel[call.grid](*native)
        return kernel


@dataclass
class PreparedOperator:
    function: object
    input_specs: dict
    extraction: object
    bundle: object

    def __post_init__(self):
        self._lock = threading.Lock(); self._loaded = {}
        self._signature = inspect.signature(self.function)
        self._signature_state = self._current_signature_state()
        self._source_guard_cache = {}
        self._argument_binders = None
        self._benchmark_session = None
        self.benchmark_report_path = None
        self._allow_load_fallback = True
        from triton._C.libtriton import get_cache_invalidating_env_vars
        self._environment = dict(get_cache_invalidating_env_vars())

    def _current_signature_state(self):
        return (getattr(self.function, '__code__', None),
                binding_snapshot(getattr(self.function, '__defaults__', None)),
                binding_snapshot(getattr(self.function, '__kwdefaults__', None)),
                getattr(self.function, '__signature__', None))

    def _load(self, *, fallback=True):
        from triton.runtime.driver import driver
        from .runtime import load_selected_variant, exported_variant_abi
        from triton.runtime.autotuner import OutOfResources
        target = driver.active.get_current_target()
        if (target.backend, target.arch, target.warp_size) != ('hip', 'gfx936', 64):
            raise UnsupportedScope('Prepared layout operator supports gfx936/Wave64 only')
        device = driver.active.get_current_device()
        with self._lock:
            if device not in self._loaded:
                def load():
                    unique={};kernels={};abis={}
                    exports={call.id:export for call,export in zip(self.extraction.graph.calls,self.extraction.exports)}
                    for call,artifact in self.bundle.artifacts.items():
                        official=self.extraction.sources[call].ttir.parent/'official'
                        if artifact.directory.resolve()==official.resolve():
                            # The original JIT owns its launcher, including constexprs
                            # and descriptor codecs. Never rebuild it from an IR ABI.
                            kernels[call]=None;abis[call]=exports[call].public_abi
                            continue
                        if artifact.id not in unique:
                            unique[artifact.id]=load_selected_variant(artifact.directory)
                        kernels[call]=unique[artifact.id]
                        abis[call]=exported_variant_abi(artifact.directory)
                    return kernels,abis
                try:kernels,abis=load()
                except (RuntimeError,OutOfResources) as error:
                    if not fallback or self.bundle.choice.status.startswith('fallback'):raise
                    from .artifacts import official_bundle
                    fallback=official_bundle(self.extraction.graph,self.extraction.sources,self.bundle.report_path,
                        status='fallback_load',reason='Selected product cannot load before execution: '+str(error))
                    if fallback is None:raise
                    import json
                    from .recording import write_record
                    report = json.loads(fallback.report_path.read_text())
                    record_selection(report, fallback)
                    write_record(fallback.report_path, report)
                    self.bundle=fallback
                    kernels,abis=load()
                self._loaded[device] = kernels, abis
                from .runtime import ArgumentBinder
                self._argument_binders = {call.id:ArgumentBinder(abis[call.id], function.signature.parameters)
                    for call,function in zip(self.extraction.graph.calls,self.extraction.jit_functions)}
        return self._loaded[device]

    def rebenchmark(self, benchmark):
        """Remeasure this in-memory pair without compiling or running the model again."""
        _require_enabled()
        session = self._benchmark_session
        if session is None:
            raise ContractError('No in-memory benchmark pair is available')
        return session.select(benchmark, repeat=True)

    def release_benchmark(self):
        """Release the private fixture and graphs without invalidating deployment.

        Idempotent. All wrappers derived from the same benchmark pair lose
        rebenchmark support, but keep their own previously selected winner.
        A release waits for any concurrent rebenchmark of that pair to finish.
        """
        session = self._benchmark_session
        if session is not None:
            session.close()
            self._benchmark_session = None

    def candidate(self, plan_id):
        """Build a callable for an all-candidates plan; never select or launch it here."""
        _require_enabled()
        if plan_id not in self.bundle.candidate_binaries:
            raise ContractError('No finalized all-candidates plan: ' + str(plan_id))
        artifacts = self.bundle.candidate_artifacts[plan_id]
        binaries = {artifact.id: self.bundle.candidate_binaries[plan_id][call]
                    for call, artifact in artifacts.items()}
        choice = Choice(plan_id, 'test_candidate', 'Explicit exhaustive test plan')
        bundle = WinnerBundle(self.bundle.graph_id, choice, artifacts, self.bundle.report_path, binaries)
        candidate = PreparedOperator(self.function, self.input_specs, self.extraction, bundle)
        candidate._allow_load_fallback = False
        return candidate

    def __call__(self, *args, **kwargs):
        _require_enabled()
        from triton.runtime._layout_region import active_layout_region
        from triton._C.libtriton import get_cache_invalidating_env_vars
        if active_layout_region.get() is not None: raise UnsupportedScope('Nested prepared operator invocation is not supported')
        from .outcome import dispatch_mode
        if dispatch_mode(self.bundle.choice) == 'original_host':
            return self.function(*args,**kwargs)
        if dict(get_cache_invalidating_env_vars()) != self._environment:
            raise ContractError('Cache-invalidating compilation environment changed; prepare a new operator')
        check_source_guards(self.extraction, source_cache=self._source_guard_cache)
        state = self._current_signature_state()
        if state != self._signature_state:
            self._signature = inspect.signature(self.function)
            self._signature_state = state
        binding = self._signature.bind(*args, **kwargs); binding.apply_defaults()
        from triton.runtime.driver import driver
        target = driver.active.get_current_target()
        if (target.backend, target.arch, target.warp_size) != ('hip', 'gfx936', 64):
            raise UnsupportedScope('Prepared layout operator supports gfx936/Wave64 only')
        device = driver.active.get_current_device()
        storages = StorageBindings()
        for name, expected in self.input_specs.items():
            validate_metadata(expected, binding.arguments[name], storages, path='entry:' + name, expected_device=device)
        kernels, abis = (self._load() if self._allow_load_fallback else self._load(fallback=False))
        invocation = PreparedInvocation(self, kernels, abis, storages, device=device)
        token = active_layout_region.set(invocation)
        try:
            result = self.function(*args, **kwargs)
            if invocation.position != len(self.extraction.graph.calls):
                raise ContractError('Actual source did not execute every committed kernel occurrence; no automatic retry')
            return result
        finally:
            active_layout_region.reset(token)


def prepare_operator(function, input_specs, directory, *, limits=None, model=None,
                     prefix_certificate=None, compile_mode='cost-model', benchmark=None,
                     benchmark_fixture=None):
    """Prepare a whole operator without trial launches on production inputs.

    The default cost-model mode needs an explicit BenchmarkConfig and isolated
    BenchmarkFixture. Without both it retains the unexecuted ordinary host. The
    old exhaustive compilation path still captures its caller-provided inputs
    once and exports every executable plan for independent testing.
    """
    with terminal_report(Path(directory) / 'search/report.json') as report:
        return _prepare_operator(function, input_specs, directory, report, limits=limits, model=model,
                                 prefix_certificate=prefix_certificate, compile_mode=compile_mode,
                                 benchmark=benchmark, benchmark_fixture=benchmark_fixture)


def _prepare_operator(function, input_specs, directory, report, *, limits, model, prefix_certificate,
                      compile_mode, benchmark, benchmark_fixture):
    _require_enabled()
    from .candidates import CandidateLimits
    from .artifacts import official_bundle
    from .benchmark import BenchmarkConfig, BenchmarkFixture, BenchmarkSession, NumericalError, fixture_snapshot
    from .benchmark_state import AdapterError

    if compile_mode not in COMPILE_MODES: raise ContractError('Unknown compile mode: '+str(compile_mode))
    benchmark_mode = compile_mode == 'cost-model'
    if benchmark is not None and not isinstance(benchmark, BenchmarkConfig):
        raise TypeError('benchmark must be a BenchmarkConfig')
    if benchmark_fixture is not None and not isinstance(benchmark_fixture, BenchmarkFixture):
        raise TypeError('benchmark_fixture must be a BenchmarkFixture')
    limits = limits or CandidateLimits()
    deadline = time.monotonic() + limits.wall_time_seconds
    directory = Path(directory).resolve()
    if directory.exists() and any(directory.iterdir()): raise ContractError('Prepared operator needs a fresh directory')
    directory.mkdir(parents=True, exist_ok=True)
    signature = inspect.signature(function)
    bound = signature.bind(**input_specs); bound.apply_defaults()
    snapshot = None
    actual = dict(bound.arguments)

    def skip(bundle, reason):
        if benchmark_mode:
            report['benchmark'] = {'status':'skipped','reason':str(reason),'winner':'main',
                                   'validation':'not_run','config':asdict(benchmark) if benchmark else None}
        return bundle

    def retain_host(error):
        bundle = ordinary_host_bundle(directory/'search/report.json', error, report)
        return PreparedOperator(function,{},None,skip(bundle,error))

    if benchmark_mode:
        if benchmark is None or benchmark_fixture is None:
            return retain_host(UnsupportedScope('Cost-model trials require explicit benchmark counts and an isolated fixture'))
        fixture_bound = signature.bind(**benchmark_fixture.inputs); fixture_bound.apply_defaults()
        actual = dict(fixture_bound.arguments)
        try:
            snapshot = fixture_snapshot(benchmark_fixture, actual, dict(bound.arguments))
        except (AdapterError, ContractError) as error:
            return retain_host(error)

    extractor = JITHostExtractor(directory / 'frontend', deadline=deadline)
    capture_error = None
    try:
        try:
            extraction = extractor.extract(function, actual)
        except Exception as error:
            if not extractor.original_completed: raise
            capture_error = error
        if snapshot is not None:
            try:
                snapshot.reference()
            except NumericalError as error:
                capture_error = error
    finally:
        if snapshot is not None: snapshot.restore()
    if capture_error is not None:
        return retain_host(capture_error)

    if snapshot is not None and any(value.untyped_storage()._cdata not in snapshot.storages
                                    for value in extractor.registry.objects):
        return retain_host(UnsupportedScope('Declare every captured device allocation in the isolated fixture'))
    if not benchmark_mode: check_deadline(deadline)
    elif time.monotonic() >= deadline:
        return retain_host(TimeoutError('Search budget expired after ordinary JIT capture'))
    bundle = _search_captured_operator(extraction,directory/'search',report,limits=limits,model=model,
        prefix_certificate=prefix_certificate,compile_mode=compile_mode,deadline=deadline)
    if not benchmark_mode:
        check_deadline(deadline)
        return PreparedOperator(function, extractor.input_specs, extraction, bundle)
    if bundle.choice.status in ('fallback_baseline_unjudged', 'fallback_baseline_incomplete'):
        from .warp_trials import measure_ordinary_warps
        reference = PreparedOperator(function, extractor.input_specs, extraction, bundle)
        prepared, result = measure_ordinary_warps(reference, extractor.compiled_kernels, snapshot,
                                                  benchmark_fixture, benchmark, deadline)
        record_benchmark(report, prepared.bundle, result)
        prepared.benchmark_report_path = prepared.bundle.report_path
        return prepared
    if bundle.choice.status != 'selected':
        return PreparedOperator(function, extractor.input_specs, extraction, skip(bundle,bundle.choice.reason))

    reference = official_bundle(extraction.graph, extraction.sources, bundle.report_path,
        status='benchmark_reference',reason='Ordinary JIT reference',existing_binary=True)
    if reference is None: raise ContractError('Verified ordinary JIT product was lost before measurement')
    from .artifacts import executable_observations
    report['executable_observations'] = {'official': executable_observations(reference),
                                         'model': executable_observations(bundle)}
    original = PreparedOperator(function, extractor.input_specs, extraction, reference)
    contender = PreparedOperator(function, extractor.input_specs, extraction, bundle)
    prepared, result = BenchmarkSession(original, contender, snapshot, benchmark_fixture).measure(benchmark)
    record_benchmark(report, prepared.bundle, result)
    prepared.benchmark_report_path = prepared.bundle.report_path
    return prepared


def ordinary_host_bundle(path, error, report):
    choice = Choice('ordinary_jit', 'fallback_host_scope', str(error))
    report.update(schema='hcu-operator-search.v3', origin='ordinary_host',
                  optimization_error={'type': type(error).__name__, 'reason': str(error)})
    return record_selection(report, WinnerBundle(None, choice, {}, path, {}))


def search_captured_operator(extraction,directory,*,limits=None,model=None,prefix_certificate=None,
                            compile_mode='cost-model',deadline=None):
    """Standalone captured-host search used by numerical evaluation."""
    with terminal_report(Path(directory) / 'report.json') as report:
        return _search_captured_operator(extraction, directory, report, limits=limits, model=model,
                                         prefix_certificate=prefix_certificate, compile_mode=compile_mode,
                                         deadline=deadline)


def _search_captured_operator(extraction, directory, report, *, limits, model, prefix_certificate,
                              compile_mode, deadline):
    _require_enabled()
    directory=Path(directory)
    if getattr(extraction,'unmodeled_host_ops',()):
        from .artifacts import official_bundle
        bundle=official_bundle(extraction.graph,extraction.sources,directory/'report.json',
            status='fallback_host_scope',reason='Ordinary host retained for '+', '.join(extraction.unmodeled_host_ops),
            deadline=deadline,existing_binary=compile_mode=='cost-model')
        if bundle is None:raise ContractError('The successful official capture has no retained product')
        report['graph_id'] = bundle.graph_id
    else:
        bundle = OperatorSearch(limits=limits,model=model,compile_mode=compile_mode).compile(
            extraction.graph, extraction.sources, directory, report, origin='compiler_region',
            prefix_certificate=prefix_certificate, deadline=deadline)
    return record_selection(report, bundle)

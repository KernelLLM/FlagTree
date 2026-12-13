"""Explicit HCU graph trials, independent of candidate construction and scoring."""
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from itertools import chain
import json
import logging
import math
import os
from statistics import median, quantiles
from threading import Lock

from .benchmark_state import AdapterError, NumericalError, StorageSnapshot, require_disjoint_storages, tensors
from .contracts import ContractError
from .outcome import publish_benchmark


@dataclass(frozen=True)
class BenchmarkConfig:
    """Warmups per same-layout block and total samples per side (not cache keys)."""
    warmup_runs: int
    sample_runs: int

    def __post_init__(self):
        for name, count in asdict(self).items():
            if type(count) is not int or count <= 0:
                raise ValueError(f'{name} must be a positive integer')


@dataclass(frozen=True)
class BenchmarkFixture:
    """Caller-owned, isolated arguments, output views and writable scratch.

    The host may only mutate the declared fixture storage, not closure, global,
    RNG or external state. Views may alias inside the fixture, but must not
    share storage with production arguments.
    """
    inputs: dict
    outputs: dict
    writable: dict | None = None
    tolerances: dict | None = None


def fixture_snapshot(fixture, bound_fixture, production):
    from .frontend import TensorRegistry
    from .operator import StorageBindings, validate_metadata
    from triton.runtime.driver import driver

    # Require the same specialization facts, and no overlap with live buffers.
    device = driver.active.get_current_device()
    private_registry, live_registry = TensorRegistry(), TensorRegistry()
    validate_metadata(private_registry.convert(bound_fixture), production, StorageBindings(), expected_device=device)
    # The existing guard accepts stronger alignment. The benchmark needs the
    # same alignment-based JIT specialization, so check the reverse as well.
    validate_metadata(live_registry.convert(production), bound_fixture, StorageBindings(), expected_device=device)
    extra = (tensor for _, tensor in tensors((fixture.outputs, fixture.writable)))
    require_disjoint_storages(chain(private_registry.objects, extra), live_registry.objects,
                              purpose='Benchmark fixture')
    return StorageSnapshot(bound_fixture, fixture.outputs, fixture.writable, compact=True)


def same_executables(graph, baseline, contender):
    """Use the small, already sealed manifests, not reads/hashes of HSACO/ISA."""
    from .compiler import executable_identity

    def key(artifact):
        path = artifact.directory
        binary = json.loads((path / 'binary-manifest.json').read_text())
        if binary['variant_id'] != artifact.id:
            return None
        files = json.loads((path / 'manifest.json').read_text())['files']
        if not binary['sha256'] or not files['kernel-abi.json']:
            return None
        return executable_identity(binary['sha256'], files['kernel-abi.json'], artifact.metadata)

    keys = {}
    try:
        # Both bundles bind this very graph (same ordered calls, grid and args).
        if baseline.graph_id != graph.id or contender.graph_id != graph.id:
            return False
        for call in graph.calls:
            left, right = baseline.artifacts[call.id], contender.artifacts[call.id]
            if left.directory == right.directory and left.id == right.id:
                continue
            for artifact in (left, right):
                if artifact.directory not in keys:
                    keys[artifact.directory] = key(artifact)
            if not keys[left.directory] or keys[left.directory] != keys[right.directory]:
                return False
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return True


_MODEL_WIN_RATIO = Decimal('0.98')
_PROTOCOL = 'hcu-isolated-layout-blocks.v1'
_MAX_PAIRS = 4


def _clears_margin(main, model):
    return Decimal(str(model)) < Decimal(str(main)) * _MODEL_WIN_RATIO


def decide(samples_main, samples_model):
    if not samples_main or not samples_model or any(
        not math.isfinite(sample) or sample <= 0 for sample in (*samples_main, *samples_model)
    ):
        raise ValueError('Graph samples must be finite positive device times')
    main, model = median(samples_main), median(samples_model)
    wins = _clears_margin(main, model)
    return wins, {'median_us': {'main': main, 'model': model},
                  'measured_fastest': 'model' if model < main else 'main',
                  'improvement_fraction': (main - model) / main}


def replay_graph(invoke, snapshot, stream, *, keepalive=()):
    from ..module_lifetime import capture_graph
    snapshot.restore()
    stream.synchronize()
    return capture_graph(invoke, stream=stream, keepalive=keepalive)


def measure_graphs(graphs, restore, config):
    """Legacy timing for offline evaluation; not used for automatic layout selection."""
    import torch
    sides = tuple(graphs)
    for i in range(config.warmup_runs):
        for side in (sides if i % 2 == 0 else reversed(sides)):
            restore()
            graphs[side].replay()
    torch.cuda.current_stream().synchronize()
    samples = {side: [] for side in sides}
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    guard = getattr(torch.cuda, '_sleep', None)
    for i in range(config.sample_runs):
        for side in (sides if i % 2 == 0 else reversed(sides)):
            restore()
            # As in evaluate_operator, leave time to enqueue the full event /
            # replay / event sequence before GPU timing begins (short kernels).
            if guard is not None:
                guard(2_000_000)
            begin.record()
            graphs[side].replay()
            end.record()
            end.synchronize()
            samples[side].append(begin.elapsed_time(end) * 1000)
    return samples



def _external_event_recorder():
    """PyTorch on ROCm rejects Event(external=True), but DTK HIP supports the node."""
    import ctypes
    from ..driver import _get_path_to_hip_runtime_dylib

    try:
        # Use the active backend runtime, not a second HIP installation. The
        # event and stream handles were created by Torch in that same runtime.
        lib = ctypes.CDLL(_get_path_to_hip_runtime_dylib(), mode=os.RTLD_NOLOAD | ctypes.RTLD_LOCAL)
        record = lib.hipEventRecordWithFlags
    except (OSError, AttributeError) as error:
        raise ContractError('Graph timing needs HIP external event record support') from error
    record.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint)
    record.restype = ctypes.c_int

    def stamp(event, stream):
        # hipEventRecordExternal records a real replay-time event node, rather
        # than making the event just an edge between streams during capture.
        status = record(event.cuda_event, stream.cuda_stream, 0x01)
        if status != 0:
            raise ContractError(f'HIP external event capture failed (status {status})')

    return stamp


class _TimedGraph:
    """One complete invocation and its device events submitted in one replay."""

    def __init__(self, invoke, snapshot, stream, stamp):
        import torch

        self.stream = stream
        self.begin, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        # Materialize lazy handles before capture. Reverse their order so that
        # untouched pre-capture timestamps cannot look like a valid sample.
        self.end.record(stream)
        self.begin.record(stream)

        def timed_invoke():
            stamp(self.begin, stream)
            invoke()
            stamp(self.end, stream)

        self.graph = replay_graph(timed_invoke, snapshot, stream, keepalive=(self.begin, self.end))

    def replay(self):
        self.graph.replay()

    def elapsed_us(self):
        # Called only after stream completion (including the record nodes).
        elapsed = self.begin.elapsed_time(self.end) * 1000
        if not math.isfinite(elapsed) or elapsed <= 0:
            raise ContractError('Graph event timestamps must be finite and positive')
        return elapsed

    def sample(self):
        self.replay()
        self.stream.synchronize()
        return self.elapsed_us()

    def reset(self):
        # Keep the events and selected HIP modules alive until graph teardown.
        self.graph.reset()


def _measure_interleaved(graphs, restore, config, *, deadline=None):
    """Rotate the first graph between blocks, with equal sample counts per side."""
    from .budget import check_deadline
    sides = tuple(graphs)
    samples = {side: [] for side in sides}
    blocks = []
    pairs = min(_MAX_PAIRS, config.sample_runs)
    size, remainder = divmod(config.sample_runs, pairs)
    for pair in range(pairs):
        count = size + (pair < remainder)
        offset = pair % len(sides)
        order = sides[offset:] + sides[:offset]
        for side in order:
            if deadline is not None:
                check_deadline(deadline)
            graph = graphs[side]
            # Repeat even between two blocks on the same side. All blocks have
            # the same start contract, including the first block on a remeasure.
            for _ in range(config.warmup_runs):
                restore()
                graph.replay()
            start = len(samples[side])
            for _ in range(count):
                restore()
                samples[side].append(graph.sample())
            blocks.append({'pair': pair, 'side': side, 'sample_start': start,
                           'sample_count': count, 'median_us': median(samples[side][start:])})
    return samples, blocks


def _measure_isolated_pair(graphs, restore, config):
    return _measure_interleaved(graphs, restore, config)


def _decide_isolated_pair(samples, blocks):
    # Compare the P50 of all samples on each side. Keep the block and
    # percentile evidence for diagnosis, not as additional selection gates.
    point_win, stats = decide(samples['main'], samples['model'])
    pairs = {}
    for block in blocks:
        pairs.setdefault(block['pair'], {})[block['side']] = block['median_us']
    center = {}
    for side, times in samples.items():
        deciles = quantiles(times, n=10, method='inclusive') if len(times) > 1 else times
        center[side] = {'p10_us': deciles[0], 'p90_us': deciles[-1]}
    block_wins = all(_clears_margin(pair['main'], pair['model']) for pair in pairs.values())
    separated = _clears_margin(center['main']['p10_us'], center['model']['p90_us'])
    stats['stability'] = {'paired_blocks': len(pairs), 'all_block_pairs_clear_margin': block_wins,
                          'central_80_percent': center, 'central_bands_clear_margin': separated}
    if not point_win:
        return 'main', 'model_not_more_than_2_percent_faster', stats
    return 'model', 'model_more_than_2_percent_faster', stats


class BenchmarkSession:
    """Shared, independently closeable ownership of a verified benchmark pair."""

    def __init__(self, reference, contender, snapshot, fixture):
        self.reference = reference
        self.contender = contender
        self.snapshot = snapshot
        self.tolerances = fixture.tolerances if fixture is not None else None
        self.graphs = self.stream = None
        self.lock = Lock()
        self.closed = False
        self.identical = same_executables(reference.extraction.graph, reference.bundle, contender.bundle)

    def close(self):
        with self.lock:
            self._close_locked()

    def _close_locked(self):
        if self.closed:
            return
        # Keep the fixture and both kernel sets alive until no graph can use
        # them. In particular, release the graphs before the candidate kernels.
        if self.stream is not None:
            self.stream.synchronize()
        if self.graphs is not None:
            for graph in self.graphs.values():
                graph.reset()
        self.closed = True
        self.graphs = self.stream = self.snapshot = self.tolerances = None
        self.reference = self.contender = None

    def _capture(self, result):
        self.reference._load(fallback=False)
        self.contender._load(fallback=False)
        self.graphs = {}
        stamp = _external_event_recorder()
        for name, prepared in (('main', self.reference), ('model', self.contender)):
            graph = _TimedGraph(lambda: prepared(**self.snapshot.inputs), self.snapshot, self.stream, stamp)
            self.graphs[name] = graph
            self.snapshot.restore()
            if name == 'model': result['model_replay_attempted'] = True
            graph.replay()
            self.stream.synchronize()
            try:
                if name == 'main':
                    self.snapshot.reference()
                else:
                    self.snapshot.compare(tolerances=self.tolerances)
            except NumericalError as error:
                raise NumericalError(f'{name} replay: {error}') from error
            graph.elapsed_us()  # Fail closed if this runtime did not stamp the replay.

    def _trial(self, config, result):
        import torch
        from .operator import check_source_guards

        check_source_guards(self.reference.extraction)
        current = torch.cuda.current_stream()
        if self.stream is None:
            self.stream = torch.cuda.Stream()
        if self.stream.device != current.device:
            raise ContractError('Remeasurement requires the original HCU device')
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            try:
                if self.graphs is None:
                    self._capture(result)
                result['validation'] = 'passed'
                result['model_replay_attempted'] = True
                samples, blocks = _measure_isolated_pair(self.graphs, self.snapshot.replay_restorer(), config)
                # Reset only writable envelopes. Keep protected-byte validation
                # after timing, including the mask/stride holes in those spans.
                self.snapshot.unchanged()
                winner, reason, stats = _decide_isolated_pair(samples, blocks)
                result.update(samples_us=samples, blocks=blocks, **stats)
                result.update(status='measured', winner=winner, reason=reason)
            finally:
                try:
                    self.snapshot.restore()
                finally:
                    self.stream.synchronize()

    def select(self, config, *, repeat=False):
        prepared, result = self.measure(config)
        publish_benchmark(prepared, result, repeat=repeat)
        return prepared

    def measure(self, config):
        if not isinstance(config, BenchmarkConfig):
            raise TypeError('benchmark must be a BenchmarkConfig')
        from triton.runtime.errors import OutOfResources
        from .operator import PreparedOperator

        with self.lock:
            if self.closed:
                raise ContractError('Benchmark resources have been released')
            result = {'schema': 'hcu-layout-benchmark.v2', 'protocol': _PROTOCOL, 'config': asdict(config),
                      'timing': 'hip_graph_external_events', 'warmup_scope': 'per_block',
                      'decision_policy': 'p50_only', 'threshold_fraction': .02,
                      'winner': 'main', 'validation': 'not_run',
                      'main_plan_id': self.reference.bundle.choice.plan_id,
                      'model_plan_id': self.contender.bundle.choice.plan_id}
            if self.identical:
                result.update(status='skipped', reason='identical_executables')
            else:
                try:
                    self._trial(config, result)
                except (AssertionError, RuntimeError, OutOfResources, OSError, ValueError) as error:
                    # Only the isolated fixture has been used. Never retry a
                    # production launch, and never time a load-time fallback.
                    mismatch = isinstance(error, NumericalError)
                    result.update(status='output_mismatch' if mismatch else 'unavailable', winner='main',
                                  reason=str(error), error_type=type(error).__name__)
                    if mismatch:
                        result['validation'] = 'failed'
                    logging.getLogger(__name__).warning('HCU layout %s; using main: %s', result['status'], error)
            chosen = self.contender if result['winner'] == 'model' else self.reference
            bundle = chosen.bundle
            if result['winner'] == 'main':
                bundle = replace(bundle, choice=replace(bundle.choice, status='selected_main', reason=result['reason']))
            # The deployed result owns only the chosen, already-loaded kernels
            # (if any), not the per-side wrapper identities or their fixture.
            prepared = PreparedOperator(chosen.function, chosen.input_specs, chosen.extraction, bundle)
            if result['winner'] == 'model':
                prepared._loaded.update(chosen._loaded)
                prepared._argument_binders = chosen._argument_binders
            if result['status'] == 'measured':
                prepared._benchmark_session = self
            else:
                self._close_locked()
            return prepared, result

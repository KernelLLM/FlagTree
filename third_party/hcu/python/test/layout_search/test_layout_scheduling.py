"""Cold search scheduling must not affect which assignments reach selection."""
from concurrent.futures import Future
from contextlib import ExitStack
import importlib
from types import SimpleNamespace

import pytest

from _support import PACKAGE_NAME, load_package

load_package()
capacity = importlib.import_module(PACKAGE_NAME + '.parallelism')
workers = importlib.import_module(PACKAGE_NAME + '.persistent_workers')
queue = importlib.import_module(PACKAGE_NAME + '.verification_queue')
discovery = importlib.import_module(PACKAGE_NAME + '.discovery_records')
model = importlib.import_module(PACKAGE_NAME + '.model_adapter')
candidates = importlib.import_module(PACKAGE_NAME + '.candidates')


@pytest.mark.parametrize('limit,cores', [('max 100000', 16), ('450000 100000', 4),
                                         ('50000 100000', 1), ('3200000 100000', 16)])
def test_worker_limits_obey_affinity_and_quota(monkeypatch, limit, cores):
    monkeypatch.setattr(capacity.os, 'sched_getaffinity', lambda _: set(range(16)))
    monkeypatch.setattr(capacity.Path, 'read_text', lambda _: limit)
    assert capacity.cpu_budget() == cores
    assert capacity.verification_jobs() == max(1, cores // 2)
    assert capacity.scoring_jobs() == cores


def test_scorer_explicit_bounds():
    assert model.OperatorModelAdapter(model_jobs=capacity.MAX_SCORING_JOBS).model_jobs == capacity.MAX_SCORING_JOBS
    for jobs in (0, True, capacity.MAX_SCORING_JOBS + 1):
        with pytest.raises(model.ContractError):
            model.OperatorModelAdapter(model_jobs=jobs)


def test_prewarm_failure_and_oneshot_do_not_leak(monkeypatch, tmp_path):
    closed = []
    def fail(self, deadline):
        raise OSError('cannot create worker')
    monkeypatch.setattr(workers.NativeWorkerPool, 'start', fail)
    monkeypatch.setattr(workers.WorkerSlot, 'close', lambda self: closed.append(self))
    with ExitStack() as stack:
        monkeypatch.setenv('HCU_LAYOUT_WORKER_MODE', 'oneshot')
        assert workers.prewarm(stack, tmp_path, 4, 123) is None
        assert not closed
        monkeypatch.setenv('HCU_LAYOUT_WORKER_MODE', 'persistent')
        assert workers.prewarm(stack, tmp_path, 4, 123) is None
        assert len(closed) == 4
    assert len(closed) == 4


@pytest.mark.parametrize('jobs,count', [(2, 0), (2, 1), (4, 7), (8, 37), (3, 128)])
def test_rolling_batches_advance_in_original_order(jobs, count):
    issued = []
    def submit(batch):
        ready = Future()
        assert len(batch) <= 4
        issued.append((batch, ready))
        return ready
    variants = {i: str(i) for i in range(count)}
    stream = queue.VerificationQueue(variants, jobs, submit)
    assert len(issued) <= jobs
    result = []
    while len(result) < count:
        # Finish in reverse dispatch order. Only the first batch can advance
        # the trial stream, even when every later receipt is available.
        for batch, future in reversed(issued):
            if not future.done():
                future.set_result(tuple(batch.values()))
        batch, values = next(iter(stream))
        issued.pop(0)
        assert len(issued) <= jobs
        assert tuple(batch.values()) == values
        result.extend(batch.items())
    assert result == list(variants.items())
    assert list(stream) == []


def test_incomplete_topology_is_retained_in_order():
    from collections import Counter
    stats = Counter()
    shared = SimpleNamespace(stats={})
    report = dict(native_discovery_responses=[], diagnostics=[], discovery_complete=True,
                  native_verification_complete=True, final_layout_verification_complete=True)
    contexts = []
    for wave in (4, 1, 8):
        record = discovery.TopologyResult()
        record.contexts.append((None, SimpleNamespace(shared=shared), wave))
        record.diagnostics.append(wave)
        record.stats['reused_closures'] += wave
        record.discovery_complete = wave != 1
        record.commit(report, stats, contexts)
    assert not report['discovery_complete']
    assert [item[-1] for item in contexts] == report['diagnostics'] == [4, 1, 8]
    assert shared.stats is stats and stats['reused_closures'] == 13


def test_topology_seeds_belong_to_their_planning_or_interface_snapshot():
    seed = discovery.TopologySeed(8, planning=('e',), interfaces=('l',))
    assert seed.requests(False, 'identity') == ('e',)
    assert seed.requests(True, 'identity') == ('l',)
    assert seed.requests(True, 'shared-bank-phase@op1') == ('l',)
    assert seed.requests(False, 'scalar-views') == ()


def test_shared_descriptor_consumers_cannot_run_ahead_of_factory():
    pool = object.__new__(candidates.CandidateCollection)
    pool.workers = SimpleNamespace(worker_mode='persistent', worker_count=4)
    pool.graph = SimpleNamespace(calls=[1])
    ctx = SimpleNamespace(sparse_verification=True, verification_supported=True,
                          structural_mode='shared-interfaces')
    assert pool._independent(ctx)
    pool.graph.calls.append(2)
    assert not pool._independent(ctx)
    ctx.structural_mode = 'shared-interfaces@op9'
    assert not pool._independent(ctx)
    pool.graph.calls.pop()
    assert not pool._independent(ctx)
    ctx.structural_mode = 'shared-bank-phase@op9'
    assert pool._independent(ctx)
    pool.workers.worker_mode = 'oneshot'
    assert not pool._independent(ctx)


def test_cancelled_queue_entries_release_workspace_reservations(tmp_path, monkeypatch):
    import threading
    import time
    started, release = threading.Event(), threading.Event()
    def execute(request, task):
        started.set()
        assert release.wait(5)
        return task
    with candidates.CandidateWorkers(time.monotonic() + 30, tmp_path, worker_count=1) as pool:
        monkeypatch.setattr(pool, '_execute', execute)
        first = pool.submit({})
        assert started.wait(5)
        second = pool.submit({})
        assert pool.in_flight == 2 and second.cancel()
        assert pool.in_flight == 1
        release.set()
        assert first.result().name == 'task-000001'
        assert not pool.in_flight


def test_small_snapshots_do_not_clone_a_compiler_for_every_plan():
    def submit(batch):
        future = Future()
        future.set_result(list(batch))
        return future
    for size, widths in ((1, [1]), (4, [4]), (5, [3, 2]), (8, [4, 4]),
                         (9, [3, 3, 3]), (10, [4, 3, 3]), (17, [4, 4, 3, 3, 3])):
        stream = queue.VerificationQueue(dict.fromkeys(range(size)), 8, submit)
        assert [len(row) for _, row in stream] == widths
    with pytest.raises(ValueError):
        queue.VerificationQueue({0: None}, 0, submit)

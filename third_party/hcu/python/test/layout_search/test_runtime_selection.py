import json
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from triton.backends.hcu.layout_search import BenchmarkConfig, prepare_operator
from triton.backends.hcu.layout_search import benchmark as b
from triton.backends.hcu.layout_search import operator
from triton.backends.hcu.layout_search.contracts import ContractError
from triton.backends.hcu.layout_search.selection import Choice
from triton.backends.hcu.layout_search.search import WinnerBundle


@pytest.mark.parametrize('counts', [(0, 2), (1, 0), (1, -1), (True, 1), (2, 2.)])
def test_counts_are_explicit_positive_integers(counts):
    with pytest.raises(ValueError, match='positive integer'):
        BenchmarkConfig(*counts)


@pytest.mark.parametrize('main,model,winner', [(100, 98, False), (100, 97.99, True),
                                               (100, 102, False), (.1, .098, False)])
def test_strict_median_threshold(main, model, winner):
    result, stats = b.decide([main / 2, main, main * 2], [model, model, model * 3])
    assert winner == result
    assert stats['median_us'] == {'main': main, 'model': model}


@pytest.mark.parametrize('bad', [[], [0], [-1], [float('nan')], [float('inf')]])
def test_invalid_samples_do_not_select(bad):
    with pytest.raises(ValueError, match='positive'):
        b.decide([1.], bad)


def test_fast_identity_requires_launch_contract_without_reading_payloads(tmp_path):
    def artifact(name, metadata, *, binary='identical', abi='abi'):
        path = tmp_path / name
        path.mkdir()
        (path / 'binary-manifest.json').write_text(json.dumps({'variant_id': name, 'sha256': binary}))
        (path / 'manifest.json').write_text(json.dumps({'files': {'kernel-abi.json': abi}}))
        return SimpleNamespace(directory=path, id=name, metadata={**metadata, 'hash': name})

    graph = SimpleNamespace(id='same', calls=[SimpleNamespace(id='a'), SimpleNamespace(id='b')])
    def bundle(a, second=None):
        return SimpleNamespace(graph_id='same', artifacts={'a': a, 'b': second or a})
    main = artifact('main', {'num_warps': 4})
    candidate = artifact('candidate', {'num_warps': 4})
    different_code = artifact('different_code', {'num_warps': 4}, binary='another')
    different_abi = artifact('different_abi', {'num_warps': 4}, abi='another')
    different_launch = artifact('different_launch', {'num_warps': 8})
    assert b.same_executables(graph, bundle(main), bundle(candidate))
    for different in (different_code, different_abi, different_launch):
        assert not b.same_executables(graph, bundle(main), bundle(candidate, different))
    assert not b.same_executables(graph, bundle(main), SimpleNamespace(graph_id='different'))


def paired_session(tmp_path, *, identical=False):
    report = tmp_path / 'report.json'
    report.write_text(json.dumps({'model_selection': {'plan_id': 'layout', 'layouts': {'a': 'record'}}}))
    extracted = SimpleNamespace(graph=None)
    def side(plan):
        bundle = WinnerBundle(None, Choice(plan, 'selected', plan), {}, report, {})
        return operator.PreparedOperator(lambda: 'ordinary winner', {}, extracted, bundle)
    with patch.object(b, 'same_executables', return_value=identical):
        return b.BenchmarkSession(side('main'), side('layout'), None, None), report


def test_output_mismatch_warns_and_keeps_model_record(tmp_path, caplog):
    session, report = paired_session(tmp_path)
    with patch.object(session, '_trial', side_effect=b.NumericalError('named out: differs')):
        prepared = session.select(BenchmarkConfig(1, 2))
    assert 'named out: differs' in caplog.text
    assert prepared.bundle.choice.plan_id == 'main'
    record = json.loads(report.read_text())
    assert record['model_selection']['plan_id'] == 'layout'
    assert record['benchmark']['status'] == 'output_mismatch'
    assert record['benchmark']['validation'] == 'failed'
    assert not record['operator_timings_used']
    assert session.closed and prepared._benchmark_session is None


def test_identical_bypasses_graphs_and_retains_no_benchmark_pair(tmp_path):
    session, report = paired_session(tmp_path, identical=True)
    with patch.object(session, '_trial') as trial:
        one = session.select(BenchmarkConfig(4, 8))
        before = report.read_bytes()
        with pytest.raises(ContractError, match='No in-memory benchmark pair'):
            one.rebenchmark(BenchmarkConfig(1, 2))
        trial.assert_not_called()
    assert one.bundle.choice.plan_id == 'main'
    assert session.closed and one._benchmark_session is None
    assert before == report.read_bytes()


def test_missing_isolated_fixture_never_enters_jit_or_changes_inputs(tmp_path):
    host = Mock(side_effect=AssertionError('must not execute'))
    with patch.object(operator, 'JITHostExtractor') as extractor:
        result = prepare_operator(host, {}, tmp_path, benchmark=BenchmarkConfig(1, 2))
    extractor.assert_not_called()
    host.assert_not_called()
    record = json.loads(result.bundle.report_path.read_text())
    assert record['benchmark']['status'] == 'skipped'
    assert 'isolated fixture' in record['benchmark']['reason']


def test_replay_counts_and_alternating_order_reset_outside_events():
    import torch

    trace = []
    class Event:
        def __init__(self, *, enable_timing):
            self.label = 'begin' if not trace.count('new') else 'end'
            trace.append('new')
        def record(self):
            trace.append(self.label)
        def synchronize(self):
            trace.append('sync')
        def elapsed_time(self, end):
            return .01

    cuda = SimpleNamespace(Event=Event, current_stream=lambda: SimpleNamespace(synchronize=lambda: None))
    graphs = {name: SimpleNamespace(replay=lambda name=name: trace.append(name)) for name in ('main', 'model')}
    with patch.object(torch, 'cuda', cuda):
        samples = b.measure_graphs(graphs, lambda: trace.append('reset'), BenchmarkConfig(1, 2))
    assert samples == {'main': [10., 10.], 'model': [10., 10.]}
    assert trace[:4] == ['reset', 'main', 'reset', 'model']
    assert trace[6:] == sum((['reset', 'begin', side, 'end', 'sync'] for side in ('main','model','model','main')), [])


def test_device_replay_copies_share_one_budget_and_fall_back_after_oom():
    import torch
    from triton.backends.hcu.layout_search import benchmark_state

    device = torch.device('cuda:0')
    target = SimpleNamespace(device=device)
    originals = [torch.full((size,), i, dtype=torch.uint8) for i, size in enumerate((6, 6, 4, 1))]
    copies = tuple((target, value) for value in originals)
    shadow = torch.empty(10, dtype=torch.uint8)
    with patch.object(torch.cuda, 'mem_get_info', return_value=(160, 256)) as probe, \
         patch.object(torch, 'empty', return_value=shadow) as allocate:
        staged = benchmark_state._stage_replay_copies(copies)
    probe.assert_called_once_with(device)
    allocate.assert_called_once_with(10, dtype=torch.uint8, device=device)
    assert staged[0][1].data_ptr() == shadow.data_ptr()
    assert staged[2][1].data_ptr() == shadow.data_ptr() + 6
    assert staged[1][1] is originals[1] and staged[3][1] is originals[3]
    for (_, initial), original in zip(staged, originals):
        torch.testing.assert_close(initial, original)

    with patch.object(torch.cuda, 'mem_get_info', return_value=(160, 256)), \
         patch.object(torch, 'empty', side_effect=torch.cuda.OutOfMemoryError('device budget raced')):
        fallback = benchmark_state._stage_replay_copies(copies)
    assert all(initial is original for (_, initial), original in zip(fallback, originals))


@pytest.mark.parametrize('valid_timing', [True, False], ids=['p50_wins', 'invalid_keeps_main'])
def test_rebenchmark_uses_p50_without_mutating_previous_preparation(tmp_path, valid_timing):
    import torch

    session, report = paired_session(tmp_path)
    session.snapshot = Mock()
    session.stream = Mock(device='hcu-test')
    session.graphs = {'main': Mock(), 'model': Mock()}
    session.graphs['main'].sample.side_effect = [100., 100., 100.]
    session.graphs['model'].sample.side_effect = [98., 92., 99. if valid_timing else float('nan')]
    cuda = SimpleNamespace(current_stream=lambda: session.stream, stream=nullcontext)
    with patch.object(torch, 'cuda', cuda), patch.object(operator, 'check_source_guards'):
        first = session.select(BenchmarkConfig(1, 1))
        original_report = report.read_bytes()
        second = first.rebenchmark(BenchmarkConfig(1, 2))
    assert first.bundle.choice.plan_id == 'main'
    assert report.read_bytes() == original_report
    assert json.loads(original_report)['benchmark']['decision_policy'] == 'p50_only'
    repeat = json.loads(second.benchmark_report_path.read_text())
    assert repeat['benchmark']['decision_policy'] == 'p50_only'
    expected_plan = 'layout' if valid_timing else 'main'
    assert second.bundle.choice.plan_id == repeat['selection']['plan_id'] == expected_plan
    if valid_timing:
        assert repeat['benchmark']['status'] == 'measured'
        assert repeat['benchmark']['median_us'] == {'main': 100., 'model': 95.5}
        assert not repeat['benchmark']['stability']['all_block_pairs_clear_margin']
    else:
        assert repeat['benchmark']['status'] == 'unavailable'
        assert not repeat['operator_timings_used']
        assert session.closed and second._benchmark_session is None


def test_release_is_shared_idempotent_and_keeps_each_deployed_winner(tmp_path):
    class Resource:
        pass

    session, report = paired_session(tmp_path)
    session.snapshot = Resource()
    snapshot = weakref.ref(session.snapshot)
    model_kernel = Resource()
    session.contender._loaded[0] = dict(call0=model_kernel), {}
    session.reference._loaded[0] = dict(call0=Resource()), {}
    discarded_kernel = weakref.ref(session.reference._loaded[0][0]['call0'])
    trace = []
    session.stream = SimpleNamespace(synchronize=lambda: trace.append('sync'))
    session.graphs = {side: SimpleNamespace(reset=lambda side=side: trace.append(side))
                      for side in ('main', 'model')}

    def trial(config, result):
        result.update(status='measured', winner='model' if config.sample_runs == 2 else 'main', reason='test')

    with patch.object(session, '_trial', side_effect=trial):
        first = session.select(BenchmarkConfig(1, 1))
        second = first.rebenchmark(BenchmarkConfig(1, 2))
    second.release_benchmark()
    first.release_benchmark()
    assert trace == ['sync', 'main', 'model']
    assert session.closed and snapshot() is None and discarded_kernel() is None
    with pytest.raises(ContractError, match='No in-memory benchmark pair'):
        first.rebenchmark(BenchmarkConfig(1, 1))
    assert first() == 'ordinary winner'
    assert second.bundle.choice.plan_id == 'layout'
    assert second._loaded[0][0]['call0'] is model_kernel
    assert report.is_file() and second.benchmark_report_path.is_file()


def test_release_disables_rebenchmark_on_other_wrappers(tmp_path):
    session, _ = paired_session(tmp_path)
    def trial(config, result):
        result.update(status='measured', winner='main', reason='test')
    with patch.object(session, '_trial', side_effect=trial):
        first = session.select(BenchmarkConfig(1, 1))
        second = first.rebenchmark(BenchmarkConfig(1, 1))
    second.release_benchmark()
    with pytest.raises(ContractError, match='resources have been released'):
        first.rebenchmark(BenchmarkConfig(1, 1))
    assert first() == second() == 'ordinary winner'

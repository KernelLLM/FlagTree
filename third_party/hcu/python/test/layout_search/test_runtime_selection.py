import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from triton.backends.hcu.layout_search.benchmark import BenchmarkConfig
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


@pytest.mark.parametrize('value,adopt', [(9.79, True), (9.80, False), (9.81, False)])
def test_strict_two_percent_device_gate(value, adopt):
    assert b.decide([10.0] * 100, [value] * 100)[0] == adopt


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
        prepared, result = session.measure(BenchmarkConfig(1, 2))
    assert 'named out: differs' in caplog.text
    assert prepared.bundle.choice.plan_id == 'main'
    assert result['status'] == 'output_mismatch'
    assert result['validation'] == 'failed'
    assert session.closed


def test_identical_bypasses_graphs_and_retains_no_benchmark_pair(tmp_path):
    session, report = paired_session(tmp_path, identical=True)
    with patch.object(session, '_trial') as trial:
        one, result = session.measure(BenchmarkConfig(4, 8))
        trial.assert_not_called()
    assert one.bundle.choice.plan_id == 'main'
    assert result['status'] == 'skipped'
    assert session.closed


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

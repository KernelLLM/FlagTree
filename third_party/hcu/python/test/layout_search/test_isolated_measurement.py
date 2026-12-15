from types import SimpleNamespace
from unittest.mock import patch

import pytest
from triton.backends.hcu.layout_search import benchmark as b
from triton.backends.hcu.layout_search.contracts import ContractError


def test_isolated_blocks_rewarm_on_each_entry_and_use_exact_sample_count():
    trace = []

    class Graph:
        def __init__(self, side):
            self.side = side

        def replay(self):
            trace.append(('warmup', self.side))

        def sample(self):
            trace.append(('sample', self.side))
            return 20. if self.side == 'main' else 15.

    graphs = {side: Graph(side) for side in ('main', 'model')}
    samples, blocks = b._measure_isolated_pair(graphs, lambda: trace.append('reset'), b.BenchmarkConfig(2, 9))
    assert samples == {'main': [20.] * 9, 'model': [15.] * 9}
    assert [(a['pair'], a['side'], a['sample_start'], a['sample_count']) for a in blocks] == [
        (0, 'main', 0, 3), (0, 'model', 0, 3), (1, 'model', 3, 2), (1, 'main', 3, 2),
        (2, 'main', 5, 2), (2, 'model', 5, 2), (3, 'model', 7, 2), (3, 'main', 7, 2),
    ]
    assert trace == [event for block in blocks for kind, count in (('warmup', 2), ('sample', block['sample_count']))
                     for _ in range(count) for event in ('reset', (kind, block['side']))]


@pytest.mark.parametrize('main,model,winner,block_wins,bands_separated', [
    ([100., 100.], [97., 97.], 'model', True, True),
    ([100., 100.], [98., 98.], 'main', False, False),
    ([100., 100.], [99., 103.], 'main', False, False),
    ([100., 100.], [92., 99.], 'model', False, False),
    ([100., 200.], [94., 187.], 'model', True, False),
    ([100.], [90.], 'model', True, True),
])
def test_p50_only_selection_retains_stability_diagnostics(main, model, winner, block_wins, bands_separated):
    samples = {'main': main, 'model': model}
    blocks = [{'pair': i, 'side': side, 'median_us': t}
              for side, times in samples.items() for i, t in enumerate(times)]
    actual_winner, reason, evidence = b._decide_isolated_pair(samples, blocks)
    assert actual_winner == winner
    expected_reason = ('model_more_than_2_percent_faster' if winner == 'model'
                       else 'model_not_more_than_2_percent_faster')
    assert reason == expected_reason
    stability = evidence['stability']
    assert stability['paired_blocks'] == len(main)
    assert stability['all_block_pairs_clear_margin'] == block_wins
    assert stability['central_bands_clear_margin'] == bands_separated
    assert stability['central_80_percent'].keys() == samples.keys()


def test_p50_pools_samples_from_uneven_blocks():
    times = {'main': [100.] * 9, 'model': [90.] * 5 + [110.] * 4}
    graphs = {side: SimpleNamespace(replay=lambda: None, sample=iter(values).__next__)
              for side, values in times.items()}
    samples, blocks = b._measure_isolated_pair(graphs, lambda: None, b.BenchmarkConfig(1, 9))
    assert samples == times
    assert [(block['sample_count'], block['median_us']) for block in blocks if block['side'] == 'model'] == [
        (3, 90.), (2, 90.), (2, 110.), (2, 110.),
    ]
    winner, _, evidence = b._decide_isolated_pair(samples, blocks)
    # A median of the four model block medians would be 100 and would not win.
    assert evidence['median_us'] == {'main': 100., 'model': 90.}
    assert winner == 'model'


def test_timed_graph_embeds_events_and_only_reads_after_replay_completion():
    import torch

    trace = []
    labels = iter(('begin', 'end'))

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing
            self.label = next(labels)

        def record(self, stream):
            trace.append(('initialize', self.label))

        def elapsed_time(self, end):
            assert self.label == 'begin' and end.label == 'end'
            trace.append('read')
            return latency_ms

    def graph_capture(call, snapshot, stream, *, keepalive):
        assert tuple(e.label for e in keepalive) == ('begin', 'end')
        call()
        return SimpleNamespace(replay=lambda: trace.append('replay'), reset=lambda: trace.append('reset graph'))

    stream = SimpleNamespace(synchronize=lambda: trace.append('sync'))
    latency_ms = .001
    with patch.object(torch, 'cuda', SimpleNamespace(Event=Event)), patch.object(b, 'replay_graph', graph_capture):
        graph = b._TimedGraph(lambda: trace.append('operator'), None, stream,
                              lambda event, stream: trace.append(event.label))
        assert trace == [('initialize', 'end'), ('initialize', 'begin'), 'begin', 'operator', 'end']
        trace.clear()
        assert graph.sample() == 1.
        assert trace == ['replay', 'sync', 'read']
        latency_ms = 0
        with pytest.raises(ContractError, match='finite and positive'):
            graph.sample()
        graph.reset()
        assert trace[-1] == 'reset graph'

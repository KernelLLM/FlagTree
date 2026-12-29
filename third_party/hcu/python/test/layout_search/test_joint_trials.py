"""Complete-family admission and deterministic two-way launch controls."""
from importlib import import_module
from types import SimpleNamespace

import pytest

from _support import PACKAGE_NAME, load_package

load_package()
joint = import_module(PACKAGE_NAME + '.joint_trials')
worker = import_module(PACKAGE_NAME + '.model_worker')


def compatible_pair(waves=4, shape=(8, 256)):
    def role(index, waves, shape):
        return SimpleNamespace(waves=waves, mode='identity', direct=False, baseline=False,
                               rule='collective', goal='collective', interface_priority=(index, 0),
                               preference=lambda _: index, payload=[SimpleNamespace(site=SimpleNamespace(shape=shape))])
    edits = {f'L{i}': role(i, 4, (8, 256)) for i in range(3)}
    edits.update({f'R{i}': role(i, waves, shape) for i in range(4)})
    graph = SimpleNamespace(calls=[SimpleNamespace(id='a'), SimpleNamespace(id='b')], schedule=('a', 'b'))
    domain = SimpleNamespace(edits=edits, references={}, check=lambda: None)
    available = {'a': ('L2', 'L0', 'L1'), 'b': ('R3', 'R2', 'R1', 'R0')}
    return joint.JointTrials(domain, graph, available, {'a': 0, 'b': 1}, {}, ({('a', 'b')}, set(), set()))


def test_bidirectional_sweep_keeps_both_anchors():
    rows = set()
    compatible_pair()._wave_controls(rows)
    pairs = {tuple(key for _, key in pins) for pins in rows}
    assert pairs == {('L0', 'R0'), ('L1', 'R0'), ('L2', 'R0'), ('L0', 'R1'), ('L0', 'R2'), ('L0', 'R3')}
    for trial in (compatible_pair(waves=2), compatible_pair(shape=(4, 512))):
        rows = set()
        trial._wave_controls(rows)
        assert not rows


def test_whole_family_or_rollback():
    trial = compatible_pair()
    rows = set(range(997))
    assert not trial._family(rows, [997, 998, 999], 'large')
    assert rows == set(range(997))
    assert trial._family(rows, [997, 998], 'small')
    assert len(rows) + 1 == 1000


@pytest.mark.parametrize('total,counts', [(800, [800]), (801, [800, 1]), (871, [800, 71]), (1000, [800, 200])])
def test_bounded_scoring_is_one_domain(total, counts):
    data = [{'id': i} for i in range(total)]
    batches = []
    def group(items):
        return {item['id']: {'execution_status': 'completed'} for item in reversed(items)}
    rows = worker.score_in_batches(data, group, 800, batches.append)
    assert list(rows) == list(range(total))
    assert [row['count'] for row in batches] == counts
    assert batches[-1]['remaining'] == 0


def test_distinguish_consecutive_and_interleaved_write_read_paths():
    trial = compatible_pair()
    trial.chains = {('a', 'b', 'c'), ('a', 'b', 'd')}
    trial.order = trial.position = {name: index for index, name in enumerate('abcd')}
    trial.best.update(c=('C0', 'C1'), d=('D0', 'D1'))
    early = set(trial._paths(True))
    late = set(trial._paths(False))
    assert {pins[-1] for pins in early if len(pins) == 3} == {('c', 'C0'), ('c', 'C1')}
    assert {pins[-1] for pins in late if len(pins) == 3} == {('d', 'D0'), ('d', 'D1')}
    assert all(pins[:2] in early for pins in early | late)


def test_short_read_peers_match_packet_depth_without_cartesian_product():
    trial = compatible_pair(waves=2)
    trial.strong.clear()
    for site, keys in trial.keys.items():
        trial.calls[site].grid = (7, 1, 1)
        for key in keys:
            e = trial.edits[key]
            e.geometry = SimpleNamespace(matrices=(), reductions=(), protocols=())
            e.wave_size, e.scheduled, e.packet_local = 64, False, True
            site_info = SimpleNamespace(size=128 * e.waves, bits=16)
            e.payload = [SimpleNamespace(site=site_info, replicas=1, packet_span=32)]
    pairs = {tuple(k for _, k in pins) for pins in trial._packet_peers()}
    assert pairs == {('L0', 'R0'), ('L1', 'R0'), ('L2', 'R0'),
                     ('L0', 'R1'), ('L0', 'R2'), ('L0', 'R3')}
    trial.calls['b'].grid = (8, 1, 1)
    assert not list(trial._packet_peers())

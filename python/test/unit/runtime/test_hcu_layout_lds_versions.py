from importlib import import_module

import pytest


@pytest.fixture(scope="module")
def scoring():
    return import_module("triton.backends.hcu.layout_lds_versions")


def proof(*, qualified=True, edges=(1,), prices=(5.0, 8.0)):
    return dict(qualified=qualified, version_edges=edges, lds_score_ns=prices)


def test_exclusive_wave_layout_and_remote_counterexample(scoring):
    writers = {0: 1, 1: 2, 2: 3}
    readers = {0: 1, 1: 1, 2: 1, 3: 1}
    assert scoring.dependence(writers, readers) == dict(
        proved_same_wave=1, proved_other_wave=1, writer_replica_ambiguous=1,
        uncovered=1, reader_waves_with_proved_remote=1)


@pytest.mark.parametrize('alternative, conclusion', [
    (proof(prices=(5.0, 7.9)), None),
    (proof(qualified=False), 'explicit versioned LDS is not proved local to each wave'),
    (proof(edges=(2,)), 'explicit LDS version dependency shapes differ'),
    (proof(prices=(4.0, 8.1)), 'explicit LDS dose is incomplete or grows in a frozen endpoint'),
    (proof(prices=None), 'explicit LDS dose is incomplete or grows in a frozen endpoint'),
])
def test_compiler_guard_requires_matched_local_versions(scoring, alternative, conclusion):
    assert scoring.compare_local_versioned_lds(proof(), alternative) == conclusion

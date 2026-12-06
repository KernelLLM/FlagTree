import pytest


transport = pytest.importorskip("triton.backends.hcu.layout_transport_estimate")


def packet(read, *, cta_sync=True):
    return dict(
        vector_bits=32, logical_bank_rounds=1, physical_waves=4,
        repetitions=2, vector_groups=6, dependency_group=3, read=read,
        dependency_mode="cta-write-before-read" if cta_sync else "wave-write-before-read",
    )


def test_paired_lds_prices_each_repetition_and_synchronization():
    profile = dict(
        caps={"wave_size": 64},
        parameters={"shared_bandwidth": 1024., "barrier_latency": 7.},
        lds={
            ("read", 4, 1): {"issue_ns": 2., "completion_ns": 17.},
            ("write", 4, 1): {"issue_ns": 3., "completion_ns": 13.},
        },
    )
    route = dict(repetitions=2, cta_barriers=3)
    timed = transport.paired_lds([packet(False), packet(True)], route, profile, 4)
    assert timed == dict(issue_ns=30., dependency_ns=101., cta_barriers=3)
    wave = transport.paired_lds([packet(False, cta_sync=False), packet(True, cta_sync=False)],
                                dict(route, cta_barriers=0), profile, 4)
    assert wave["dependency_ns"] == timed["dependency_ns"] - 21.
    with pytest.raises(ValueError, match="unbound"):
        transport.paired_lds([packet(False), packet(True, cta_sync=False)], route, profile, 4)


def test_transport_admits_consistent_reduction_and_rejects_capacity_loss():
    scope = dict(cfg=[], structured_control=[], matrix={"dots": []})
    row = dict(transport_closure={"scoped_work": scope})
    before = dict(score_ns=[120., 188.], transport_issue_ns=[44., 55.],
                  ready_waves=8, issue_partitions=4, resident_ctas=2, replicated_matrix=False)
    after = dict(before, score_ns=[61., 99.], transport_issue_ns=[22., 33.])
    baseline = {"one residency": before}
    advantage, failure = transport.compare(row, row, baseline, {"one residency": after})
    assert advantage == pytest.approx(120 / 99)
    assert failure is None
    for change, reason in [
        (dict(after, ready_waves=4), "capacity"),
        (dict(after, score_ns=[61., 130.]), "envelope"),
        (dict(after, transport_issue_ns=[34., 45.]), "issue reduction"),
    ]:
        advantage, failure = transport.compare(row, row, baseline, {"one residency": change})
        assert advantage is None
        assert reason in failure

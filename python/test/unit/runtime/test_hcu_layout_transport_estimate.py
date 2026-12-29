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


def test_single_cta_uses_launch_capacity_without_register_scenarios(monkeypatch):
    profile = dict(caps={"compute_units": 64, "max_waves_per_cu": 32,
                         "shared_allocation_bytes_per_cta": 256, "shared_bytes_per_cu": 65536},
                   partitions=4)
    local = dict(available=True, allocated_bytes=65536)
    row = dict(key=(8, 0), resource_contract={"resources": {"lds_current": local}})

    def estimate(candidate, prices, issue_partitions, resident_ctas, grid_ctas, *, per_visit=False):
        assert not per_visit
        assert candidate is row and prices is profile
        assert (issue_partitions, resident_ctas, grid_ctas) == (4, 1, 1)
        return {"score_ns": [9., 10.]}

    monkeypatch.setattr(transport, "work_estimate", estimate)
    scores, details = transport.scenario_estimates(row, 64, profile)
    assert scores == details == {"single-cta-per-cu": dict(
        issue_partitions=4, ready_waves=8, resident_ctas=1, score_ns=[9., 10.])}

    local["allocated_bytes"] += 1
    with pytest.raises(ValueError, match="single-CTA launch capacity"):
        transport.scenario_estimates(row, 64, profile)


def test_transport_prices_actual_shared_symbolic_visits_without_absolute_guess():
    from triton.backends.hcu import layout_transport_estimate as transport

    tree = dict(kind="root", region_id="root", children=[dict(kind="loop", region_id="loop",
        trip_count=None, children=[dict(kind="sequence", region_id="active", children=[])])])
    mapping = dict(proved=True, source_sha256="src", context_sha256="ctx", source_tree=tree,
                   nonempty_regions=["base", "body"], private_attachments={},
                   region_map={"base": [{"token": "root", "multiplier": 1}],
                               "body": [{"token": "active", "multiplier": 1}]})
    closure = dict(scoped_work={"matrix": {"dots": []}})
    arms = [dict(visit_mapping=mapping | {"arm_id": arm}, transport_closure=closure,
                 transport_module_sha256=sha) for arm, sha in (("off", "a" * 64), ("opt", "b" * 64))]
    def quote(cost, issue):
        return {"device": dict(ready_waves=4, issue_partitions=4, resident_ctas=1, replicated_matrix=False,
                    regions={"base": {"score_ns": (10, 10), "transport_issue_ns": (0, 0)},
                             "body": {"score_ns": (cost, cost), "transport_issue_ns": (issue, issue)}})}
    report = {}
    speedup, rejection = transport.compare(*arms, quote(20, 10), quote(10, 3), evidence=report)
    assert rejection is None and speedup == pytest.approx(1.5)
    assert report["symbolic_visit_prices"]
    assert report["transport_module_sha256"] == ["a" * 64, "b" * 64]
    assert report["shared_visit_comparison"]["scenarios"]["device"]["minimum_delta_ns"] == 0.

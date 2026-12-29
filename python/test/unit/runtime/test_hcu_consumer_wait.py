"""Bound sensitivity scenarios. Never select from a traffic ceiling or a stall proxy alone."""
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.policy import decision
from triton.backends.hcu.layout_opt.scheduling.consumer_wait import (
    check_unknown_windows, first_use_wait, observe_windows, region_wait, service_witness)


def test_shared_deadlines_and_non_overlapping_chains():
    # Both loads are outstanding before either use, so one wait covers both.
    assert first_use_wait([(0, 2, 2., 10.), (1, 3, 3., 5.)]) == 7.
    # Distinct deadlines of the same consumer also take a maximum.
    assert first_use_wait([(0, 3, 2., 10.), (1, 3, 3., 12.)]) == 12.
    assert first_use_wait([(0, 1, 2., 10.), (1, 3, 3., 12.)]) == 22.
    assert first_use_wait([(0, 3, 2., 10.), (1, None, 15., 0.)]) == 0.
    assert first_use_wait([(0, 1, 2., 10.), (1, None, 15., 0.)]) == 10.


@pytest.mark.parametrize("events", [
    [(0, 0, 2., 10.)], [(1, None, 2., 1.)], [(1, 3, -1., 0.)],
    [(0, 3, 0., float("nan"))], [(0, 2, 1., 1.), (0, 1, 1., 1.)]])
def test_invalid_window(events):
    with pytest.raises(ValueError):
        first_use_wait(events)


def test_mask_and_shuffle_drain_are_separate_from_issue():
    prices = dict(global_latency=12., global_batch_interval=2.)
    w = dict(events=[(1, "load", 3, 4, True), (2, "dot", None, 0, False)], unresolved=[])
    assert region_wait(w, prices, 4, "nominal", [], 0, [3.]) == 7.
    assert region_wait(w, prices, 4, "masked-empty", [], 0, [3.]) == 0.
    w["events"] = [(0, "shuffle", 1, 0, False)]
    terms = [dict(operation=0, kind="warp-shuffle", bounds=[dict(issue_ns=5., dependency_ns=9.)])]
    assert region_wait(w, prices, 4, "nominal", terms, 0, []) == 4.
    assert region_wait(None, prices, 4, "nominal", terms, 0, []) is None


def test_first_consumer_and_cross_block_scope():
    def op(ids, value, block=1):
        return SimpleNamespace(get_num_operands=lambda: len(ids), get_num_results=lambda: 1,
                               get_operand=lambda j: SimpleNamespace(id=lambda: ids[j]),
                               get_result=lambda _: SimpleNamespace(id=lambda: value),
                               get_block=lambda: SimpleNamespace(id=lambda: block),
                               get_num_regions=lambda: 0, get_name=lambda: "tt.load")
    ops = [op([], 5), op([], 6), op([5], 7), op([5, 6], 8, 2)]
    reads = [dict(operation=i, kind="load", control_region="r", charged_wave_packets=4, has_ssa_mask=False)
             for i in range(2)]
    windows = observe_windows(ops, {str(i): "r" for i in range(4)}, reads, [], {"conversion_routes": []})
    assert windows["r"]["events"] == [(0, "load", 2, 4, False)]
    assert windows["r"]["unresolved"] == [("load", 4, False)]
    arm = dict(first_use_windows=windows)
    maps = [dict(region_map={"r": [dict(token="root", multiplier=1)]})] * 2
    check_unknown_windows([arm, arm], maps)
    with pytest.raises(ValueError, match="unpaired"):
        check_unknown_windows([arm, dict(first_use_windows={})], maps)


BASE = "slots-1-1-1/nominal/issue-ready/spill-none"
WAIT = BASE.replace("issue-ready", "first-use-issue-ready")
LIMIT = BASE.replace("nominal", "segment-upper")


def review(data):
    candidate = dict(num_warps=4, trial=2)
    entry = dict(candidate, control_sha256="c",
                 scenarios={k: dict(minimum_delta_ns=v[0], maximum_delta_ns=v[1]) for k, v in data.items()})
    report = dict(default_source_cost=dict(candidates=[entry]))
    check = SimpleNamespace(reason="unproved-strict-direction", direction="non-regressing")
    return decision._weak_service(report, {}, candidate, dict(source=decision.VISITS), check)


def test_authority_requires_same_nominal_gain_and_can_tolerate_ties():
    data = {BASE: [2., 2.], WAIT: [1., 2.], LIMIT: [0., 0.]}
    assert review(data)["nominal_first_use_pair"] == (BASE, WAIT)
    assert review(dict(data, **{WAIT: [0., 4.]})) is None
    assert review(dict(data, **{BASE: [0., 2.]})) is None
    assert review(dict(data, **{LIMIT: [-1., 0.]})) is None
    assert review({LIMIT: [1., 1.], BASE: [0., 0.]}) is None
    assert review({BASE: [2., 2.], WAIT.replace("1-1-1", "2-2-2"): [1., 2.], LIMIT: [0., 0.]}) is None
    assert service_witness({BASE: [0., 1.], WAIT: [0., 1.]}, {BASE: 1., WAIT: 1.}) == (BASE, WAIT)


@pytest.mark.parametrize("axis", ["spill-packed-plan", "spill-unpacked-plan", "masked-empty", "segment-upper"])
def test_stress_endpoints_only_veto(axis):
    original = "nominal" if "spill" not in axis else "spill-none"
    assert service_witness({s.replace(original, axis): [1., 1.] for s in (BASE, WAIT)}) is None

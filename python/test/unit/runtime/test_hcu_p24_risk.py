"""Bound counterexamples for the unified completion review."""
from copy import deepcopy
import pytest
from triton.backends.hcu.layout_opt.core.cost import RESOURCE_ADMISSION_SOURCE
from triton.backends.hcu.layout_opt.policy.completion_review import (
    ENDPOINT, TRADEOFF, LINEAR, completion_conflicts,
)
from triton.backends.hcu.layout_opt.policy.risk import filter_queue


@pytest.fixture
def pair():
    scenario = dict(profile_sha256="a", critical_path_ns=10, resource_demand_ns=8,
                    predicted_ns=13, deployment_ineligible_reasons=[LINEAR],
                    partition_placement=dict(grid_ctas=12, compute_units=80))
    base = dict(num_warps=8, trial=0, scenarios=[scenario, dict(scenario, profile_sha256="b")])
    cand = deepcopy(base)
    cand.update(num_warps=4, materialized_input_sha256="other")
    for score in cand["scenarios"]:
        score.update(critical_path_ns=6, resource_demand_ns=9)
    view = dict(comparable=True, supply_comparable=True, reasons=["per-CTA-demand-increases"],
                envelope_speedup=1., scenarios={"nominal": 1., "eight-trip": 1.})
    choice = dict(num_warps=4, trial=0, materialized_input_sha256="other", source="unified-event-calendar")
    return dict(layout_opt_policy="unified-v2", unified_rows=[cand]), base, [choice], {(4, 0): view}


def test_both_tradeoff_directions_and_independent_price(pair):
    assert completion_conflicts(*pair) == {(4, 0): TRADEOFF}
    for score in pair[0]["unified_rows"][0]["scenarios"]:
        score.update(critical_path_ns=12, resource_demand_ns=6)
    assert completion_conflicts(*pair) == {(4, 0): TRADEOFF}
    pair[3][4, 0]["scenarios"]["nominal"] = 1.2
    assert not completion_conflicts(*pair)


@pytest.mark.parametrize("override", [
    dict(profile_sha256="unrelated"), dict(critical_path_ns=10), dict(critical_path_ns=None),
    dict(resource_demand_ns=7), dict(failure="unavailable"), dict(deployment_ineligible_reasons=[]),
    dict(calendar_demand_pruned=True), dict(resource_demand_ns=float("nan")),
])
def test_no_conflict_on_unpaired_or_independent_profile(pair, override):
    pair[0]["unified_rows"][0]["scenarios"][0].update(override)
    assert not completion_conflicts(*pair)


def test_endpoint_is_directional_and_checks_actual_grid(pair):
    pair[2][0]["source"] = RESOURCE_ADMISSION_SOURCE
    row = pair[0]["unified_rows"][0]
    row["scenarios"][0].update(failure="missing buffer concurrency endpoint for load", predicted_ns=None)
    assert completion_conflicts(*pair) == {(4, 0): ENDPOINT}
    pair[1]["scenarios"][0]["partition_placement"]["grid_ctas"] = 81
    assert not completion_conflicts(*pair)
    pair[1]["scenarios"][0]["partition_placement"]["grid_ctas"] = 12
    pair[1]["scenarios"][0]["failure"] = "unknown"
    assert not completion_conflicts(*pair)


def test_identity_and_stable_filter(pair):
    review = completion_conflicts(*pair)
    queue = pair[2] + [dict(pair[2][0], trial=1)]
    assert filter_queue(queue, {}, {}, "off", completion=review) == (queue, [])
    kept, removed = filter_queue(queue, {}, {}, "reserve-service", completion=review)
    assert kept == queue[1:] and removed[0]["reason"] == TRADEOFF
    pair[2][0]["materialized_input_sha256"] = "rebound"
    assert not completion_conflicts(*pair)

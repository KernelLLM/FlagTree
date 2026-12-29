"""Counterexamples for sign-only diagnostics and structural resource authority."""
import pytest
from triton.backends.hcu.layout_opt.policy.paired_service import (
    ADDRESS, EVENT, PLACEMENT, RESOURCE_ADMISSION_SOURCE, UNRESOLVED, direction, review_service,
)


def test_margin_not_inferred_from_sign():
    assert direction({"x": 110}, {"x": 100})["margin_proven"] is False
    v = direction({"x": 100, "y": 150}, {"x": 60, "y": 95}, common_unknown=True)
    assert v["direction"] == "faster" and v["delta_ns"] == [40, 55]
    assert v["minimum_speedup"] is None and not v["margin_proven"]
    assert direction({"x": 100, "y": 90}, {"x": 80, "y": 95})["direction"] == "uncertain"
    assert direction({"x": 100}, {"x": 60})["margin_proven"]


@pytest.mark.parametrize("q", [{"y": 10}, {"x": float('nan')}, {}, {"x": -1}, {"x": True}])
def test_no_invalid_sign(q):
    assert direction({"x": 11}, q) is None


def pair():
    base = dict(num_warps=4, trial=0, physical_input_sha256="old",
                scenarios=[dict(profile_sha256="p", failure="missing buffer concurrency endpoint for store")])
    key = dict(num_warps=1, trial=2, materialized_input_sha256="materialized")
    row = dict(**key, physical_input_sha256="new",
               scenarios=[dict(profile_sha256="p", partition_placement={"gap": UNRESOLVED}, predicted_ns=45)])
    choice = dict(**key, source=RESOURCE_ADMISSION_SOURCE, admitted=True, comparable=True)
    record = dict(**key, cost_comparable=True, physical_input_sha256="new",
                  paired_work=dict(reference_sha256="old", candidate_sha256="new", reductions=["partition_service_ns"]))
    report = dict(unified_cost=dict(decisions=[choice]), layout_opt_policy="unified-v2", unified_rows=[row],
                  resource_fallback=dict(evidence=dict(candidate_admission=[record])))
    return report, base, row, choice, record


def test_partition_only_is_not_a_placement_bound():
    r, a, b, q, rec = pair()
    assert review_service(r, a, [q])[1] == {(1, 2): PLACEMENT}
    assert not review_service(r, a, [dict(q, materialized_input_sha256="foreign")])[1]
    rec["paired_work"]["reductions"].append("barriers")
    assert not review_service(r, a, [q])[1]


@pytest.mark.parametrize("k", ["reference_sha256", "candidate_sha256"])
def test_the_other_winners_evidence_cannot_veto(k):
    r, a, b, q, rec = pair()
    rec["paired_work"][k] = "foreign"
    assert not review_service(r, a, [q])[1]


def test_same_missing_address_is_not_equivalence():
    r, a, b, q, rec = pair()
    for t in [a, b]:
        t["scenarios"] = [dict(profile_sha256="p", failure="unresolved memory access: 5 (address/stride/program-id/loop-index is unknown or overflows)")]
    rec["paired_work"]["reductions"].append("lds_bytes")
    assert review_service(r, a, [q])[1] == {(1, 2): ADDRESS}
    rec["service_review"] = {"state": "local-work-covered"}
    assert not review_service(r, a, [q])[1]
    rec.pop("service_review")
    rec["paired_work"]["reductions"].append("unique_link_bytes")
    assert not review_service(r, a, [q])[1]


def test_observing_direction_does_not_promote_or_modify():
    r, a, b, q, rec = pair()
    q.update(source=EVENT, admitted=False, rejection="candidate-advantage-below-minimum")
    a["scenarios"] = [dict(profile_sha256="p", predicted_ns=47)]
    b["scenarios"][0].pop("partition_placement")
    audit, veto = review_service(r, a, [])
    assert not veto and audit[0]["direction_only"] and not q["admitted"]
    b["scenarios"][0]["calendar_demand_pruned"] = True
    assert not review_service(r, a, [])[0][0]["direction_only"]
    assert not review_service(dict(r, layout_opt_policy="other"), a, [])[0]

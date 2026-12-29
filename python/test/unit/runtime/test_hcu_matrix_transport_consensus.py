"""Cross-check repeated matrix transport estimates at identical Normal bindings."""
import pytest

from triton.backends.hcu.layout_opt.policy import joint_evidence as joint


def shared(*, risk=False, ordered=False):
    name = "occupancy/nominal/issue-ready/spill-none"
    base = dict(num_warps=4, trial=0, physical_input_sha256="A", normal_ttgir_sha256="a")
    row = dict(num_warps=4, trial=1, physical_input_sha256="B", normal_ttgir_sha256="b")
    region = dict(dots=2, matrix_instructions=16, reduction=ordered, cross_wave_reductions=0)
    left = dict(ready=4, regions={"body": dict(region, lds_ns=20, per_visit_ns=32)})
    right = dict(key=(4, 1), ready=4, physical_input_sha256="B", primary_scenario="normal/shared-visits",
                 regions={"body": dict(region, lds_ns=10, per_visit_ns=22)},
                 shared_visit_comparison={"admitted": True})
    sc = dict(reference_physical_input_sha256="A", baseline=left, scores=[right])
    visit = dict(num_warps=4, trial=1, reference_normal_sha256="A", normal_sha256="B",
                 shared_logical_visits=True, control_sha256="C", region_deltas_ns={name: {}},
                 scenarios={name: dict(minimum_delta_ns=None if risk else 0, negative_unbounded=risk)},
                 visit_binding=dict(reference="a", candidate="b", program="P", context="X", control="C",
                                    scenarios=[name]))
    report = dict(frozen_logical_lineage=dict(context_sha256="X", layout_only=True), fixed_program_sha256="P",
                  scoped_estimate=sc, default_source_cost={"candidates": [visit]})
    return report, base, row, right, visit


def review(report, base, row, *, signed=False, skip=True, whole=False):
    item = dict(source="frozen-source-normal-service-v1" if signed else "scoped-estimate-shared-visits",
                whole_kernel_time=whole)
    check = dict(pair="bound", qualified=True, claim="signed-difference" if signed else "service",
                 change_may_be_skipped=skip)
    joint.combine(report, base, row, {}, [(item, check)])
    return check


def test_bound_nominal_risk_cannot_be_settled_by_repeated_movement_savings():
    r, a, b, _, v = shared(risk=True, ordered=True)
    assert review(r, a, b)["reason"] == "uncovered-normal-transport-path"
    point = next(iter(v["scenarios"].values()))
    point.update(negative_unbounded=False, minimum_delta_ns=-1)
    assert not review(r, a, b)["qualified"]
    point["minimum_delta_ns"] = 0
    assert review(r, a, b)["qualified"]


@pytest.mark.parametrize("change", ["context", "program", "reference", "candidate", "control", "scenarios"])
def test_different_scope_is_not_a_negative_vote(change):
    r, a, b, _, v = shared(risk=True)
    v["visit_binding"][change] = "alien"
    assert review(r, a, b)["qualified"]


def test_shared_price_is_not_an_independent_conditional_witness():
    r, a, b, price, _ = shared()
    assert review(r, a, b, signed=True)["reason"] == "unconfirmed-conditional-lds-saving"
    assert review(r, a, b, signed=True, skip=False)["qualified"]
    price["shared_visit_comparison"]["admitted"] = False
    assert review(r, a, b, signed=True)["qualified"]
    r, a, b, _, _ = shared(ordered=True)
    assert review(r, a, b, signed=True)["qualified"]


@pytest.mark.parametrize("change", ["matrix_instructions", "cross_wave_reductions", "dots", "per_visit_ns",
                                    "lds_ns", "ready", "shape", "physical", "whole", "width", "spill", "duplicate"])
def test_do_not_hide_other_proofs_or_reject_ambiguous_scopes(change):
    r, a, b, price, v = shared(risk=True)
    if change == "ready":
        price["ready"] = 2
    elif change == "shape":
        price["regions"]["other"] = price["regions"].pop("body")
    elif change == "physical":
        price["physical_input_sha256"] = "bad"
    elif change == "width":
        b["num_warps"] = 2
    elif change == "duplicate":
        r["default_source_cost"]["candidates"].append(v)
    elif change == "spill":
        tag = "occupancy/nominal/issue-ready/spill-sensitivity"
        v.update(scenarios={tag: dict(negative_unbounded=True)}, region_deltas_ns={tag: {}})
        v["visit_binding"]["scenarios"] = [tag]
    elif change != "whole":
        price["regions"]["body"][change] += 1
    assert review(r, a, b, whole=change == "whole")["qualified"]

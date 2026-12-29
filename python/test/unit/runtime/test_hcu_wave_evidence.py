import copy
import json

import pytest

ev = pytest.importorskip("triton.backends.hcu.layout_wave_evidence")
shadow = pytest.importorskip("triton.backends.hcu.layout_wave_shadow")


def receipt():
    ref = dict(num_warps=4, trial=0, materialized_input_sha256="ref")
    alt = dict(num_warps=2, trial=1, materialized_input_sha256="alt")
    support = dict(alt, source="event", admitted=True, comparable=True, blocked=False, conservative_speedup=1.2)
    return dict(fixed_program_sha256="program", deployment_action="analytic-layout", selected_num_warps=2,
                selected_trial=1, unified_baseline=ref, unified_rows=[ref, alt],
                unified_event_evidence=[support], unified_cost=dict(reference=[4, 0], decisions=[support],
                                                                  admitted=[support]))


def normal(reason):
    return dict(num_warps=2, trial=1, reason=reason, admitted=False)


@pytest.mark.parametrize("reason,kind", [
    ("lost-normal-matrix-issue-partitions", "capacity"),
    ("lost-normal-ready-wave-reserve-under-register-overflow", "capacity"),
    ("possible-regression-under-shared-visits", "risk"),
    ("no-strict-benefit-in-required-service-scenarios", "margin"),
    ("native-structured-visit-inventory-differs", "unknown"),
    ("missing-normal-matrix-instruction-tariff:i8", "unknown"),
])
def test_local_evidence_does_not_vote_on_missing_prices(reason, kind):
    r = receipt()
    r["default_source_cost"] = dict(candidates=[normal(reason)])
    before = copy.deepcopy(r)
    data = ev.collect_evidence(r)
    assert r == before
    point, = data["candidates"]
    assert point["models"]["default_source_cost"]["verdict"] == kind
    assert bool(point["conflicts"]) == (kind != "unknown")
    assert point["selected"] and point["admitted"] and not point["backend_verified"]
    assert json.loads(json.dumps(data, allow_nan=False))["candidates"] == json.loads(json.dumps([point]))


def test_shadow_does_not_replace_observed_or_infer_rejection_from_kernel_failure():
    r = receipt()
    r["wave_shadow"] = dict(schema="hcu-wave-shadow-v1", used_for_selection=False,
                            models={"default_source_cost": dict(candidates=[normal("lost-normal-matrix-issue-partitions")])})
    r["matrix_pressure"] = dict(rejection="missing", scores=[])
    point, = ev.collect_evidence(r)["candidates"]
    assert point["conflicts"][0]["shadow"]
    assert "matrix_pressure" not in point["models"]
    r["default_source_cost"] = dict(candidates=[normal("unpriced")])
    point, = ev.collect_evidence(r)["candidates"]
    assert not point["conflicts"] and point["models"]["default_source_cost"]["origin"] == "live"


@pytest.mark.parametrize("corrupt", ["ref", "material", "order", "ambiguous", "origin"])
def test_bad_bindings_fail_closed(corrupt):
    r = receipt()
    if corrupt == "ref":
        r["unified_cost"]["reference"] = [1, 1]
    elif corrupt == "material":
        r["unified_rows"][1]["materialized_input_sha256"] = "stale"
    elif corrupt == "order":
        r["unified_cost"]["admitted"] = [dict(num_warps=4, trial=3)]
    elif corrupt == "ambiguous":
        r["unified_rows"].append(r["unified_rows"][1])
    else:
        r["wave_shadow"] = dict(schema="hcu-wave-shadow-v1", used_for_selection=True)
    with pytest.raises(ValueError):
        ev.collect_evidence(r)


def test_pair_overlap_and_cross_width_identity():
    r = receipt()
    r["default_source_cost"] = dict(candidates=[normal("possible-regression-under-shared-visits")])
    r["scoped_estimate"] = dict(admission=[normal("single-CTA matrix issue supply loss")])
    r["matrix_pressure"] = dict(scores=[dict(num_warps=1, trial=1, rejection="lost-issue-partitions")])
    point, = ev.collect_evidence(r)["candidates"]
    assert len(point["conflicts"]) == 2
    assert "matrix_pressure" not in point["models"]


def test_shadow_failure_only_updates_diagnostics(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("injected resource failure")

    monkeypatch.setattr(shadow, "score_resource_fallback", fail)
    r = receipt()
    before = copy.deepcopy(r)
    from types import SimpleNamespace
    s = shadow.observe(r, SimpleNamespace(str_nodebug=lambda: "add"), SimpleNamespace(
        layout_analytic_resource_fallback_profile="static"), None, None, "program", None, None, None)
    assert r == before and s["used_for_selection"] is False
    assert s["errors"] == {"resource_fallback": "injected resource failure"}


def test_review_retains_original_rank_and_explains_filtered_selection():
    r = receipt()
    r.update(deployment_action="compiler-default", selected_num_warps=None, selected_trial=None)
    risk = dict(origin="review", verdict="risk", reasons=["shared-scenarios-regression"])
    r["wave_risk"] = dict(policy="reversal", retained=[],
                          removed=[dict(num_warps=2, trial=1, reason="event-resource-reversal")],
                          resource_checks=[dict(num_warps=2, trial=1, observation=risk)])
    point, = ev.collect_evidence(r)["candidates"]
    assert point["rank"] == 1 and point["effective_rank"] is None
    assert point["risk_reason"] == "event-resource-reversal"
    assert point["models"]["resource_fallback"] == risk
    assert not point["conflicts"][0]["shadow"]
    r["wave_risk"]["retained"].append([2, 1])
    with pytest.raises(ValueError):
        ev.collect_evidence(r)


def test_dynamic_work_receipt_retains_all_unavailable_reasons():
    r = receipt()
    reasons = ["unpriced indirect address geometry", "incomplete physical work",
               "dynamic service reduces issue or resident supply"]
    r["dynamic_work"] = dict(candidates=[dict(num_warps=2, trial=1, unavailable=reasons)])
    before = copy.deepcopy(r)
    point, = ev.collect_evidence(r)["candidates"]
    assert r == before and point["selected"]
    assert point["models"]["dynamic_work"]["reasons"] == reasons
    assert point["models"]["dynamic_work"]["verdict"] == "unknown"

    r["dynamic_work"]["admission"] = [normal("candidate-advantage-below-minimum")]
    point, = ev.collect_evidence(r)["candidates"]
    assert point["models"]["dynamic_work"]["verdict"] == "margin"

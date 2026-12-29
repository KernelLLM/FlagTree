from copy import deepcopy
from types import SimpleNamespace

import pytest

risk = pytest.importorskip("triton.backends.hcu.layout_wave_risk")
decision = pytest.importorskip("triton.backends.hcu.layout_wave_decision")


def retry():
    identity = dict(input_sha256="scored", materialized_input_sha256="default")
    prices = [dict(profile_sha256=p, critical_path_ns=10., resource_demand_ns=100.,
                   deployment_ineligible_reason=risk.BUFFER_OVERLAP) for p in ("a", "b")]
    ref = dict(num_warps=8, trial=0, scenarios=prices, **identity)
    choices = [dict(num_warps=w, trial=0, source=risk.EVENT, materialized_input_sha256=str(w),
                    admitted=True, comparable=True, conservative_speedup=g) for w, g in [(2, 1.08), (1, 1.06)]]
    rows = [dict(c, scenarios=[dict(p, critical_path_ns=path, resource_demand_ns=100 - 1e-10)
                               for p in prices]) for c, path in zip(choices, (12., 9.))]
    report = dict(unified_baseline=ref, initial_num_warps=8, unified_minimum_speedup=1.05,
                  unified_cost=dict(reference=[8, 0], reference_identity=identity, admitted=choices),
                  unified_rows=rows, wave_secondary=dict(eligible=[(1, 0), (2, 0)]))
    view = dict(comparable=True, supply_comparable=True, reasons=["no-distinct-resource-reduction"],
                scenarios={"nominal": 1., "eight-trip": 1.}, envelope_speedup=1.)
    return report, {(2, 0): view, (1, 0): deepcopy(view)}


def test_secondary_overlap_review_preserves_order_and_reasons(monkeypatch):
    report, resources = retry()
    monkeypatch.setattr(risk, "score_resource_fallback", lambda *args, **kw: {})
    monkeypatch.setattr(risk, "_read_model", lambda *args: resources)
    options = SimpleNamespace(layout_analytic_resource_fallback_profile="resource")
    original = deepcopy(report)
    queue, audit = risk.review(report, "reserve-service", options, None, None, None, None, lambda: None)
    assert report == original
    assert audit["removed"] == [dict(num_warps=2, trial=0, reason=risk.OVERLAP_CONFLICT)]
    assert audit["retained"] == [(1, 0)]
    attempts = []
    result, failure = decision.resolve_secondary(report, queue, lambda p: attempts.append(p.key) or p.key)
    assert failure is None and result == (1, 0) and attempts == [(1, 0)]
    assert report["wave_secondary"]["skipped"] == [dict(key=(2, 0), reason="secondary-risk-rejected")]


@pytest.mark.parametrize("change", [
    {"critical_path_ns": 10. + 1e-11}, {"critical_path_ns": 9.}, {"resource_demand_ns": 99.9},
    {"resource_demand_ns": float("nan")}, {"critical_path_ns": None}, {"resource_demand_ns": True},
    {"deployment_ineligible_reason": None}, {"profile_sha256": "unmatched"}, {"failure": "failed"},
    {"calendar_demand_pruned": True},
])
def test_all_paired_profiles_must_confirm_conflict(change):
    report, resources = retry()
    report["unified_rows"][0]["scenarios"][1].update(change)
    assert not risk._secondary_overlap_conflicts(report, report["unified_cost"]["admitted"], resources)


@pytest.mark.parametrize("change", [
    {"comparable": False}, {"supply_comparable": False}, {"reasons": []}, {"envelope_speedup": None},
    {"envelope_speedup": 1.01}, {"scenarios": {"nominal": 1.}},
    {"scenarios": {"nominal": 1., "eight-trip": 1., "extra": 1.01}},
    {"scenarios": {"nominal": 1., "eight-trip": float("nan")}},
])
def test_resource_corroboration_required(change):
    report, resources = retry()
    resources[(2, 0)].update(change)
    assert not risk._secondary_overlap_conflicts(report, report["unified_cost"]["admitted"], resources)


def test_secondary_overlap_scope_and_identity():
    report, resources = retry()
    queue = report["unified_cost"]["admitted"]
    conflicts = risk._secondary_overlap_conflicts
    assert conflicts(report, queue, resources) == {(2, 0)}
    assert not conflicts(report, queue, {})
    assert not conflicts(report | dict(wave_secondary=None), queue, resources)
    assert not conflicts(report | dict(wave_secondary=dict(eligible=[(1, 0)])), queue, resources)
    assert not conflicts(report, [dict(queue[0], source="other")], resources)
    assert not conflicts(report, [dict(queue[0], materialized_input_sha256="other")], resources)
    report["unified_baseline"]["input_sha256"] = "other"
    assert not conflicts(report, queue, resources)

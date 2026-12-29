from copy import deepcopy
from types import SimpleNamespace

import pytest

risk = pytest.importorskip("triton.backends.hcu.layout_wave_risk")


def proposal(w, t, source=risk.EVENT):
    return dict(num_warps=w, trial=t, source=source, admitted=True, comparable=True, conservative_speedup=1.20)


def pressure(value=0.8):
    return dict(comparable=True, supply_comparable=True, envelope_speedup=value,
                scenarios={"nominal": value, "eight-trip": value},
                reasons=["per-CTA-demand-increases", "shared-scenarios-regression"])


@pytest.mark.parametrize("mode,order", [
    ("off", [0, 1, 2, 3]), ("reserve", [1, 2, 3]), ("reversal", [0, 2, 3]),
    ("both", [2, 3]), ("strict", [0, 3]), ("reserve-strict", [3]), ("reserve-service", [3]),
])
def test_independent_policy_and_stable_order(mode, order):
    rows = [proposal(8, 0, "scoped"), proposal(4, 0), proposal(2, 0), proposal(1, 0)]
    normal = {(8, 0): {"physical_guard": risk.RESERVE}, (1, 0): {"physical_guard": "lost-normal-matrix-issue-partitions"}}
    resource = {(4, 0): pressure(), (2, 0): pressure(.99)}
    before = deepcopy((rows, normal, resource))
    kept, removed = risk.filter_queue(rows, normal, resource, mode)
    assert kept == [rows[i] for i in order]
    assert len(removed) + len(kept) == len(rows)
    assert before == (rows, normal, resource)


@pytest.mark.parametrize("override", [
    {"scenarios": {"nominal": .5}}, {"scenarios": {"nominal": .8, "eight-trip": 1.2}},
    {"scenarios": {"nominal": .8, "eight-trip": .7, "unknown": None}},
    {"envelope_speedup": 1.0}, {"envelope_speedup": 1 / risk.MINIMUM_SPEEDUP},
    {"envelope_speedup": float("nan")}, {"envelope_speedup": -1.0},
    {"supply_comparable": False}, {"comparable": False},
    {"reasons": ["per-CTA-demand-increases"]}, {"reasons": ["shared-scenarios-regression"]},
])
def test_require_correlated_prices_and_demand_growth(override):
    assert not risk.reversal(proposal(16, 9), pressure() | override)


@pytest.mark.parametrize("change", [
    {"source": "scoped-estimate-shared-visits"}, {"comparable": False}, {"admitted": False},
    {"conservative_speedup": None}, {"conservative_speedup": 1.0},
])
def test_only_event_winners_can_have_an_event_reversal(change):
    assert not risk.reversal(proposal(2, 8) | change, pressure())


def test_no_votes_from_missing_evidence_or_generic_warnings():
    q = [proposal(8, 1), proposal(8, 2)]
    assert risk.filter_queue(q, {(8, 1): {"reason": risk.RESERVE}}, {}, "both") == (q, [])
    assert risk.filter_queue(q, {}, {}, "strict") == (q, [])
    with pytest.raises(ValueError):
        risk.filter_queue(q, {}, {}, "bad")


def test_all_filtered_is_an_empty_queue():
    q = [proposal(2, i) for i in range(3)]
    normal = {(2, i): {"physical_guard": risk.RESERVE} for i in range(3)}
    assert risk.filter_queue(q, normal, {}, "reserve")[0] == []


def test_optional_resource_failure_keeps_order(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("unavailable replay")
    monkeypatch.setattr(risk, "score_resource_fallback", fail)
    q = [proposal(8, 0)]
    report = {"unified_cost": {"admitted": q}, "unified_rows": q}
    opts = SimpleNamespace(layout_analytic_resource_fallback_profile="profile")
    kept, audit = risk.review(report, "both", opts, None, None, None, None, lambda: None)
    assert kept == q and audit["errors"] == ["unavailable replay"]


def test_cache_policy_identity(monkeypatch):
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.compiler import GPUTarget
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    from triton.runtime._layout_model_context import bind_context
    options = dict(layout_execution_context=bind_context({}, [], (1,)), layout_wave_budget=(4, 4))
    hashes = {m: backend.parse_options(dict(options, layout_analytic_wave_risk=m)).hash() for m in risk.MODES}
    assert len(set(hashes.values())) == len(risk.MODES)
    assert hashes["reserve-service"] == backend.parse_options(dict(options)).hash()
    with pytest.raises(ValueError, match="risk policy"):
        backend.parse_options({"layout_analytic_wave_risk": "unrecognized"})


@pytest.mark.parametrize("override", [
    {"scenarios": {"nominal": .99, "eight-trip": 1.0}},
    {"scenarios": {"nominal": .99, "eight-trip": .99, "extra": 1.0}},
    {"envelope_speedup": 1.0}, {"supply_comparable": False}, {"scenarios": {}},
])
def test_joint_boundary_and_overlap(override):
    rows = [proposal(8, 1), proposal(4, 1), proposal(2, 1)]
    normal = {(8, 1): {"physical_guard": risk.RESERVE}}
    resource = {(8, 1): pressure(.99), (4, 1): pressure(.99) | override, (2, 1): pressure(.99)}
    kept, removed = risk.filter_queue(rows, normal, resource, "reserve-strict")
    assert kept == [rows[1]]
    assert removed == [dict(num_warps=8, trial=1, reason=risk.RESERVE),
                       dict(num_warps=2, trial=1, reason=risk.REVERSAL)]


def service_case(path, demand, profile="p"):
    return dict(profile_sha256=profile, critical_path_ns=path, resource_demand_ns=demand)


@pytest.mark.parametrize("alt", [
    service_case(50, 80.1), service_case(110, 40), service_case(40, 50, "other"),
    service_case(float("nan"), 30), service_case(50, float("inf")), service_case(0, 50),
    service_case(50, None), service_case(50, 60) | {"failure": "missing"},
    service_case(40, 50) | {"calendar_demand_pruned": True},
    service_case(50, 60) | {"deployment_ineligible_reasons": ["unsupported"]},
])
def test_service_requires_matched_valid_bounds(alt):
    ref = {"scenarios": [service_case(110, 80)]}
    assert risk.service_advantage(ref, {"scenarios": [alt]}) is None


def test_service_margin_is_on_the_bottleneck_and_worst_profile():
    base = {"scenarios": [service_case(110, 80), service_case(120, 115, "q")]}
    candidate = {"scenarios": [service_case(60, 80 + 1e-12), service_case(60, 115, "q")]}
    assert risk.service_advantage(base, candidate) == pytest.approx(120 / 115)
    candidate["scenarios"].pop()
    assert risk.service_advantage(base, candidate) is None
    assert risk.service_advantage({}, {}) is None


def test_equivalent_limits_are_compared_on_both_sides():
    ref = service_case(110, 80) | {"deployment_ineligible_reason": "shared"}
    alt = service_case(50, 80) | {"deployment_ineligible_reasons": ["shared"]}
    assert risk.service_advantage({"scenarios": [ref]}, {"scenarios": [alt]}) == 110 / 80
    alt["deployment_ineligible_reasons"].append("additional")
    assert risk.service_advantage({"scenarios": [ref]}, {"scenarios": [alt]}) is None


def test_service_is_a_reversal_exception_only():
    rows = [proposal(2, i) for i in range(4)]
    normal = {(2, 1): {"physical_guard": risk.RESERVE}}
    prices = {(2, i): pressure(.98) for i in range(4)}
    bounds = {(2, 0): risk.MINIMUM_SPEEDUP, (2, 1): 2., (2, 2): 1.01, (2, 3): 1.5}
    kept, removed = risk.filter_queue(rows, normal, prices, "reserve-service", service=bounds)
    assert kept == [rows[0], rows[3]]
    assert [r["reason"] for r in removed] == [risk.RESERVE, risk.REVERSAL]
    assert risk.filter_queue(rows, normal, prices, "reserve-strict", service=bounds)[0] == []
    assert risk.filter_queue(rows, normal, prices, "reserve-service")[0] == []


def test_service_matches_both_frozen_identities():
    ref = dict(input_sha256="early", materialized_input_sha256="normal")
    q = [proposal(16, 6) | {"materialized_input_sha256": "match"}]
    alt = dict(num_warps=16, trial=6, scenarios=[service_case(40, 50)], materialized_input_sha256="match")
    report = dict(unified_cost=dict(reference=[8, 0], reference_identity=ref),
                  unified_baseline=dict(**ref, num_warps=8, trial=0, scenarios=[service_case(100, 50)]),
                  unified_rows=[alt])
    prices = {(16, 6): pressure()}
    assert risk._service_checks(report, q, prices) == {(16, 6): 2.0}
    alt["materialized_input_sha256"] = "different"
    assert risk._service_checks(report, q, prices) == {(16, 6): None}
    report["unified_baseline"]["input_sha256"] = "different"
    assert risk._service_checks(report, q, prices) == {}


@pytest.mark.parametrize("selected", [None, "wave-unified", "wave-unified-ttgir"])
def test_context_bound_risk_default(monkeypatch, selected):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.runtime._layout_model_context import bind_context

    for key in ("FLAGTREE_LAYOUT_TUNING_PASS", "FLAGTREE_LAYOUT_TUNING", "FLAGTREE_NICETREE_DP",
                "FLAGTREE_EARLY_ANALYTIC_DEPLOYMENT"):
        monkeypatch.delenv(key, raising=False)
    if selected:
        monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", selected)
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    opts = dict(layout_execution_context=bind_context({}, [], (1,)))
    default = backend.parse_options(dict(opts))
    assert default.layout_analytic_wave_risk == "reserve-service"
    assert default.hash() == backend.parse_options(dict(opts, layout_analytic_wave_risk="reserve-service")).hash()
    assert default.hash() != backend.parse_options(dict(opts, layout_analytic_wave_risk="off")).hash()
    assert backend.parse_options({}).layout_analytic_wave_risk == "off"
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "off")
    assert backend.parse_options(dict(opts)).layout_analytic_wave_risk == "off"

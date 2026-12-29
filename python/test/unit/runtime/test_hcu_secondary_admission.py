"""Secondary event admission preserves primary choices and the frozen candidate order."""
import pytest
from triton.backends.hcu.layout_wave_decision import secondary_request, resolve_secondary
from triton.backends.hcu.layout_wave_risk import filter_queue, REVERSAL, RESERVE


def event(**kw):
    return dict(num_warps=2, trial=0, source="unified-event-calendar", comparable=True, admitted=False,
                conservative_speedup=1.07, rejection="candidate-advantage-below-minimum") | kw


def primary(item):
    return dict(initial_num_warps=4, deployment_action="compiler-default",
                fallback_reason="no-qualified-unified-cost", backend_attempts=[],
                unified_cost=dict(admitted=[], decisions=[item]), frozen_ranking_sha256="primary", elapsed_seconds=1)


@pytest.mark.parametrize("fields", [
    dict(conservative_speedup=1.05), dict(conservative_speedup=float("inf")), dict(comparable=False),
    dict(num_warps=4), dict(num_warps=8), dict(trial=1), dict(source="resource"),
    dict(rejection="shared-scenarios-regression"),
])
def test_must_be_an_exact_narrow_margin_miss(fields):
    assert secondary_request(primary(event(**fields))) is None


def test_primary_queue_and_veto_are_final():
    r = primary(event())
    assert secondary_request(r)["eligible"] == [(2, 0)]
    assert secondary_request(r | dict(fallback_reason="wave-risk-filtered-all")) is None
    assert secondary_request(r | dict(deployment_action="analytic-layout")) is None
    assert secondary_request(r | dict(backend_attempts=[{}])) is None
    r["unified_cost"]["admitted"].append(event())
    assert secondary_request(r) is None


def ranked_retry(order, eligible):
    report = primary(event())
    report["wave_secondary"] = dict(eligible=eligible)
    report["unified_cost"]["admitted"] = order
    return report


@pytest.mark.parametrize("k,x", [(1, 4), (4, 4), (5, 5), (10, 5), (16, 12)])
def test_ranked_retry_uses_cost_order_for_any_budget(k, x):
    order = [event(trial=2), event(), event(num_warps=1)]
    report = ranked_retry(order, [(1, 0), (2, 0)])
    report["wave_generation"] = dict(k=k, x=x)
    seen = []

    def attempt(proposal):
        seen.append(proposal.key)
        return proposal.key

    assert resolve_secondary(report, order, attempt) == ((2, 0), None)
    assert seen == [(2, 0)]
    assert report["wave_secondary"]["first_ranked"] == (2, 2)
    assert report["wave_secondary"]["winner"] == (2, 0)
    assert report["wave_secondary"]["skipped"] == [dict(key=(2, 2), reason="secondary-ineligible-winner")]


def test_secondary_exhaustion_without_an_eligible_event():
    report = ranked_retry([], [(2, 0)])
    assert resolve_secondary(report, [], pytest.fail) == (None, "secondary-no-qualified-cost")
    order = [event(num_warps=1), event(trial=1)]
    report = ranked_retry(order, [(2, 0)])
    assert resolve_secondary(report, order, pytest.fail) == (None, "secondary-ineligible-winner")


@pytest.mark.parametrize("reject_first", ["margin", "risk", "backend"])
def test_secondary_walk_preserves_guards_and_stops_on_success(reject_first):
    first = event(conservative_speedup=1.05 if reject_first == "margin" else 1.07)
    second = event(num_warps=1)
    order = [first, second]
    kept = [second] if reject_first == "risk" else order
    report = ranked_retry(order, [(2, 0), (1, 0)])
    calls = []

    def attempt(proposal):
        calls.append(proposal.key)
        return "ok" if proposal.key == (1, 0) else None

    assert resolve_secondary(report, kept, attempt) == ("ok", None)
    assert calls == ([(2, 0), (1, 0)] if reject_first == "backend" else [(1, 0)])
    assert report["wave_secondary"]["winner"] == (1, 0)
    assert report["unified_cost"]["admitted"] == [first, second]


@pytest.mark.parametrize("kept,reason", [
    ([], "secondary-risk-rejected"),
    ([event()], "secondary-backend-rejected"),
])
def test_secondary_does_not_retry_filtered_or_ineligible_candidates(kept, reason):
    order = [event(trial=1), event(), event(num_warps=1), event(trial=3)]
    report = ranked_retry(order, [(2, 0), (1, 0)])
    seen = []
    assert resolve_secondary(report, kept, seen.append) == (None, reason)
    assert [p.key for p in seen] == ([(2, 0)] if kept else [])
    assert len(report["wave_secondary"]["skipped"]) == len(order)
    assert "winner" not in report["wave_secondary"]


def test_secondary_reversal_and_reserve_still_apply():
    key = (2, 0)
    view = dict(comparable=True, supply_comparable=True,
                reasons=["per-CTA-demand-increases", "shared-scenarios-regression"],
                scenarios={"nominal": .99, "eight-trip": .99}, envelope_speedup=.99)
    def check(normal, gain):
        return filter_queue([event(admitted=True, rejection=None)], normal, {key: view}, "reserve-service",
                            service={key: gain}, eligibility=1.05)
    assert check({}, 1.07)[1][0]["reason"] == REVERSAL
    assert check({key: {"physical_guard": RESERVE}}, 1.2)[1][0]["reason"] == RESERVE
    assert not check({}, 1.10)[1]


def test_cache_and_explicit_switch(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.runtime._layout_model_context import bind_context

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    opts = dict(layout_execution_context=bind_context({}, [], (32,)))
    enabled = backend.parse_options(dict(opts))
    disabled = backend.parse_options(dict(opts, layout_analytic_secondary_admission=False))
    assert enabled.layout_analytic_secondary_admission and not disabled.layout_analytic_secondary_admission
    assert enabled.hash() != disabled.hash()
    assert not backend.parse_options({}).layout_analytic_secondary_admission
    with pytest.raises(ValueError):
        backend.parse_options(dict(opts, layout_analytic_secondary_admission=1))

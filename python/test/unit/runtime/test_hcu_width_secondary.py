"""Boundary tests for the ordinary-width pressure retry."""
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_width_cost as width
from triton.backends.hcu.layout_wave_cost import RESOURCE_ADMISSION_SOURCE, RESOURCE_NOMINAL_MARGIN
from triton.backends.hcu.layout_wave_decision import resolve_wave
from triton.backends.hcu.layout_wave_risk import filter_queue, RESERVE


def missing(w=2, **extra):
    return dict(num_warps=w, trial=0, rejection="missing-reference-cost", comparable=False,
                source="unified-event-calendar", evidence_sources=["unified-event-calendar"]) | extra


@pytest.mark.parametrize("gain", [None, False, float("nan"), float("inf"), 1.05, 1.100001])
def test_invalid_or_outside_retry(gain):
    assert not width._secondary_width(missing(), 4, gain)


def test_secondary_scope():
    assert width._secondary_width(missing(), 4, 1.10)
    assert width._secondary_width(missing(), 4, 1.0500000000000003)
    for d in [missing(4), missing(8), missing(trial=1), missing(blocked=True), missing(source="other")]:
        assert not width._secondary_width(d, 4, 1.07)
    narrow = missing(source=RESOURCE_ADMISSION_SOURCE, comparable=True, blocked=True,
                     rejection=RESOURCE_NOMINAL_MARGIN, resource_rejections=[RESOURCE_NOMINAL_MARGIN])
    assert width._secondary_width(narrow, 4, 1.07)
    assert not width._secondary_width(narrow | dict(comparable=False), 4, 1.07)
    narrow["resource_rejections"].append("lost-issue-partitions")
    assert not width._secondary_width(narrow, 4, 1.07)


def run(monkeypatch, ratios, *, enabled=True, event=False, extra=None):
    observations = []

    def observe(row, *args):
        w = row["num_warps"]
        observations.append(w)
        return dict(width=w, normal_sha256=str(w), normal_with_abi_sha256="abi" + str(w))

    monkeypatch.setattr(width, "_observe", observe)
    monkeypatch.setattr(width, "physical_profile", lambda options: dict(partitions=4))
    monkeypatch.setattr(width, "compare", lambda a, b, p: ratios[b["width"]])
    rows = [missing(w, materialized_input_sha256="i" + str(w)) for w in ratios]
    if event:
        rows.append(missing(4, rejection="candidate-advantage-below-minimum",
                            comparable=True, conservative_speedup=1.07))
    pool = dict(admitted=[], decisions=rows, reference=(8, 0), reference_identity={}, uncovered=[])
    report = dict(unified_baseline=missing(8), unified_cost=pool, unified_rows=rows, initial_num_warps=8,
                  unified_event_evidence=rows) | (extra or {})
    opts = SimpleNamespace(num_warps=8, layout_analytic_width_secondary=enabled, layout_analytic_secondary_admission=True)
    result = width.refine(pool, report, opts, None, None, None, None)
    assert observations == [8, *ratios]
    return result["admitted"], report["width_cost"]


def test_primary_and_event_priority(monkeypatch):
    for kw in (dict(enabled=False), dict(event=True), dict(extra={"backend_attempts": [{}]}),
               dict(extra={"wave_secondary": {}})):
        assert not run(monkeypatch, {1: 1.06}, **kw)[0]
    assert not run(monkeypatch, {1: None, 2: 1.05, 16: 1.09})[0]
    winners, audit = run(monkeypatch, {1: 1.07, 2: 1.15, 4: 1.18})
    assert [d["num_warps"] for d in winners] == [4, 2] and "secondary" not in audit


def test_single_attempt_and_reserve(monkeypatch):
    winners, audit = run(monkeypatch, {2: 1.08, 1: 1.08, 4: 1.06})
    assert len(winners) == 1 and audit["secondary"]["winner"] == (1, 0)
    assert winners[0]["width_candidate_abi"] == "abi1" and winners[0]["width_reference_abi"] == "abi8"
    assert audit["candidates"][1]["primary_reason"] == "width-below-margin"
    kept, removed = filter_queue(winners, {(1, 0): {"physical_guard": RESERVE}}, {}, "reserve-service")
    assert not kept and removed[0]["reason"] == RESERVE
    attempts = []
    result, reason = resolve_wave([], lambda: None, lambda: None, attempts.append, choose_width=lambda: (winners, None))
    assert result is None and reason == "frozen-cost-winners-backend-rejected"
    assert [a.key for a in attempts] == [(1, 0)]


def test_default_and_cache(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.runtime._layout_model_context import bind_context

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    opts = dict(layout_execution_context=bind_context({}, [], (32,)))
    enabled = backend.parse_options(dict(opts))
    disabled = backend.parse_options(dict(opts, layout_analytic_width_secondary=False))
    assert enabled.layout_analytic_width_secondary and not disabled.layout_analytic_width_secondary
    assert enabled.hash() != disabled.hash() and disabled.layout_analytic_secondary_admission
    assert not backend.parse_options({}).layout_analytic_width_secondary
    assert not backend.parse_options(dict(opts, layout_analytic_width_cost=False)).layout_analytic_width_secondary
    with pytest.raises(ValueError):
        backend.parse_options(dict(opts, layout_analytic_width_secondary=1))

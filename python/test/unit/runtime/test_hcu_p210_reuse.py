"""Local memoization must not change the provenance of a price or receipt."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.core import profiles
from triton.backends.hcu.layout_opt.core.receipts import _fingerprint
from triton.backends.hcu.layout_opt.scheduling.capacity_reuse import aliases, empty_accounting, transfer
from triton.backends.hcu.layout_opt.scheduling.evaluator import UnifiedEvaluator


def test_only_trusted_variants_that_differ_by_the_capacity_switch(monkeypatch):
    a = '{"a":1,"layout_exchange_capacity_accounting":"legacy"}'
    b = a.replace("legacy", "wave-only")
    c = b.replace("1", "2")
    pairs = [(a, "x", 1), (b, "y", 1), (c, "z", 1)]
    assert not aliases(pairs)
    monkeypatch.setattr(profiles, "_current_preset", dict.fromkeys([a, b, c]))
    assert aliases(pairs) == {"y": "x"}
    assert not aliases(pairs[::-1])
    assert not aliases([pairs[0], (b, "y", 2)])


def fixture():
    ledger = dict(policy="legacy", geometries=[], unpriced_capacity_is_unknown=True)
    exchange = dict(proof_sha256=_fingerprint(ledger), scenario="legacy", geometries=0)
    proof = dict(status="scheduled", profile_sha256="x", exchange=exchange)
    raw = dict(score_available=True, profile_payload_sha256="x", layout_exchange_capacity_accounting=ledger)
    result = dict(profile_sha256="x", service_receipt=proof, predicted_ns=10.)
    return raw, result


def test_unused_capacity_preserves_originals():
    raw, result = fixture()
    before = deepcopy(result)
    empty = empty_accounting(raw, result)
    assert empty and empty["policy"] == "wave-only"
    dest = transfer(result, "y", empty)
    assert dest["service_receipt"]["profile_sha256"] == dest["profile_sha256"] == "y"
    assert dest["service_receipt"]["exchange"]["proof_sha256"] == _fingerprint(empty)
    assert result == before and raw["layout_exchange_capacity_accounting"]["policy"] == "legacy"


@pytest.mark.parametrize("invalid", [
    lambda r, d: r.update(failure="budget"), lambda r, d: r.update(score_available=False),
    lambda r, d: r.update(calendar_demand_pruned=True), lambda r, d: r.update(row_reduction_capacity_accounting={}),
    lambda r, d: r.update(profile_payload_sha256="mismatch"),
    lambda r, d: r["layout_exchange_capacity_accounting"].update(geometries=[{"size": 4}]),
    lambda r, d: r.pop("layout_exchange_capacity_accounting"), lambda r, d: d.update(predicted_ns=None),
    lambda r, d: d["service_receipt"]["exchange"].update(proof_sha256="invalid"),
    lambda r, d: d.update(original_task_limit_failure=True), lambda r, d: d.update(schedule_reuse={}),
])
def test_unknown_or_used_capacity_is_never_empty(invalid):
    raw, result = fixture()
    invalid(raw, result)
    assert empty_accounting(raw, result) is None


def trace():
    evaluator = UnifiedEvaluator.__new__(UnifiedEvaluator)
    evaluator.changed_service_cache = {}
    evaluator.grid = [1, 1, 1]
    evaluator.profiles = []
    row = dict(input_sha256="src", physical_input_sha256="src", normal_ttgir_sha256="abi", num_warps=2)
    frozen = dict(task_budget=128, predicted_ns=31., profile_sha256="first",
                  service_receipt=dict(profile_sha256="first", exchange={"x": 1}))
    variant = dict(frozen, profile_sha256="alias", schedule_reuse={"evaluated_profile_sha256": "first"},
                   service_receipt=dict(frozen["service_receipt"], profile_sha256="alias"))
    key = ("src", "abi", "first", 128, False, 2)
    evaluator.changed_trace_cache = {key: ((deepcopy(frozen), None), dict(demand=[3.]))}
    return evaluator, row, variant


def test_bound_trace_has_no_shared_mutable_state():
    evaluator, row, variant = trace()
    result = evaluator.changed_service_endpoint(row, variant, None, upper=False)
    assert result == {"demand": [3.]}
    result["demand"][0] = 4.
    assert next(iter(evaluator.changed_trace_cache.values()))[1]["demand"] == [3.]


@pytest.mark.parametrize("invalid", [
    lambda r, s: r.update(normal_ttgir_sha256="different"),
    lambda r, s: r.update(num_warps=1),
    lambda r, s: r.update(ordinary_event_binding={"normal_sha256": "src", "other": 1}),
    lambda r, s: s.update(predicted_ns=30.),
    lambda r, s: s["service_receipt"]["exchange"].update(x=2),
    lambda r, s: s.update(task_budget=64),
    lambda r, s: s.update(schedule_reuse={"evaluated_profile_sha256": "different"}),
])
def test_mismatched_traces_cannot_supply_evidence(invalid):
    evaluator, row, variant = trace()
    invalid(row, variant)
    assert "demand" not in evaluator.changed_service_endpoint(row, variant, None, upper=False)
    assert "demand" not in evaluator.changed_service_endpoint(row, variant, None, upper=True)

"""Decision audit covers aliases, incomplete rows and every terminal gate."""

from copy import deepcopy
import json

import pytest

from triton.backends.hcu.layout_opt.diagnostics.decision_trace import decision_trace
from triton.backends.hcu.layout_opt.core.receipts import service_receipt


def _decision(t, **fields):
    return dict(num_warps=4, trial=t, source="test", comparable=False, blocked=False, admitted=False) | fields


def _event(t):
    gap = dict(code="budget-exhausted", next_action="independent-estimate", domain="budget", evidence=dict(events=7))
    scenario = dict(profile_sha256="p", service_receipt=dict(status="incomplete", gap=gap))
    return dict(num_warps=4, trial=t, scenarios=[scenario], input_sha256=str(t),
                materialized_input_sha256=str(t if t != 6 else 0))


def _report():
    allowed = [_decision(t, comparable=True, admitted=True) for t in (1, 2, 3)]
    denied = [_decision(4, comparable=True, blocked=True, rejection="below-adoption-margin"),
              _decision(5, rejection="missing-reference-cost")]
    return dict(unified_rows=[_event(t) for t in range(7)], unified_profiles=["p"],
                wave_risk=dict(removed=[dict(num_warps=4, trial=1, reason="reversal")], retained=[[4, 2], [4, 3]]),
                unified_cost=dict(reference=(4, 0), decisions=allowed + denied, admitted=allowed),
                backend_attempts=[dict(num_warps=4, trial=2, status="backend-rejected", reason="changed IR"),
                                  dict(num_warps=4, trial=3, status="backend-compilable")],
                deployment_action="analytic-layout", selected_num_warps=4, selected_trial=3)


def test_terminal_gates_preserve_prior_evidence_and_do_not_rerank():
    report = _report()
    before = deepcopy(report)
    result = decision_trace(report)
    assert report == before and not result["target_timings_used"]
    entries = result["entries"]
    assert [item["disposition"] for item in entries] == [
        "reference", "risk-rejected", "backend-rejected", "deployed",
        "insufficient-gain", "providers-exhausted", "reference-alias"]
    assert entries[1]["admitted_rank"] == 0 and entries[1]["risk_reason"] == "reversal"
    assert entries[2]["attempts"][0]["reason"] == "changed IR"
    assert entries[5]["scenarios"][0]["partial_evidence"]
    assert entries[5]["scenarios"][0]["gap"] == "budget-exhausted"
    assert json.loads(json.dumps(result, allow_nan=False))["selected"] == [4, 3]


def test_secondary_skip_and_default_restoration():
    r = _report()
    r.update(deployment_action="compiler-default", backend_attempts=r["backend_attempts"][:1],
             wave_secondary=dict(skipped=[dict(key=(4, 3), reason="secondary-ineligible-winner")]),
             fallback_reason="secondary-backend-rejected")
    receipt = decision_trace(r)
    assert receipt["entries"][0]["disposition"] == "default-restored"
    assert receipt["entries"][3]["disposition"] == "secondary-ineligible-winner"
    assert receipt["selected"] is None and receipt["fallback_reason"] == "secondary-backend-rejected"


@pytest.mark.parametrize("length", [16, 40000])
def test_memory_gap_geometry_is_preserved_without_unbounded_payload(length):
    info = dict(operation=4, batch_geometry=dict(packet_order="x" * length))
    raw = dict(failure="requires a proved lane predicate", buffer_concurrency_failure=info)
    result = service_receipt(raw, {}, profile_sha="p", context_sha="c", input_sha="i")
    if length == 16:
        assert result["buffer_concurrency_failure"] == info
    else:
        assert "buffer_concurrency_failure" not in result and result["buffer_geometry_omitted"]

"""Control and resource evidence must remain local to the failed service."""

import pytest

from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog
from triton.backends.hcu.layout_opt.core.receipts import service_receipt
from triton.backends.hcu.layout_opt.core.failures import score_gap


def receipt(raw):
    return service_receipt(raw, ServiceCatalog({}), profile_sha="p", context_sha="c", input_sha="i")


def test_control_status_and_legacy_failure_have_the_same_nonterminal_gap():
    control = dict(status="bounded_incomparable", score_used=False, input_sha256="i",
                   execution_context_sha256="c", failure="opaque control proof detail")
    item = receipt(dict(control_flow_scenarios=control, failure=control["failure"]))
    expected = score_gap("control path or supported value binding could not be proved for every CTA")
    assert item["gap"]["code"] == expected.code == "unproved"
    assert item["gap"]["domain"] == expected.domain == "execution"
    assert not item["gap"]["terminal"] and item["gap"]["detail"] == control["failure"]
    # An independent failure cannot acquire the classification of a nearby diagnostic.
    other = receipt(dict(control_flow_scenarios=control, failure="missing typed semantic service: x"))
    assert other["gap"]["code"] == "missing-price"


def test_budget_evidence_cannot_turn_into_a_time_or_pruning_proof():
    info = dict(schema="repeated-graph-resource-demand-v1", complete_graph_coverage=True,
                conditional_model_only=True, duration_available=False, eligible_for_pruning=False,
                physical_time_claimed=False, stored_tasks=5, template_tasks=5, virtual_task_visits=50,
                positive_resources=2, dominant_resource="issue", dominant_resource_index=0,
                dominant_resource_channels=2, model_resource_lower_bound_ns=4.,
                dominant_resource_busy_channel_ns_lower_bound=8., grid_ctas=10, template_ctas=1,
                proof_work_units=15, proof_work_limit=50)
    gap = dict(domain="budget", stored_tasks=5, virtual_task_visits=50, duration_available=False,
               limit_relaxed=False, limit=20, conditional_resource_demand=info)
    raw = dict(failure="resource interval search budget exceeded", service_gap=gap)
    item = receipt(raw)
    assert item["status"] == "incomplete" and "predicted_ns" not in item
    assert item["gap"]["code"] == "budget-exhausted" and not item["gap"]["terminal"]
    assert item["gap"]["evidence"] == gap
    for field, value in [("duration_available", True), ("complete_graph_coverage", False),
                         ("eligible_for_pruning", True), ("physical_time_claimed", True),
                         ("model_resource_lower_bound_ns", float("nan")), ("proof_work_limit", 14),
                         ("dominant_resource_channels", 1), ("virtual_task_visits", 99)]:
        with pytest.raises(ValueError, match="conditional resource"):
            receipt(dict(raw, service_gap=dict(gap, conditional_resource_demand=dict(info, **{field: value}))))

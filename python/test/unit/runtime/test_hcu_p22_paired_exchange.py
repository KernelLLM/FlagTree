from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.analysis import source_visits
from triton.backends.hcu.layout_opt.core.cost import (
    RESOURCE_ADMISSION_SOURCE, RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_NOMINAL_MARGIN, RESOURCE_UNPRICED_WORK,
)
from triton.backends.hcu.layout_opt.models.exchange import transport_difference
from triton.backends.hcu.layout_opt.policy.portfolio import _missing_exchange_keys
from triton.backends.hcu.layout_opt.policy import width_cost


def arm(width, packets, valu):
    work = [128, packets, 0, valu, 0, 0, 0, 0, 0, 0, 0]
    return dict(width=width, normal_sha256=str(width), regions={"path": work}, totals=work, shared=128)


def test_unpriced_packets_keep_existing_deployment_gate():
    previous = dict(num_warps=2, trial=0, source=RESOURCE_ADMISSION_SOURCE, comparable=False, blocked=False,
                    rejection="resource-comparison-unavailable",
                    resource_rejections=[RESOURCE_NOMINAL_MARGIN, RESOURCE_UNPRICED_WORK])
    before, after = arm(4, 8, 12), arm(2, 6, 8)
    assert width_cost._equal_payload_issue(previous, before, after, 1.) is None
    assert width_cost._unpriced_payload_issue(previous, before, after, 1.) == pytest.approx(8 / 6)
    previous["resource_rejections"].append(RESOURCE_CTA_DEMAND_INCREASE)
    assert width_cost._unpriced_payload_issue(previous, before, after, 1.) is None


def test_width_refine_records_open_transport_without_changing_old_observe_signature(monkeypatch):
    seed = dict(num_warps=4, trial=0, materialized_input_sha256="default")
    candidate = dict(num_warps=2, trial=0, materialized_input_sha256="candidate")
    previous = candidate | dict(source=RESOURCE_ADMISSION_SOURCE, comparable=False, blocked=False,
                                rejection="resource-comparison-unavailable",
                                resource_rejections=[RESOURCE_NOMINAL_MARGIN, RESOURCE_UNPRICED_WORK])
    event = candidate | dict(rejection="missing-reference-cost")
    pool = dict(admitted=[], decisions=[previous], reference=[4, 0])
    report = dict(layout_opt_policy="unified-v2", unified_baseline=seed, unified_rows=[seed, candidate],
                  unified_event_evidence=[event])
    options = SimpleNamespace(num_warps=4, layout_analytic_width_issue=True,
                              layout_analytic_width_secondary=True, layout_execution_context="ctx")

    def observe(row, load, options, grid, native, measure, profile):
        width = row["num_warps"]
        result = arm(4, 8, 12) if width == 4 else arm(2, 6, 8)
        return result | dict(program=[], resident=2, peak=2, issue_requests=width)

    def mix(width, regions):
        return {"path": dict(load=width, store=4, load_bytes=64, store_bytes=64)}

    def closure(native, module, row, context):
        assert module is row
        return row["num_warps"]

    monkeypatch.setattr(width_cost, "_observe", observe)
    monkeypatch.setattr(width_cost, "_issue_mix", mix)
    monkeypatch.setattr(width_cost, "physical_profile", lambda _: {"partitions": 2})
    monkeypatch.setattr(source_visits, "normal_transport_closure", closure)
    monkeypatch.setattr(transport_difference, "compare",
                        lambda _, __, left, right, profile: dict(widths=[left, right]))
    assert width_cost.refine(pool, report, options, (4, 1, 1), None, lambda row: (row, None), None) is pool
    check, = report["width_cost"]["issue_read_checks"]
    assert check["transport"]["widths"] == [4, 2]
    assert check["pressure_ratio"] == pytest.approx(8 / 6)
    assert not check["decision_authority"]


def test_transport_prices_keep_issue_and_dependency_separate(monkeypatch):
    before, after = arm(4, 8, 12), arm(2, 6, 8)

    def transport(closure, profile, parts, shared, *, allow_explicit_intervals):
        return {"path": [dict(bounds=[dict(issue_ns=parts, dependency_ns=2 * parts)] * 2,
                              possible_membar_sites=1)]}

    monkeypatch.setattr(transport_difference, "scoped_transport", transport)
    profile = dict(partitions=4, parameters=dict(barrier_latency=5))
    closure = dict(available=True, analysis_clone_only=True, schema="bounded-shared-transport-closure")
    result = transport_difference.compare(before, after, closure, closure, profile)
    assert result["regions"]["path"]["issue_ns"]["delta"] == (2., 2.)
    assert result["regions"]["path"]["dependency_ns"]["delta"] == (-1., 9.)
    assert not result["decision_authority"]
    bad = transport_difference.compare(before, after, closure, closure | dict(input_sha256="wrong"), profile)
    assert bad["unavailable"] == "unbound-normal-transport"


def test_uncovered_exchange_is_same_width_abi_bound_and_shared_allocation_nonincreasing():
    rows = [
        dict(num_warps=w, trial=t, physical_input_sha256=f"normal{w}{t}",
             normal_ttgir_sha256=f"abi{w}{t}", materialized_input_sha256=f"input{w}{t}")
        for w, t in ((4, 0), (4, 1), (4, 2), (2, 0), (4, 3), (4, 4))
    ]
    scores = [row | dict(failure="incomplete-normal-transport-closure",
                         normal_lds_capacity=dict(available=True, allocated_bytes=128,
                                                  normal_sha256=row["physical_input_sha256"],
                                                  normal_with_abi_sha256=row["normal_ttgir_sha256"]))
              for row in rows]
    scores[2]["normal_lds_capacity"]["normal_with_abi_sha256"] = "different"
    scores[4]["normal_lds_capacity"]["allocated_bytes"] = 256
    scores[5]["normal_lds_capacity"]["allocated_bytes"] = 0
    report = dict(layout_opt_policy="unified-v2", fixed_program_sha256="fixed",
                  frozen_logical_lineage=dict(layout_only=True, fixed_program_sha256="fixed"),
                  unified_baseline=rows[0], unified_rows=rows)
    resource = dict(evidence=dict(reason="missing-compared-default"), scores=scores)
    pool = dict(decisions=[row | dict(source="unified-event-calendar", rejection="missing-reference-cost",
                                     blocked=False, admitted=False, comparable=False) for row in rows[1:]])
    assert _missing_exchange_keys(report, resource, pool) == {(4, 1), (4, 4)}
    pool["decisions"][0]["blocked"] = True
    assert _missing_exchange_keys(report, resource, pool) == {(4, 4)}
    del scores[0]["normal_lds_capacity"]["allocated_bytes"]
    assert _missing_exchange_keys(report, resource, pool) == set()

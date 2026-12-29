"""P5 keeps candidate generation and the final deployment boundary unchanged."""
from copy import deepcopy
from itertools import permutations

import pytest

from triton.backends.hcu.layout_opt.core.cost import DIRECTION_ADMISSION, SECONDARY_ADMISSION
from triton.backends.hcu.layout_opt.policy import decision as d, qualification as q, risk
from triton.backends.hcu.layout_opt.policy.dispatch import WaveProposal, secondary_request


def fixture(ratio=1.06):
    def row(w, i, duration, path, tasks):
        stem = f"w{w}t{i}"
        coverage = dict(schema="layout-service-receipt-v1", status="scheduled", context_sha256="ctx",
                        profile_sha256="nominal", input_sha256=stem, memory=dict(partial=False),
                        scheduled_tasks=tasks, time_unit="ns")
        s = dict(profile_sha256="nominal", predicted_ns=duration, critical_path_ns=path,
                 resource_demand_ns=60, partition_placement=dict(grid_ctas=32), service_tasks=tasks,
                 service_receipt=coverage)
        return dict(num_warps=w, trial=i, materialized_input_sha256=stem + "mat", physical_input_sha256=stem,
                    normal_ttgir_sha256=stem + "abi", input_sha256=stem + "early", scenarios=[s])

    base, arm = row(4, 0, 100 * ratio, 98, 52), row(2, 3, 100, 94, 28)
    ref = dict(normal_sha256=base["physical_input_sha256"], normal_with_abi_sha256=base["normal_ttgir_sha256"])
    bind = dict(normal_sha256=arm["physical_input_sha256"], normal_with_abi_sha256=arm["normal_ttgir_sha256"],
                reference=ref)
    arm["ordinary_event_binding"] = bind
    item = dict(num_warps=2, trial=3, source=q.EVENT, materialized_input_sha256=arm["materialized_input_sha256"],
                comparable=True, blocked=True, rejection=q.MARGIN, conservative_speedup=ratio, admitted=False,
                ordinary_event_binding=bind, scenario_speedups={"nominal": ratio})
    checked = deepcopy(item) | dict(admitted=True, blocked=False, rejection=None)
    report = dict(fixed_program_sha256="program", layout_opt_policy=d.UNIFIED_V2, unified_baseline=base,
                  initial_num_warps=4, unified_profiles=["nominal"], unified_rows=[base, arm],
                  frozen_logical_lineage=dict(layout_only=True), unified_minimum_speedup=1.1,
                  unified_event_evidence=[item], event_domain_checks=[checked])
    pool = dict(reference=[4, 0], decisions=[item], admitted=[], admitted_sha256="unpriced",
                reference_identity=ref | dict(input_sha256=base["input_sha256"],
                                              materialized_input_sha256=base["materialized_input_sha256"]))
    d.begin(report)
    return report, pool


def test_single_pass_no_trial_whitelist_and_no_new_backend_path():
    report, pool = fixture()
    checked, = report.pop("event_domain_checks")
    q.collect_domains(report, lambda a, b, floor: checked if floor == DIRECTION_ADMISSION else None)
    result = d.resolve(report, pool)
    item, = result["admitted"]
    review, = report["decision_authority"]["reviews"]
    assert review["rule"] == q.SUPPORTED and review["support"]["eligible"]
    assert review["minimum_speedup"] == pytest.approx(1.06)
    assert report["unified_minimum_speedup"] == 1.10
    assert result == d.resolve(report, result)
    assert secondary_request(report) is None
    report["wave_risk"] = {"retained": []}
    with pytest.raises(ValueError):
        d.seal(report, [item])
    report["wave_risk"] = {"retained": [[2, 3]]}
    d.seal(report, [item])
    d.require_permit(report, WaveProposal.priced(item))
    with pytest.raises(ValueError):
        d.require_permit(report, WaveProposal.priced(item | {"admission_rule": "primary"}))


@pytest.mark.parametrize("change", [
    dict(critical_path_ns=99), dict(resource_demand_ns=96), dict(resource_demand_ns=float("inf")),
    dict(resource_demand_ns=False), dict(critical_path_ns=98), dict(calendar_demand_pruned=False),
    dict(service_tasks=53), dict(failure="gap"), dict(deployment_ineligible_reasons=["new-gap"]),
    dict(partition_placement=dict(grid_ctas=32, hard_veto=True)), dict(partition_placement={}),
    dict(predicted_ns=103), dict(profile_sha256="foreign"),
])
def test_no_single_weak_signal(change):
    report, pool = fixture()
    right = report["unified_rows"][1]["scenarios"][0]
    right.update(change)
    right["service_receipt"]["scheduled_tasks"] = right["service_tasks"]
    assert not d.resolve(report, pool)["admitted"]


@pytest.mark.parametrize("change", [
    dict(context_sha256="wrong"), dict(profile_sha256="wrong"), dict(input_sha256="wrong"),
    dict(memory=dict(partial=True)), dict(memory={}), dict(time_unit="seconds"),
    dict(status="incomplete"), dict(scheduled_tasks=21), dict(buffer_domain=dict(warnings=["new"])),
])
def test_reject_unmatched_service_receipts(change):
    report, pool = fixture()
    report["unified_rows"][1]["scenarios"][0]["service_receipt"].update(change)
    assert not d.resolve(report, pool)["admitted"]


@pytest.mark.parametrize("change", [
    dict(blocked=True), dict(rejection="scan"), dict(admitted=False), dict(conservative_speedup=1.4),
    dict(scenario_speedups={"wrong": 1.06}), dict(materialized_input_sha256="x"),
    dict(ordinary_event_binding={}), dict(width_candidate_abi="different"), dict(source=d.WIDTH),
])
def test_reject_changed_or_failed_renewal(change):
    report, pool = fixture()
    report["event_domain_checks"][0].update(change)
    assert not d.resolve(report, pool)["admitted"]


def test_no_repricing_without_a_bound_renewal_or_after_a_rejection():
    for extra in (dict(event_domain_checks=[]), dict(wave_risk={"removed": [[2, 3]]}),
                  dict(backend_attempts=[{}]), dict(unified_profiles=["nominal", "extra"]),
                  dict(frozen_logical_lineage={"layout_only": False})):
        report, pool = fixture()
        report.update(extra)
        assert not d.resolve(report, pool)["admitted"]
    for x in (1, 0.99, float("inf")):
        report, pool = fixture(x)
        assert not d.resolve(report, pool)["admitted"]


def test_primary_precedes_supported_in_both_input_orders():
    report, pool = fixture()
    strong = dict(num_warps=4, trial=2, source="calibrated", whole_kernel_time=True,
                  materialized_input_sha256="other", conservative_speedup=1.2,
                  scenario_speedups={"nominal": 1.2}, admitted=True, comparable=True, blocked=False)
    report["unified_rows"].append(dict(num_warps=4, trial=2, materialized_input_sha256="other",
                                      normal_ttgir_sha256="other-abi", physical_input_sha256="other-normal"))
    for peers in permutations(pool["decisions"] + [strong]):
        result = d.resolve(report, pool | dict(decisions=list(peers), admitted=[strong]))
        assert result["admitted"][0] == strong
        assert result["admitted"][1]["admission_rule"] == q.SUPPORTED
        assert sum(p["admitted"] for p in result["decisions"]) == 2


def test_calibrated_counterexample_needs_the_same_bound_pair():
    report, pool = fixture()
    peer = dict(num_warps=2, trial=3, source="phase", materialized_input_sha256="w2t3mat", comparable=True,
                normal_pair=dict(reference="w4t0abi", candidate="w2t3abi"), calibration_sha256="cal",
                baseline_normal_sha256="w4t0", normal_projection_sha256="w2t3", rejection="below-adoption-margin",
                conservative_speedup=0.8, scenario_speedups={"other": 0.8})
    report["registered_evidence"] = {"calibrated_comparisons": {"phase": [peer, peer]}}
    assert not d.resolve(report, pool)["admitted"]
    assert report["decision_authority"]["reviews"][0]["conflicts"] == ["phase"]
    peer["normal_pair"]["candidate"] = "wrong"
    assert d.resolve(report, pool)["admitted"]


def test_joint_evidence_uses_intersection_and_no_vote_count():
    item = dict(source="one", basis="service", scope="matched", scenario_speedups={"a": 1.8})
    p = dict(item, source="two", comparable=True, calibration_sha256="cal", conservative_speedup=1.2)
    info = dict(qualified=True, minimum_speedup=1.6)
    q.reconcile(info, item, [p, p, p | dict(source="other", scope="different", conservative_speedup=1.01)])
    assert info["minimum_speedup"] == 1.2 and info["common_basis_checks"] == ["two"]
    q.reconcile(info, item, [p | dict(source="three", conservative_speedup=1.09)])
    assert info["qualified"] and info["minimum_speedup"] == 1.09
    q.reconcile(info, item, [p | dict(source="four", conservative_speedup=1.0)])
    assert info["qualified"] is False


def test_noncritical_demand_may_grow_but_new_packet_waits_require_count_guard():
    report, pool = fixture()
    a, b = [row["scenarios"][0] for row in report["unified_rows"]]
    b["resource_demand_ns"] = 81
    a["service_receipt"]["buffer_domain"] = dict(counts=dict(primary_bytes=80, replica_bytes=160,
                                                           wave_packets=16, wave_batches=16))
    counts = dict(primary_bytes=80, replica_bytes=0, wave_packets=12, wave_batches=8)
    b["service_receipt"]["buffer_domain"] = dict(warnings=[q.PACKETS], counts=counts)
    assert d.resolve(report, pool)["admitted"]
    for change in (dict(wave_packets=18), dict(replica_bytes=160), dict(primary_bytes=96), dict(wave_batches=13)):
        old = counts.copy()
        counts.update(change)
        assert not d.resolve(report, pool)["admitted"]
        counts.update(old)


def test_weak_quote_faces_reversal_even_below_the_primary_threshold():
    report, pool = fixture()
    approved = d.resolve(report, pool)["admitted"]
    view = dict(comparable=True, supply_comparable=True, envelope_speedup=0.95,
                reasons=["per-CTA-demand-increases", "shared-scenarios-regression"],
                scenarios={"nominal": .98, "eight-trip": .93})
    kept, removed = risk.filter_queue(approved, {}, {(2, 3): view}, "reserve-service",
                                      eligibility=SECONDARY_ADMISSION.minimum_speedup, service={(2, 3): 1.07})
    assert not kept and removed[0]["reason"] == risk.REVERSAL

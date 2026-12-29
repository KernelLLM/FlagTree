"""Workload summaries never stand in for paired whole-return evidence."""
from copy import deepcopy

from test_hcu_joint_calendar import workload
from test_hcu_p5_qualification import fixture, q
from triton.backends.hcu.layout_opt.core.profiles import MODEL_VERSION, STAGE
from triton.backends.hcu.layout_opt.core.receipts import service_receipt
from triton.backends.hcu.layout_opt.models.memory import paired_service
from triton.backends.hcu.layout_opt.scheduling.calendar_trace import reconcile
from triton.backends.hcu.layout_opt.scheduling.service_coverage import observe_traced


WORKLOAD = "unvalidated-workload-geometry-prices"


def _bind_arm(raw, row):
    raw.update(schema="early-analytic-score-v1", score_available=True, available=True, time_unit="ns",
               pipeline_stage=STAGE, model_version=MODEL_VERSION, learned_model_used=False,
               ISA_instructions_counted=False, target_candidate_timings_used=False, passes_executed=0,
               input_sha256=row["physical_input_sha256"], execution_context_sha256="ctx",
               profile_payload_sha256="nominal", semantic_coverage={}, resource_demand_lower_bound_ns=2.,
               critical_path_lower_bound_ns=raw["predicted_kernel_time_ns"])
    raw["global_buffer_linear_pricing"]["deployment_eligible"] = False
    domain = raw["buffer_service_domain_diagnostics"]
    domain.update(schema="gfx936-buffer-service-domain-diagnostics-v1", diagnostic_only=True,
                  score_changed=False, target_candidate_timings_used=False)
    memory, = domain["operations"]
    memory["packet_wait"].update(whole_result_wave_batches=1, uniform_packet_progress_wave_batches=0,
                                 backend_wait_groups_known=False, packet_timing_measured=False,
                                 hardware_queue_capacity_claimed=False)
    memory["cross_cta_read_reuse"] = dict(status="single-cta", hardware_cache_hits_claimed=False,
                                         cache_supply_price_qualified=False)
    receipt = service_receipt(raw, None, profile_sha="nominal", context_sha="ctx", input_sha=raw["input_sha256"])
    point, = row["scenarios"]
    point.update(coverage=raw["semantic_coverage"], partition_placement=dict(grid_ctas=1), task_budget=100,
                 service_tasks=raw["service_task_count"], service_receipt=receipt,
                 deployment_ineligible_reasons=raw["deployment_ineligible_reasons"],
                 predicted_ns=raw["predicted_kernel_time_ns"], critical_path_ns=raw["critical_path_lower_bound_ns"],
                 resource_demand_ns=raw["resource_demand_lower_bound_ns"])
    raw["calendar_trace_binding"] = reconcile(raw, point, row, None, profile_sha="nominal", context_sha="ctx",
                                               grid=1, wave_size=64, version=MODEL_VERSION)


def _pair(*, reference_workload=True, warnings=True, extra_warning=None):
    report, _ = fixture()
    base, candidate = report["unified_rows"]
    item, = report["unified_event_evidence"]
    checked, = report["event_domain_checks"]
    base["num_warps"] = candidate["num_warps"] = item["num_warps"] = checked["num_warps"] = 1
    after, rates = workload()
    before = deepcopy(after)
    if not reference_workload:
        layer = before["global_buffer_linear_pricing"]
        layer["batches"][0].update(method="same-work", pricing_level="strict")
        layer["workload_wave_batches"] = 0
    for raw, active in ((before, reference_workload), (after, True)):
        raw["buffer_service_domain_diagnostics"]["warnings"] = [WORKLOAD] if active and warnings else []
    if extra_warning:
        after["buffer_service_domain_diagnostics"]["warnings"].append(extra_warning)

    # The reference does extra ordinary work after the same physical load.
    # It remains substantially slower over the entire frozen anchor box.
    label = "cta0:w0:2:arith.addi"
    before["service_graph"]["tasks"].append(dict(id=2, label=label, latency_ns=30., dependencies=[1],
                                                 services=[], holds=[]))
    before["schedule"]["tasks"].append(dict(id=2, label=label, start_ns=10., finish_ns=40.,
                                             duration_ns=30., reservations=[]))
    before["schedule"]["makespan_ns"] = before["predicted_kernel_time_ns"] = 40.
    before["cta_assignments"][0]["end_task"] = 2
    before["service_task_count"] = 3
    for raw, row in ((before, base), (after, candidate)):
        _bind_arm(raw, row)
    for proposal in (item, checked):
        proposal.update(admitted=True, blocked=False, rejection=None, conservative_speedup=4.,
                        scenario_speedups={"nominal": 4.})
    return report, item, before, after, rates


def _corroborate(report, item):
    return q.corroborate(report, *report["unified_rows"], item, report["event_domain_checks"][0])


def _collect(report, before, after, rates):
    proof = paired_service.compare(observe_traced(before, rates, upper=False), observe_traced(after, rates, upper=True))
    q.collect_changed_services(report, lambda *_: proof)
    return proof


def test_identical_workload_summary_needs_paired_bounds_for_distinct_normal():
    report, item, before, after, rates = _pair()
    old, new = (row["scenarios"][0] for row in report["unified_rows"])
    assert old["service_receipt"]["memory"] == new["service_receipt"]["memory"]
    assert old["service_receipt"]["input_sha256"] != new["service_receipt"]["input_sha256"]
    assert q.changed_service(old, new)
    assert not _corroborate(report, item)["eligible"]
    assert _collect(report, before, after, rates)["eligible"]
    assert _corroborate(report, item)["eligible"]


def test_new_workload_warning_can_be_discharged_by_bound_return_boxes():
    report, item, before, after, rates = _pair(reference_workload=False)
    assert not _corroborate(report, item)["eligible"]
    proof = _collect(report, before, after, rates)
    assert proof["eligible"] and proof["candidate"]["batch_boxes"]
    assert WORKLOAD in proof["covered_limits"]
    assert _corroborate(report, item)["eligible"]


def test_workload_limit_requires_boxes_on_the_bound_normal_trace():
    report, item, before, after, rates = _pair(reference_workload=False)
    candidate = _collect(report, before, after, rates)["candidate"]
    assert _corroborate(report, item)["eligible"]

    binding = candidate["trace_binding"]
    for field in ("input_sha256", "abi_sha256", "context_sha256", "profile_sha256"):
        original = binding[field]
        binding[field] = "other"
        assert not _corroborate(report, item)["eligible"]
        binding[field] = original

    candidate["batch_boxes"] = {}
    assert not _corroborate(report, item)["eligible"]


def test_other_unproved_buffer_assumptions_still_veto_workload_service():
    report, item, before, after, rates = _pair(reference_workload=False,
                                              extra_warning="cross-cta-equal-address-groups-cache-supply-unvalidated")
    assert not _collect(report, before, after, rates)["eligible"]
    assert not _corroborate(report, item)["eligible"]


def test_workload_method_requires_paired_bounds_even_without_warning():
    report, item, before, after, rates = _pair(warnings=False)
    assert not _corroborate(report, item)["eligible"]
    assert _collect(report, before, after, rates)["eligible"]
    assert _corroborate(report, item)["eligible"]

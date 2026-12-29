"""Adversarial checks for paired anchors, joint prices and final authority."""
from copy import deepcopy

import pytest

from test_hcu_bound_mem_service import layer
from test_hcu_memory_service_p18 import RATES, arm, service
from test_hcu_p5_qualification import fixture, q, d


def workload():
    candidate = arm(5., [5.])
    layer(candidate, [(1, False)])
    item, = candidate["buffer_service_domain_diagnostics"]["operations"]
    item.update(lane_bytes_min=2, lane_bytes_max=2)
    candidate.update(profile_payload_sha256="paid", execution_context_sha256="ctx")
    tariff = candidate["global_buffer_linear_pricing"]
    batch, = tariff["batches"]
    batch.update(lane_bytes=2, wave=0, geometry="regular")
    anchor = dict(packets=1, lane_bytes=2, direction="load", waves_per_cta=1)
    table = dict(source=tariff["source"], cases=[
        dict(anchor, issue_ns=1., completion_ns=3.),
        dict(anchor, issue_ns=3., completion_ns=7.),
        dict(anchor, direction="store", issue_ns=50., completion_ns=100.)])
    return candidate, dict(RATES, buffer_concurrency=table)


def test_component_enclosure_and_missing_anchor():
    candidate, rates = workload()
    bound = service.observe(candidate, rates, upper=True)
    assert bound["batch_boxes"][1]["issue_ns"] == [1., 3.]
    assert bound["batch_boxes"][1]["residual_ns"] == [2., 4.]
    assert bound["endpoint_ns"] == 14.
    assert not bound["open_batch_tasks"]
    rates["buffer_concurrency"]["cases"] = rates["buffer_concurrency"]["cases"][-1:]
    open_arm = service.observe(candidate, rates, upper=True)
    assert open_arm["open_batch_tasks"] and open_arm["batch_gap"] == "missing-batch-anchor"


def test_no_sensitivity_or_mixed_width_shortcut():
    candidate, rates = workload()
    candidate["global_buffer_linear_pricing"]["sensitivity"] = {"diagnostic_only": True}
    assert service.observe(candidate, rates, upper=True)["open_batch_tasks"]
    candidate["global_buffer_linear_pricing"].pop("sensitivity")
    candidate["buffer_service_domain_diagnostics"]["operations"][0]["lane_bytes_min"] = 1
    assert service.observe(candidate, rates, upper=True)["open_batch_tasks"]


def endpoint(upper, first, second):
    return dict(physical_domain={"wave_packet_ns": 2., "grid_ctas": 32}, direction_sites=[(1, "load")],
                external_price_sha256="", wave_packets=1, wave_batches=1,
                projected_segments=1, device_link_busy_ns=2., open_batch_tasks={},
                endpoint_ns=(max if upper else min)(first, second), serialized_upper_ns=1000.,
                issue_windows=[dict(lo=0., hi=1., endpoint_ns=first), dict(lo=1., hi=2., endpoint_ns=second)])


def test_joint_windows_never_cross_different_prices_or_skip_interior():
    left, right = endpoint(False, 10., 18.), endpoint(True, 9., 15.)
    proof = service.compare(left, right)
    assert proof["eligible"] and proof["delta_lower_ns"] == 1. and proof["independent_lower_ns"] == -5.
    for window in (left, right):
        bad = deepcopy(window)
        bad["issue_windows"][1]["lo"] = 1.1
        assert not service.compare(left, bad)["eligible"]
    assert not service.compare(left, endpoint(True, 10.00000001, 15.))["eligible"]


def proposal(a=10., b=15., *, marginal=False):
    report, pool = fixture(1.04)
    item = pool["decisions"][0]
    if not marginal:
        item.update(admitted=True, blocked=False, rejection=None)
    for i, row in enumerate(report["unified_rows"]):
        point, = row["scenarios"]
        point["service_receipt"].update(assumed_parameters=True, buffer_domain=dict(
            counts=dict(primary_bytes=16, replica_bytes=0, wave_packets=1+i, wave_batches=1)))
    proof = service.compare(endpoint(False, 10., 18.), endpoint(True, a, b))
    q.collect_changed_services(report, lambda *_: proof)
    d.begin(report)
    return report, pool


@pytest.mark.parametrize("marginal", [False, True])
def test_calendar_weak_only_at_final_stage(marginal):
    report, pool = proposal(marginal=marginal)
    strict = d.resolve(report, pool)
    assert not strict["admitted"]
    final = d.finish(report, strict)
    chosen, = final["admitted"]
    assert chosen["source"] == d.EVENT and chosen["admission_rule"] == d.WEAK
    assert chosen["direction_only"] and report["decision_authority"]["reviews"][0]["minimum_speedup"] is None


@pytest.mark.parametrize("mode", ["all-zero", "loss", "stale", "risk", "interrupted", "tamper"])
def test_calendar_no_permit_on_any_uncovered_domain(mode):
    report, pool = proposal(10.1 if mode == "loss" else 10., 18. if mode == "all-zero" else 15.)
    strict = d.resolve(report, pool)
    point = report["event_changed_service_checks"][0]["profiles"][0]
    if mode == "risk":
        report["wave_risk"] = {"removed": [[2, 3]]}
    elif mode == "stale":
        point["candidate"]["abi_sha256"] = "other"
    elif mode == "interrupted":
        report["backend_attempts"] = [{"accepted": False}]
    elif mode == "tamper":
        point["proof"]["rate_windows"][0]["candidate_upper_ns"] -= 1.
    assert not d.finish(report, strict)["admitted"]


def test_residency_preflight_preserves_all_possible_tail_windows():
    from triton.backends.hcu.layout_opt.models.memory.resident_bounds import preflight
    rates = dict(RATES, grid_ctas=11, compute_units=3, max_ctas_per_cu=4, max_waves_per_cu=8)
    result = preflight({"num_warps": 4}, rates)
    assert not result["eligible"]
    a, b = result["possible_rounds"]
    assert a["full_resident_rounds"] == 3 and a["tail_ctas"] == 2
    assert b["full_resident_rounds"] == 1 and b["tail_ctas"] == 5
    assert preflight({"num_warps": 8}, rates) is None

"""Placement intervals retain uncertainty in a fully priced service graph."""

from types import SimpleNamespace

from triton.backends.hcu.layout_opt.core.cost import DEFAULT_ADMISSION
from triton.backends.hcu.layout_opt.core.profiles import UNIFIED_V2
from triton.backends.hcu.layout_opt.models.partition_placement import (
    PLACEMENT_BOUNDS, UNRESOLVED, placement_bounds, placement_comparison, placement_scope,
)


def resource(name, busy, channels=1):
    return dict(resource=name, busy_channel_ns=busy, channels=channels, demand_lower_bound_ns=busy / channels)


def test_partition_bounds_conserve_work_and_allow_concentrated_placement():
    point = dict(predicted_ns=100, critical_path_ns=8, resource_demand_ns=30, valu_partition_demand_ns=30,
                 partition_placement=placement_scope(1, 160, 80, 4, 30))
    raw = dict(time_unit="ns", compute_partitioning=dict(count=4, pipelines=["valu"]),
               resource_demands=[resource("cu0:partition0:valu", 18), resource("cu0:partition2:valu", 30),
                                 resource("cu79:partition0:valu", 10), resource("cu79:dispatch", 4)])
    local = placement_bounds(raw, point)
    assert local["valu_issue_lower_ns"] == 12
    assert local["valu_issue_upper_ns"] == 48
    assert local["lower_ns"] == 12
    assert local["upper_ns"] == 158
    assert local["complete_pure_work"] is False
    assert local["cu_local"] is True
    assert point["partition_placement"]["gap"] == UNRESOLVED

    raw["resource_demands"].append(resource("device:memory", 32, channels=2))
    shared = placement_bounds(raw, point)
    assert shared["lower_ns"] == 16
    assert shared["upper_ns"] == 158
    assert shared["cu_local"] is False

    raw["resource_demands"][0]["busy_channel_ns"] = 1
    assert placement_bounds(raw, point) is None


def scenario_row(width, lower, upper):
    binding = dict(normal_sha256=f"normal-w{width}", normal_with_abi_sha256=f"abi-w{width}")
    scenarios = []
    for i in range(6):
        scope = placement_scope(width, 160, 80, 4, 100)
        scope["bounds"] = dict(method=PLACEMENT_BOUNDS, lower_ns=lower, upper_ns=upper, complete_pure_work=True)
        receipt = dict(input_sha256=binding["normal_sha256"], context_sha256="ctx",
                       profile_sha256=f"profile-{i}", status="scheduled", exchange=dict(geometries=0),
                       memory=dict(mode="workload-v1", wave_batches={}, partial=False))
        scenarios.append(dict(profile_sha256=receipt["profile_sha256"], partition_placement=scope,
                              service_receipt=receipt))
    return dict(num_warps=width, materialized_input_sha256=f"materialized-w{width}",
                ordinary_event_binding=binding, scenarios=scenarios)


def evaluator():
    return SimpleNamespace(policy=UNIFIED_V2, has_partition_issue_bounds=True, grid=(160, 1, 1), context_sha="ctx",
                           profiles=[(None, f"profile-{i}", None) for i in range(6)])


def test_placement_comparison_uses_weakest_verified_endpoint():
    reference = scenario_row(4, 200, 240)
    candidate = scenario_row(1, 60, 140)
    evidence = {}
    before, after, audit = placement_comparison(reference, candidate, evaluator(), DEFAULT_ADMISSION,
                                                 diagnostics=evidence)
    assert (before.primary_ns, after.primary_ns) == (200, 140)
    assert audit["weakest"] == 200 / 140
    assert audit["whole_kernel_time"] is False
    assert audit["diagnostic_only"] is False

    candidate["scenarios"][-1]["partition_placement"]["bounds"]["upper_ns"] = 205
    assert placement_comparison(reference, candidate, evaluator(), DEFAULT_ADMISSION, diagnostics=evidence) is None
    assert evidence["partition_placement_comparison"]["weakest"] == 200 / 205

    candidate["scenarios"][-1]["service_receipt"]["input_sha256"] = "different-normal"
    assert placement_comparison(reference, candidate, evaluator(), DEFAULT_ADMISSION, diagnostics={}) is None


def test_placement_bounds_do_not_erase_memory_limit_or_physical_veto():
    reference = scenario_row(4, 200, 240)
    candidate = scenario_row(1, 60, 140)
    candidate["scenarios"][0]["deployment_ineligible_reasons"] = ["buffer-mixed-resident-cta-windows"]
    evidence = {}
    assert placement_comparison(reference, candidate, evaluator(), DEFAULT_ADMISSION, diagnostics=evidence) is None
    assert evidence["partition_placement_comparison"]["remaining_limits"] == ["buffer-mixed-resident-cta-windows"]
    assert evidence["partition_placement_comparison"]["diagnostic_only"]

    candidate["scenarios"][0]["partition_placement"]["hard_veto"] = True
    evidence = {}
    assert placement_comparison(reference, candidate, evaluator(), DEFAULT_ADMISSION, diagnostics=evidence) is None
    assert not evidence


def test_omitted_work_is_not_free():
    reference = scenario_row(4, 200, 240)
    candidate = scenario_row(1, 60, 140)
    candidate["scenarios"][0]["partition_placement"]["bounds"]["complete_pure_work"] = False
    evidence = {}
    assert placement_comparison(reference, candidate, evaluator(), DEFAULT_ADMISSION, diagnostics=evidence) is None
    assert "unverified-pure-work" in evidence["partition_placement_comparison"]["remaining_limits"]

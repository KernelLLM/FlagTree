"""Evidence authority: unknown services cannot acquire a global veto or a free price."""

from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.core.cost import (
    RESOURCE_ADMISSION_SOURCE, RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_ENVELOPE_REGRESSION,
    RESOURCE_UNPRICED_WORK, RESOURCE_LOST_RESIDENT_WAVES, SECONDARY_ADMISSION,
)
from triton.backends.hcu.layout_opt.core.profiles import UNIFIED_V2
from triton.backends.hcu.layout_opt.policy.authority import matrix_review, width_authority
from triton.backends.hcu.layout_opt.policy.eligibility import MULTIPLE_RESIDENT_ROUNDS, applicability
from triton.backends.hcu.layout_opt.policy.window_evidence import window_comparison
from triton.backends.hcu.layout_opt.policy.dispatch import secondary_event_keys
from triton.backends.hcu.layout_opt.policy.risk import _service_checks, filter_queue, service_advantage
from triton.backends.hcu.layout_opt.models.partition_placement import placement_scope
from triton.backends.hcu.layout_opt.scheduling.evaluator import event_evidence


def matrix_inputs():
    previous = dict(source=RESOURCE_ADMISSION_SOURCE, comparable=True, admitted=False, blocked=True,
                    num_warps=8, trial=0, materialized_input_sha256="m", rejection=RESOURCE_ENVELOPE_REGRESSION,
                    resource_rejections=[RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_ENVELOPE_REGRESSION,
                                         RESOURCE_UNPRICED_WORK])
    event = dict(source="unified-event-calendar", rejection="missing-reference-cost", blocked=False,
                 materialized_input_sha256="m", comparable=False, admitted=False, num_warps=8, trial=0)
    arm = dict(program=[["dot"]], width=8, normal_sha256="n", normal_with_abi_sha256="a")
    return [UNIFIED_V2, previous, event, dict(arm, width=4), arm, 1.3]


def test_conditional_widening_can_be_reviewed_without_erasing_prior_rejection():
    args = matrix_inputs()
    assert width_authority(args[1]) == "matrix-proxy"
    assert matrix_review(*args)
    assert args[1]["blocked"] and not args[1]["admitted"]


@pytest.mark.parametrize("slot,patch", [
    (0, "unified-v1"), (1, dict(trial=1)), (1, dict(admitted=True)), (1, dict(whole_kernel_time=True)),
    (1, dict(resource_rejections=[RESOURCE_ENVELOPE_REGRESSION])),
    (1, dict(resource_rejections=[RESOURCE_UNPRICED_WORK, RESOURCE_ENVELOPE_REGRESSION,
                                 RESOURCE_LOST_RESIDENT_WAVES])),
    (1, dict(resource_rejections=[RESOURCE_UNPRICED_WORK, RESOURCE_ENVELOPE_REGRESSION, "backend-error"])),
    (2, dict(materialized_input_sha256="other")), (2, dict(comparable=True)), (2, dict(blocked=True)),
    (3, dict(program=[])), (4, dict(width=2)), (4, dict(normal_with_abi_sha256=None)),
    (5, 1.10), (5, float("nan")),
])
def test_conditional_widening_fails_closed(slot, patch):
    args = matrix_inputs()
    args[slot] = args[slot] | patch if isinstance(patch, dict) else patch
    assert not matrix_review(*args)


def window_inputs(mixed=False, gain=1.2):
    profiles = [(None, str(i), None) for i in range(6)]
    evaluator = SimpleNamespace(policy=UNIFIED_V2, profiles=profiles, grid=(20, 8), context_sha="ctx",
                                has_partition_issue_bounds=True, partitions=4, compute_units=80,
                                partition_saturated_single_cta=False)
    limits = ["buffer-mixed-resident-cta-windows" if mixed else MULTIPLE_RESIDENT_ROUNDS]

    def point(i, width, base):
        receipt = dict(status="scheduled", input_sha256=str(width), profile_sha256=str(i), scheduled_tasks=200,
                       context_sha256="ctx", deployment_limits=limits,
                       memory=dict(partial=False, proof_sha256="mem", mode="workload-v1"),
                       exchange=dict(scenario="legacy" if i < 3 else "wave-only", geometries=0,
                                     capacity_bound=False, proof_sha256="x"))
        if mixed:
            receipt["buffer_domain"] = dict(operations=3, counts=dict(
                primary_bytes=512, replica_bytes=0, known_repeated_reference_bytes=0))
        return dict(service_receipt=receipt, deployment_ineligible_reasons=limits, profile_sha256=str(i),
                    partition_placement=placement_scope(width, 160, 80, 4, 40),
                    resource_demand_ns=60, valu_partition_demand_ns=40, predicted_ns=100 * gain if base else 100,
                    critical_path_ns=(115 if mixed else 70) if base else 50)

    def row(width, base):
        return dict(num_warps=width, trial=0, materialized_input_sha256=str(width), input_sha256=str(width),
                    scenarios=[point(i, width, base) for i in range(6)])

    return row(2 if mixed else 8, True), row(4, False), evaluator


def test_conditional_calendar_is_pair_local_and_supports_nonseed():
    base, row, ev = window_inputs()
    row["trial"] = 2
    for point in base["scenarios"]:
        limits = [MULTIPLE_RESIDENT_ROUNDS, "layout-exchange-cu-capacity-sensitivity-unvalidated"]
        point["deployment_ineligible_reasons"] = limits
        point["service_receipt"]["deployment_limits"] = limits
        point["service_receipt"]["exchange"]["geometries"] = 2
    result = event_evidence(base, row, ev)
    assert result["admitted"] and not result["whole_kernel_time"]
    assert result["window_comparison"]["scope"] == "matched-resident-rounds"
    assert result["conservative_speedup"] == pytest.approx(1.2)
    assert all(applicability(p) for p in base["scenarios"] + row["scenarios"])


def test_narrow_conditional_proposal_must_use_existing_secondary():
    base, row, ev = window_inputs(gain=1.06)
    first = event_evidence(base, row, ev)
    assert not first["admitted"]
    assert secondary_event_keys(dict(initial_num_warps=8, unified_cost=dict(decisions=[first]))) == [(4, 0)]
    assert event_evidence(base, row, ev, admission=SECONDARY_ADMISSION)["admitted"]
    row["trial"] = 1
    assert window_comparison(base, row, ev) is None
    assert window_comparison(*window_inputs(gain=1.05)) is None


def test_placement_uncertainty_uses_only_independent_path():
    base, row, ev = window_inputs(mixed=True, gain=1.5)
    result = event_evidence(base, row, ev)
    assert result["admitted"] and result["conservative_speedup"] == pytest.approx(1.15)
    base["scenarios"][-1]["critical_path_ns"] = 80
    assert window_comparison(base, row, ev) is None
    assert not event_evidence(base, row, ev)["admitted"]


@pytest.mark.parametrize("path,value", [
    ("profile_sha256", "other"), ("failure", "missing"), ("service_receipt.status", "failed"),
    ("service_receipt.context_sha256", "other"), ("service_receipt.input_sha256", "other"),
    ("service_receipt.memory.partial", True), ("service_receipt.memory.proof_sha256", "other"),
    ("service_receipt.exchange.scenario", "legacy"), ("service_receipt.exchange.geometries", 1),
    ("partition_placement.grid_ctas", 159), ("partition_placement.gap", "unresolved"),
    ("partition_placement.hard_veto", True), ("calendar_demand_pruned", True),
    ("deployment_ineligible_reason", "unknown"), ("critical_path_ns", 70), ("resource_demand_ns", 62),
    ("valu_partition_demand_ns", 41), ("predicted_ns", float("nan")),
])
def test_uncorroborated_window_stays_unpriced(path, value):
    base, row, ev = window_inputs()
    node = row["scenarios"][-1]
    *fields, key = path.split(".")
    for field in fields:
        node = node[field]
    node[key] = value
    assert window_comparison(base, row, ev) is None


def test_window_cannot_extend_other_policies_or_unbound_inputs():
    base, row, ev = window_inputs(mixed=True)
    ev.policy = "unified-v1"
    assert window_comparison(base, row, ev) is None
    ev.policy = UNIFIED_V2
    row["scenarios"][1]["service_receipt"]["buffer_domain"]["counts"]["replica_bytes"] = 8
    assert window_comparison(base, row, ev) is None
    row["scenarios"].pop()
    assert window_comparison(base, row, ev) is None


def test_risk_review_rebinds_six_independent_service_bounds():
    base, row, ev = window_inputs()
    row["trial"] = 2
    for point in base["scenarios"]:
        limits = [MULTIPLE_RESIDENT_ROUNDS, "layout-exchange-cu-capacity-sensitivity-unvalidated"]
        point["deployment_ineligible_reasons"] = limits
        point["service_receipt"]["deployment_limits"] = limits
        point["service_receipt"]["exchange"]["geometries"] = 1
        point.update(resource_demand_ns=96, valu_partition_demand_ns=90)
    result = event_evidence(base, row, ev)
    assert result["admitted"] and service_advantage(base, row) is None
    key = (4, 2)
    report = dict(layout_opt_policy=UNIFIED_V2, unified_profiles=[p[1] for p in ev.profiles],
                  unified_baseline=base, unified_rows=[row],
                  unified_cost=dict(reference=[8, 0], reference_identity=base))
    observation = dict(comparable=True, supply_comparable=True, envelope_speedup=0.8,
                       reasons=[RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_ENVELOPE_REGRESSION],
                       scenarios={"nominal": 0.8, "eight-trip": 0.8})
    resources = {key: observation}

    def check():
        return _service_checks(report, [result], resources)

    assert check() == {key: 1.5}
    assert filter_queue([result], {}, resources, "reserve-service", service=check())[0] == [result]
    assert not filter_queue([result], {}, resources, "strict", service=check())[0]
    observation["reasons"].append(RESOURCE_LOST_RESIDENT_WAVES)
    assert check()[key] is None
    observation["reasons"].pop()
    base["scenarios"][0]["valu_partition_demand_ns"] = 63
    assert check()[key] == pytest.approx(1.05)
    assert not filter_queue([result], {}, resources, "reserve-service", service=check())[0]
    base["scenarios"][0]["service_receipt"]["exchange"]["capacity_bound"] = True
    assert check()[key] is None
    report["unified_profiles"].reverse()
    assert check()[key] is None


def balanced_inputs():
    from triton.backends.hcu.layout_opt.models.partition_placement import balanced_valu

    ref, alt, ev = window_inputs(mixed=True)
    ev.grid = (360,)
    ref["num_warps"] = 1
    for row, width, unit, path, calendar in ((ref, 1, 50, 74, 140), (alt, 4, 15, 45, 100)):
        waves = 360 * width
        low, extra = divmod(waves, 320)
        peak = unit * (low + 1)
        raw = dict(compute_partitioning=dict(count=4, pipelines=["valu"]), time_unit="ns",
                   grid_memory_geometry_reuse_proved=True, uniform_loop_control_priced=True,
                   uniform_cfg_edges_traversed=0, scheduled_cta_templates=360, dynamic_access_scenes=360,
                   reduction_implementations=[], omitted_pure_work=[], semantic_coverage={"add": 360},
                   resource_demands=[dict(resource=f"cu{i // 4}:partition{i % 4}:valu",
                                          demand_lower_bound_ns=unit * (low + (i < extra))) for i in range(320)])
        for p in row["scenarios"]:
            p.update(resource_demand_ns=peak, valu_partition_demand_ns=peak, critical_path_ns=path,
                     predicted_ns=calendar, partition_placement=placement_scope(width, 360, 80, 4, peak))
            p["service_receipt"]["buffer_domain"]["counts"].update(wave_packets=waves * 3, wave_batches=waves * 3)
            p["partition_placement"]["balanced_valu"] = balanced_valu(raw, p)
    return ref, alt, ev, raw


def test_balanced_service_is_pair_local():
    ref, alt, ev, _ = balanced_inputs()
    result = event_evidence(ref, alt, ev)
    assert not result["admitted"] and not result["comparable"]
    assert result["rejection"] == "missing-reference-cost"
    review = result["partition_service_review"]
    assert review["scope"] == "balanced-valu-service" and review["diagnostic_only"]
    assert review["weakest"] == pytest.approx(100 / 75)
    assert "window_comparison" not in result
    assert ref["scenarios"][0]["partition_placement"]["gap"]


@pytest.mark.parametrize("change", ["missing", "duplicate", "skew", "mixed", "cfg", "geometry", "partial"])
def test_balanced_quote_requires_uniform_work(change):
    from triton.backends.hcu.layout_opt.models.partition_placement import balanced_valu

    _, alt, _, raw = balanced_inputs()
    point = alt["scenarios"][0]
    values = raw["resource_demands"]
    if change == "missing":
        values.pop()
    elif change == "duplicate":
        values.append(values[0])
    elif change == "skew":
        values[0]["demand_lower_bound_ns"] += 1
        values[1]["demand_lower_bound_ns"] -= 1
    elif change == "mixed":
        raw["semantic_coverage"]["add"] -= 1
    elif change == "cfg":
        raw["uniform_cfg_edges_traversed"] = 1
    elif change == "geometry":
        raw["grid_memory_geometry_reuse_proved"] = False
    else:
        point["service_receipt"]["buffer_domain"]["counts"]["wave_packets"] -= 1
    assert balanced_valu(raw, point) is None


@pytest.mark.parametrize("field,value", [("resource_demand_ns", 101), ("critical_path_ns", 75),
                                         ("predicted_ns", 135), ("profile_sha256", "other")])
def test_balanced_comparison_requires_all_profiles(field, value):
    ref, alt, ev, _ = balanced_inputs()
    alt["scenarios"][-1][field] = value
    diagnostics = {}
    assert window_comparison(ref, alt, ev, diagnostics=diagnostics) is None
    assert not diagnostics

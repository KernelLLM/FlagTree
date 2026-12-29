"""The full calendar must match its scalar evidence, including LDS phases."""

from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.core.profiles import STAGE
from triton.backends.hcu.layout_opt.core.receipts import service_receipt
from triton.backends.hcu.layout_opt.scheduling.calendar_trace import reconcile


def arm():
    raw = dict(schema="early-analytic-score-v1", available=True, score_available=True, time_unit="ns",
               pipeline_stage=STAGE, model_version="fixture", input_sha256="normal",
               profile_payload_sha256="profile", execution_context_sha256="context",
               learned_model_used=False, target_candidate_timings_used=False, ISA_instructions_counted=False,
               passes_executed=0, grid_ctas=2, num_warps=1, service_task_count=8, semantic_coverage={},
               predicted_kernel_time_ns=7., critical_path_lower_bound_ns=6., resource_demand_lower_bound_ns=4.)
    domain = dict(policy="legacy", scope="ordinary layout conversion LDS phases; issue, return and ordering preserved",
                  hardware_capacity_bound_claimed=False, unpriced_capacity_is_unknown=True,
                  hardware_owner_or_bank_phase_distribution_claimed=False)
    domain["geometries"] = [dict(direction=direction, lane_bytes=4, groups_per_wave=1, bank_rounds=2,
                                 charged_cu_capacity=True, wave_phases=2, projected_issued_lane_bytes=512,
                                 legacy_charge_bytes_equivalent=1024) for direction in ("read", "write")]
    raw["layout_exchange_capacity_accounting"] = domain
    graphs, resources, assignments = [], [], []
    for cta in range(2):
        begin = len(graphs)
        resource = f"cu{cta}:shared"
        resources.append(dict(id=resource, channels=1))
        for index, label in enumerate(("admit", "convert1:w0:round0:lds_write", "convert1:w0:round0:lds_read",
                                       "complete")):
            task = begin + index
            graphs.append(dict(id=task, label=f"cta{cta}:{label}", dependencies=[task - 1] if index else [],
                               holds=[], latency_ns=2. if index in (1, 2) else 0.,
                               services=[dict(resource=resource, duration_ns=2.)] if index in (1, 2) else []))
        assignments.append(dict(cta=cta, cu=cta, resident_slot=0, begin_task=begin, end_task=begin + 3))
    raw["service_graph"] = dict(tasks=graphs, resources=resources)
    raw["schedule"] = dict(available=True, tasks=[dict(id=t["id"], label=t["label"]) for t in graphs])
    raw["cta_assignments"] = assignments
    return raw


def check(raw, scalar):
    fingerprints = dict(profile_sha="profile", context_sha="context")
    receipt = service_receipt(scalar, None, input_sha="normal", **fingerprints)
    point = dict(service_receipt=receipt, service_tasks=8, coverage={}, task_budget=100,
                 critical_path_ns=6., resource_demand_ns=4., predicted_ns=7.)
    row = dict(physical_input_sha256="normal", normal_ttgir_sha256="descriptor", num_warps=1)
    return reconcile(raw, point, row, None, grid=2, wave_size=64, version="fixture", **fingerprints)


def test_scalar_cta_clone_reconstructs_exact_exchange_counts():
    raw = arm()
    scalar = deepcopy(raw)
    for row in scalar["layout_exchange_capacity_accounting"]["geometries"]:
        for field in ("wave_phases", "projected_issued_lane_bytes", "legacy_charge_bytes_equivalent"):
            row[field] //= 2
    proof = check(raw, scalar)
    assert proof["abi_sha256"] == "descriptor"
    assert proof["exchange_expansion"]["cta_copies"] == 2
    assert proof["service_receipt"]["exchange"]["proof_sha256"] == proof["exchange_expansion"]["full_exchange_sha256"]
    assert proof["exchange_expansion"]["scalar_exchange_sha256"] != proof["exchange_expansion"]["full_exchange_sha256"]
    raw["service_graph"]["tasks"][6]["dependencies"] = [4]
    with pytest.raises(ValueError, match=r"receipt\.exchange"):
        check(raw, scalar)


def test_exchange_mismatch_cannot_erase_owner_or_bank_geometry():
    raw = arm()
    scalar = deepcopy(raw)
    for row in scalar["layout_exchange_capacity_accounting"]["geometries"]:
        row.update(wave_phases=1, projected_issued_lane_bytes=256, bank_rounds=1,
                   legacy_charge_bytes_equivalent=256)
    with pytest.raises(ValueError, match=r"receipt\.exchange"):
        check(raw, scalar)


def test_incomplete_materialized_schedule_rejects_equal_scalar_receipt():
    raw = arm()
    raw["schedule"]["tasks"].pop()
    with pytest.raises(ValueError, match="missing-complete-task-trace"):
        check(raw, raw)

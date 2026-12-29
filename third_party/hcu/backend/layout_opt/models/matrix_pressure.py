"""Guarded comparison of live-register overflow for frozen matrix layouts."""

import json
import math

from ..config.presets import policy_setting
from ..registry import MODELS
from ..core.profiles import bundled_layout_price
from ..core.identity import digest
from ..core.physical import allocation_for_resources, normal_lds_capacity
from ..policy.sector_search import project
from ..core.cost import MINIMUM_SPEEDUP
from ..core.identity import physical_input_identity
from .execution_facts import verified_normal_identity


POLICY = "projected-matrix-packed-capacity-v2"
LOCAL_LDS_POLICY = "projected-matrix-packed-capacity-local-lds-v3"
SYMMETRIC_LOCAL_LDS_POLICY = "projected-matrix-packed-capacity-local-lds-all-widths-v1"
LDS_PRICE_SHA = "e34d2f6381164ed405da57e3eddc8502b9a4951ce09efe77c695529a0b7fdbda"
# The gfx936 Wave64 toolchain reaches this limit before inserting scratch
# spill/reload, as observed in the independent register calibration probes.
VGPRS_PER_LANE = 256
PRESSURE_FIELDS = ("packed_peak_words_per_thread", "unpacked_peak_words_per_thread")
MATRIX_FIELDS = ("service", "lhs_shape", "rhs_shape", "result_shape", "services_per_cta")
WORK_FIELDS = ("service_demand_ns", "eight_trip_demand_ns")


def selected_policy():
    return {"1": POLICY, "local-lds": LOCAL_LDS_POLICY,
            "local-lds-all-widths": SYMMETRIC_LOCAL_LDS_POLICY}.get(
        policy_setting(MODELS["matrix_pressure"].setting))


def enabled():
    return selected_policy() is not None


def matrix_signature(facts):
    dots = facts["dots"]
    if not dots or not facts["complete"] or any(
        not dot["available"] or dot.get("replicated_wave_work") for dot in dots
    ):
        return None
    return [tuple(dot[key] for key in MATRIX_FIELDS) for dot in dots]


def overflow(facts, warps):
    pressure = facts["encoded_register_pressure"]
    if not pressure.get("available"):
        return None
    peaks = [pressure[key] for key in PRESSURE_FIELDS]
    return [warps * max(peak - VGPRS_PER_LANE, 0) for peak in peaks]


def compare(reference, alternative):
    before, after = reference["overflow"], alternative["overflow"]
    if alternative["matrix"] != reference["matrix"]:
        return "different-or-unproven-matrix-issue"
    if not after or any(old <= new * MINIMUM_SPEEDUP for old, new in zip(before, after, strict=True)):
        return "live-register-overflow-reduction-below-minimum"
    if alternative["lds_bytes"] > reference["lds_bytes"]:
        return "larger-cta-shared-allocation"
    if any(new >= old * MINIMUM_SPEEDUP
           for old, new in zip(reference["work_ns"], alternative["work_ns"], strict=True)):
        return "higher-projected-service-demand"
    # The pressure estimate describes live SSA words, not the allocation.
    # Use it to predict removal of a capacity constraint only if at least
    # the packed mapping actually fits; the unpacked case must still improve.
    if before[0] <= 0 or after[0] != 0:
        return "packed-register-demand-still-exceeds-capacity"
    return None


def _verified_mmac_facts(normal, normal_id, native):
    facts = json.loads(native.projected_mmac_replica_facts(normal, True))
    if not facts["input_unchanged"] or facts["input_sha256"] != normal_id:
        raise ValueError("matrix facts differ from the frozen normal TTGIR")
    return facts


def collect_execution_facts(baseline, rows, options, grid, native, load_normal, load_ordinary):
    """Expose native MMAC, register and allocation evidence even when pressure is not an admission reason."""
    evidence = dict(policy=POLICY, decision="facts-only", candidates=[])
    try:
        payload = options.layout_analytic_resource_fallback_profile
        binding = json.loads(options.layout_execution_context)
        if binding.get("grid") != list(grid):
            raise ValueError("matrix execution context does not bind the scored launch")
        hardware = json.loads(payload)["hardware_profile"]
        if (hardware["target"], hardware["wave_size"], options.arch) != ("gfx936", 64, "gfx936"):
            return evidence | {"unavailable": "outside-gfx936-wave64-register-scope"}
        caps = hardware["resources"]
        cus = caps["compute_units"]["value"]
        if type(cus) is not int or cus <= 0 or len(grid) != 3 or any(x <= 0 for x in grid):
            raise ValueError("invalid grid or hardware capacities")
        cta_share = math.ceil(math.prod(grid) / cus)
    except (AttributeError, KeyError, ValueError, TypeError) as error:
        return evidence | {"unavailable": str(error)}

    members = {(baseline["num_warps"], baseline["trial"]): baseline}
    members.update(((row["num_warps"], row["trial"]), row) for row in rows)
    for row in members.values():
        width = row["num_warps"]
        record = dict(num_warps=width, trial=row["trial"])
        try:
            normal, normal_id = load_normal(row)
            normal_sha = verified_normal_identity(normal, row)
            if digest(normal.str_nodebug()) != normal_id:
                raise ValueError("normal matrix raw identity differs")
            raw = _verified_mmac_facts(normal, normal_id, native)
            if not raw.get("dots"):
                continue
            if verified_normal_identity(normal, row) != normal_sha:
                raise ValueError("matrix ownership facts changed normal input")
            dots = [{key: dot[key] for key in (
                "operation", "available", "service", "lhs_shape", "rhs_shape", "result_shape",
                "services_per_cta", "services_per_wave", "replicated_wave_work", "reason")
                if key in dot} for dot in raw["dots"]]
            pressure = raw.get("encoded_register_pressure") or {}
            hardware_scope = dict(target=hardware["target"], wave_size=hardware["wave_size"],
                    compute_units=cus, profile_sha256=digest(payload), physical_waves_per_cta=width)
            hard_violations = []
            for resource, demand in (("max_threads_per_cta", width * 64), ("max_waves_per_cu", width)):
                capacity = caps.get(resource, {})
                maximum = capacity.get("value")
                if type(maximum) is int and maximum > 0:
                    hardware_scope[resource] = dict(value=maximum, status=capacity.get("status"),
                                                    source=capacity.get("source"))
                    if demand > maximum and capacity.get("status") in ("documented", "measured"):
                        hard_violations.append(dict(resource=resource, demand=demand, maximum=maximum))
            facts = dict(normal_sha256=normal_sha, normal_raw_sha256=normal_id,
                materialized_input_sha256=row["materialized_input_sha256"], hardware_scope=hardware_scope,
                matrix=dict(complete=raw.get("complete"), dots=dots),
                register_pressure=dict(available=pressure.get("available") is True,
                    packed_peak_words_per_thread=pressure.get("packed_peak_words_per_thread"),
                    unpacked_peak_words_per_thread=pressure.get("unpacked_peak_words_per_thread"),
                    packed_peak_operation=pressure.get("packed_peak_operation"),
                    unknown_values_count=len(pressure.get("unknown_values", ())),
                    hypothetical_vgprs_per_lane=VGPRS_PER_LANE,
                    projected_excess_wave_words=overflow(raw, width) if pressure.get("available") else None,
                    is_hardware_register_count=False, residency_calculated=False),
                hard_launch_capacity_violations=hard_violations, runtime_contents_used=False)
            # Reuse the existing projected allocation API on the ordinary
            # candidate; retain the packed/unpacked SSA proof even if this
            # separate projection does not provide shared geometry.
            try:
                module, _ = load_ordinary(row)
                expected = physical_input_identity(row)
                if digest(module.str_nodebug()) != expected:
                    raise ValueError("projected shared analysis changed frozen materialized input")
                if "physical_input_sha256" in row:
                    capacity = normal_lds_capacity(native, module, row)
                    facts["normal_lds_capacity"] = capacity
                    closure = dict(resources={"normal_lds_capacity": capacity})
                else:
                    closure = json.loads(native.project_layout_transport_closure(
                        module, options.arch, options.num_stages, options.matrix_instr_nonkdim,
                        options.kpack, options.mmac_layout_force, options.layout_execution_context))
                if digest(module.str_nodebug()) != expected:
                    raise ValueError("projected shared analysis changed its ordinary input")
                lds = allocation_for_resources(closure["resources"])
                if lds.get("available") is not True:
                    raise ValueError("projected shared allocation unavailable")
                allocated = lds["allocated_bytes"]
                quantum = caps["shared_allocation_bytes_per_cta"]["value"]
                shared_capacity = caps["shared_bytes_per_cu"]["value"]
                wave_capacity = caps["max_waves_per_cu"]["value"]
                if (not math.isfinite(allocated) or allocated < 0 or quantum <= 0 or
                        shared_capacity <= 0 or wave_capacity <= 0):
                    raise ValueError("invalid projected shared or wave capacity terms")
                rounded = math.ceil(allocated / quantum) * quantum
                facts["projected_cta_group_capacity"] = dict(
                    allocated_lds_bytes_per_cta=allocated, rounded_lds_bytes_per_cta=rounded,
                    ctas_per_cu_group=cta_share, shared_bytes_per_cu=shared_capacity,
                    physical_waves_per_cu=wave_capacity, shared_group_fits=rounded*cta_share <= shared_capacity,
                    wave_group_fits=width*cta_share <= wave_capacity,
                    final_allocation_proved="normal_lds_capacity" in facts)
            except (AttributeError, KeyError, RuntimeError, ValueError, TypeError) as error:
                facts["projected_shared_unavailable"] = str(error)
            record.update(normal_sha256=normal_sha, execution_facts=facts)
        except (AttributeError, KeyError, RuntimeError, ValueError, TypeError) as error:
            record["unavailable"] = str(error)
        evidence["candidates"].append(record)
    return evidence


def choose(baseline, rows, options, grid, native, load_normal, load_ordinary):
    """Rank the prevalidated normal TTGIR before any backend code generation."""
    policy = selected_policy() or POLICY
    all_widths = policy == SYMMETRIC_LOCAL_LDS_POLICY
    result = dict(policy=policy, vgprs_per_lane=VGPRS_PER_LANE, target_timing_used=False, scores=[])
    payload = options.layout_analytic_resource_fallback_profile
    hardware = json.loads(payload)["hardware_profile"]
    if (hardware["target"], hardware["wave_size"], options.arch) != ("gfx936", 64, "gfx936"):
        return None, dict(result, rejection="outside-gfx936-wave64-register-scope")
    caps = hardware["resources"]
    cta_share = math.ceil(math.prod(grid) / caps["compute_units"]["value"])

    def inspect(row, *, reference=False):
        width = row["num_warps"]
        normal, normal_id = load_normal(row)
        facts = _verified_mmac_facts(normal, normal_id, native)
        signature = matrix_signature(facts)
        pressure = overflow(facts, width) if signature else None
        if signature is None or pressure is None or (reference and min(pressure) <= 0):
            raise ValueError("matrix ownership or two-scenario overflow evidence missing")
        module, branch_options = load_ordinary(row)
        if digest(module.str_nodebug()) != row["materialized_input_sha256"]:
            raise ValueError("matrix comparison changed the frozen candidate")
        closure = json.loads(native.project_layout_transport_closure(
            module, options.arch, options.num_stages, options.matrix_instr_nonkdim,
            options.kpack, options.mmac_layout_force, options.layout_execution_context))
        lds = allocation_for_resources(closure["resources"])
        if not lds["available"]:
            raise ValueError("projected shared allocation unavailable")
        allocated = lds["allocated_bytes"]
        # This comparison applies to launches whose independent CTA groups can
        # all fit at the observed per-CTA LDS allocation. The VGPR allocator
        # and actual resident wave count still require a backend diagnostic.
        quantum = caps["shared_allocation_bytes_per_cta"]["value"]
        if (math.ceil(allocated / quantum) * quantum * cta_share > caps["shared_bytes_per_cu"]["value"]
                or width * cta_share > caps["max_waves_per_cu"]["value"]):
            raise ValueError("grid cannot preserve projected shared or wave capacity")
        project(module, branch_options)
        projected_sha = digest(module.str_nodebug())
        work = json.loads(native.projected_structural_service(module, options.layout_execution_context, payload, grid))
        if (not work.get("available") or work.get("aggregate_execution_available") is False
                or digest(module.str_nodebug()) != projected_sha
                or work.get("execution_context_sha256") != digest(options.layout_execution_context)
                or work.get("profile_payload_sha256") != digest(payload)):
            raise ValueError("matrix service demand unavailable on verified projection")
        return dict(num_warps=width, trial=row["trial"], normal_sha256=normal_id,
                    input_sha256=row["materialized_input_sha256"], matrix=signature, overflow=pressure,
                    peak_words=[facts["encoded_register_pressure"][key] for key in PRESSURE_FIELDS],
                    lds_bytes=allocated, work_ns=[work[key] for key in WORK_FIELDS])

    try:
        reference = inspect(baseline, reference=True)
    except (KeyError, RuntimeError, ValueError) as error:
        return None, dict(result, rejection=str(error))
    result["reference"] = reference
    local_proofs = {}

    def local_proof(row, score):
        from .exchange.lds_versions import score_local_versioned_lds

        normal_sha = score["normal_sha256"]
        if normal_sha not in local_proofs:
            normal, resolved_sha = load_normal(row)
            if resolved_sha != normal_sha:
                raise ValueError("normal TTGIR changed before local LDS proof")
            abi = json.dumps(normal.get_tensordesc_metadata(), sort_keys=True, separators=(",", ":"))
            combined = digest(abi + "\n" + normal.str_nodebug())
            prices = bundled_layout_price("accepted-matrix-lds.json")
            if digest(prices) != LDS_PRICE_SHA:
                raise ValueError("independent LDS price receipt differs from the frozen input")
            local_proofs[normal_sha] = score_local_versioned_lds(
                normal, options.layout_execution_context, payload, json.loads(prices), native,
                expected_normal_and_abi_sha256=combined)
        return local_proofs[normal_sha]

    picks = []
    for row in rows:
        width, trial = row["num_warps"], row["trial"]
        if all_widths:
            if (width, trial) == (baseline["num_warps"], baseline["trial"]):
                continue
        elif width <= baseline["num_warps"]:
            continue
        try:
            score = inspect(row)
            rejection = compare(reference, score)
            if rejection is None and policy in (LOCAL_LDS_POLICY, SYMMETRIC_LOCAL_LDS_POLICY):
                from .exchange.lds_versions import compare_local_versioned_lds

                base_local = local_proof(baseline, reference)
                candidate_local = local_proof(row, score)
                result["reference_local_lds"] = base_local
                score["local_lds"] = candidate_local
                rejection = compare_local_versioned_lds(base_local, candidate_local)
        except (KeyError, RuntimeError, ValueError) as error:
            score = dict(num_warps=width, trial=trial, input_sha256=row["materialized_input_sha256"])
            rejection = str(error)
        result["scores"].append(dict(score, rejection=rejection))
        if rejection is None:
            # Lower worst residual pressure first. Stable ties preserve the
            # ordinary layout of the winning W.
            priority = max(new / old for old, new in zip(reference["overflow"], score["overflow"], strict=True))
            key = (priority, trial, row["materialized_input_sha256"]) if all_widths else (priority, width, trial)
            picks.append((key, row, score))
    if not picks:
        return None, dict(result, rejection="no-qualified-matrix-layout")
    _, selected, score = min(picks, key=lambda pick: pick[0])
    return selected, dict(result, selected=score)

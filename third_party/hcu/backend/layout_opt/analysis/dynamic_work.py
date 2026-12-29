"""Sensitivity of the frozen TTGIR pool to dynamic control and masks."""

import json
import math

from ..core.evidence import comparison_evidence
from ..core.identity import digest
from ..core.cost import MINIMUM_SPEEDUP, WaveCost, compare_costs
from ..scheduling.issue_supply import supply


POLICY = "structured-dynamic-work"
SCENARIOS = ("empty", "sparse", "nominal", "dense", "stress")


def projection(row, options, grid, native, load, caps, groups, partitions):
    module = load(row, True)
    if not module.verify() or module.get_int_attr("ttg.num-warps") != row["num_warps"]:
        raise ValueError("invalid frozen dynamic work projection")
    identity = row.get("physical_input_sha256")
    context = options.layout_execution_context
    payload = options.layout_analytic_resource_fallback_profile
    if identity and digest(module.str_nodebug()) != identity:
        raise ValueError("unbound-normal-dynamic-work-input")
    # Preserve the existing aggregate demand and conversion-pricing checks on
    # this exact input. The native reader does not run layout projection passes.
    report = json.loads(native.projected_structural_service(module, context, payload, grid))
    if identity and (report.get("execution_context_sha256") != digest(context)
                     or report.get("profile_payload_sha256") != digest(payload)
                     or digest(module.str_nodebug()) != identity):
        raise ValueError("unbound-normal-dynamic-work-service")
    if report.get("aggregate_execution_available") is False:
        raise ValueError("dynamic control has no absolute execution price")
    dynamic = report.get("dynamic_control")
    if dynamic is None:
        return None
    if (report.get("available") is not True or
            dynamic["schema"] != "hcu-early-dynamic-control-v1" or
            dynamic["runtime_tensor_contents_used"] is not False or
            set(dynamic["scenarios"]) != set(SCENARIOS)):
        raise ValueError("incomplete dynamic work projection")
    reasons = []
    if dynamic["unmodeled_control"]:
        reasons.append("unmodeled control")
    if dynamic["unprojected_data_mask"]:
        reasons.append("unprojected data-dependent mask")
    if dynamic["unpriced_dynamic_atomics"]:
        reasons.append("unpriced dynamic atomics")
    if dynamic["has_opaque_addresses"]:
        reasons.append("unpriced indirect address geometry")
    if not report.get("physical_wave_work", {}).get("complete"):
        reasons.append("incomplete physical work")
    if any(loop["max_trips"] > loop["trips_by_scenario"][-1] for loop in dynamic["loops"]):
        reasons.append("loop sensitivity does not cover the proved range")
    if any(not math.isfinite(scenario["service_demand_ns"]) or scenario["service_demand_ns"] <= 0
           for scenario in dynamic["scenarios"].values()):
        reasons.append("nonpositive or nonfinite service")
    layout = json.loads(native.early_wave_supply_resources(module))
    if identity and (layout.get("input_sha256") != identity or digest(module.str_nodebug()) != identity):
        raise ValueError("unbound-normal-dynamic-work-resources")
    layout["num_warps"] = row["num_warps"]
    capacity = supply(layout, caps, groups, partitions, align_shared_modes=True)
    ready = {
        "/".join(map(str, key)): (issue, waves, waves // layout["num_warps"])
        for key, (issue, waves) in capacity.items()
    }
    if not ready or any(min(arm) <= 0 for arm in ready.values()):
        reasons.append("unavailable issue and residency scenarios")
    result = {"work": dynamic, "ready_issue_waves_ctas": ready, "unavailable": reasons}
    if identity:
        result["physical_input_sha256"] = identity
    return result


def contract(report):
    work = report["work"]
    return (
        [(loop["source"], loop["min_trips"], loop["max_trips"], loop["trips_by_scenario"])
         for loop in work["loops"]],
        [loop["trips"] for loop in work["exact_loops"]],
        sorted((op["kind"], op["data_dependent_address"]) for op in work["memory_operations"]),
    )


def try_frozen_pool(baseline, rows, options, grid, native, load):
    """Compare only the already generated pool under the same activity scenarios."""
    if options.arch != "gfx936" or not baseline.get("input_sha256"):
        return None, None
    try:
        profile = json.loads(options.layout_analytic_resource_fallback_profile)
        hardware = profile["hardware_profile"]
        caps = {name: resource["value"] for name, resource in hardware["resources"].items()}
        caps["wave_size"] = hardware["wave_size"]
        grid_ctas = math.prod(grid)
        active_cus = min(grid_ctas, caps["compute_units"])
        if active_cus <= 0:
            raise ValueError("invalid dynamic work grid")
        full, remainder = divmod(grid_ctas, active_cus)
        groups = sorted({full, full + int(bool(remainder))})
        partitions = profile["compute_partitioning"]["count"]
        reference = projection(baseline, options, grid, native, load, caps, groups, partitions)
    except (ValueError, RuntimeError, KeyError) as error:
        return None, {"policy": POLICY, "unavailable": str(error)}
    if reference is None:
        return None, None
    evidence = {"policy": POLICY, "baseline": reference, "candidates": [], "admission": []}
    accepted = []
    for row in rows:
        if (row["num_warps"], row["trial"]) == (baseline["num_warps"], baseline["trial"]):
            continue
        if (not row.get("input_sha256")
                or row.get("failure") == "candidate changed logical shapes, types, attributes or SSA"):
            continue
        result = {key: row[key] for key in ("num_warps", "trial", "input_sha256")}
        physical_identity = ({"physical_input_sha256": row["physical_input_sha256"]}
                             if row.get("physical_input_sha256") else {})
        result.update(physical_identity)
        evidence["candidates"].append(result)
        try:
            candidate = projection(row, options, grid, native, load, caps, groups, partitions)
            if candidate is None:
                raise ValueError("missing dynamic work projection")
            result.update(candidate)
            if contract(reference) != contract(candidate):
                result["unavailable"].append("dynamic work differs from the reference contract")
            old_supply = reference["ready_issue_waves_ctas"]
            new_supply = candidate["ready_issue_waves_ctas"]
            if old_supply.keys() != new_supply.keys():
                result["unavailable"].append("incomparable issue and residency scenarios")
            elif any(after < before for key in old_supply
                     for before, after in zip(old_supply[key], new_supply[key])):
                # Dynamic service demand only gives the amount of work. It does
                # not price worse latency hiding or fewer active partitions.
                result["unavailable"].append("dynamic service reduces issue or resident supply")
            if reference["unavailable"] or result["unavailable"]:
                if (not reference["unavailable"] and result["unavailable"] ==
                        ["dynamic service reduces issue or resident supply"]):
                    missing = compare_costs(WaveCost(POLICY, ()), WaveCost(POLICY, ()))
                    evidence["admission"].append(comparison_evidence(
                        row, "projected-dynamic-work", missing, rejection=result["unavailable"][0],
                        **physical_identity))
                continue
            def cost(projection):
                return WaveCost(POLICY, tuple(
                    (name, projection["work"]["scenarios"][name]["service_demand_ns"]) for name in SCENARIOS))

            threshold = 1.0 if physical_identity else math.nextafter(MINIMUM_SPEEDUP, 0)
            price = compare_costs(cost(reference), cost(candidate), minimum_speedup=threshold)
            result["estimated_speedup"] = dict(price.scenario_speedups)
            evidence["admission"].append(comparison_evidence(row, "projected-dynamic-work", price,
                                                            **physical_identity))
            if price.qualifies:
                accepted.append((price.minimum_speedup, row))
        except (ValueError, RuntimeError, KeyError) as error:
            result["unavailable"] = [str(error)]
    if not accepted:
        evidence["decision"] = "compiler-default"
        return None, evidence
    _, selected = min(accepted, key=lambda entry: (-entry[0], entry[1]["num_warps"], entry[1]["trial"]))
    evidence["decision"] = POLICY
    return selected, evidence

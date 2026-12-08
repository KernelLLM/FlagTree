"""Compare repeated CTA exchanges against wave-local reductions on projected HCU TTGIR."""

import math

from .layout_collective_fallback import PRIMARY, REPEATED, at_most
from .layout_mmac_issue_supply import compare as compare_issue_supply

POLICY = "projected-loop-collective-exchange-v1"


def repeated_cross_wave(plan):
    return plan.get("available", False) and any(
        site["operation_name"] == "tt.reduce" and site["cross_warp"] and site["frequency"] > 1
        for site in plan["operations"])


def semantics(site):
    return (site["operation_name"], site["axis"], tuple(site["payload_and_storage_bits"]), site["frequency"])


def residency(resources, record, packed):
    pressure = record.get("pressure", {})
    if not pressure.get("pressure_available") or pressure.get("unknown_values"):
        return 0
    words = pressure[f"{packed}_words_per_thread"] * resources["wave_size"]
    granule = resources["register_allocation_words_per_wave"]
    registers = max(1, math.ceil(words / granule)) * granule * record["warps"]
    shared = max(pressure.get("shared_candidates", {}).values(), default=0)
    limit = resources["max_ctas_per_cu"]
    if shared:
        block = resources["shared_allocation_bytes_per_cta"]
        limit = min(limit, resources["shared_bytes_per_cu"] // (math.ceil(shared / block) * block))
    return min(limit, resources["register_words_per_cu"] // registers,
               record["work"]["wave_exposure"]["optimistic_resident_ctas_per_cu"])


def compare(row, default, resources):
    from .layout_analytic import DEFAULT_ADVANTAGE_RATIO

    rejected = dict(possible_without_pressure=False, qualified=False)
    old, new = default["plan"], row["plan"]
    if not repeated_cross_wave(old) or not new.get("available"):
        return dict(rejected, reason="no complete repeated reduction plan")
    original, proposed = old["operations"], new["operations"]
    if [semantics(s) for s in original] != [semantics(s) for s in proposed]:
        return dict(rejected, reason="collective domains or execution frequencies differ")
    local = []
    for before, after in zip(original, proposed):
        if after["cross_warp"] and not before["cross_warp"]:
            return dict(rejected, reason="introduces another cross-wave collective")
        if before["operation_name"] == "tt.reduce" and before["cross_warp"] and not after["cross_warp"] and before["frequency"] > 1:
            local.append(before["frequency"])
    if not local:
        return dict(rejected, reason="no loop-carried repetition of a removed shared stage")
    stages = ("collective_shared_block_sync_sites", "collective_shared_read_active_warp_issues",
              "collective_shared_write_active_warp_issues")
    paired = {k: [old["values"][k], new["values"][k]] for k in stages}
    if any(after >= before for before, after in paired.values()):
        return dict(rejected, reason="counted collective shared work does not strictly fall")
    base, candidate = default["work"], row["work"]
    if not base.get("available") or not candidate.get("available"):
        return dict(rejected, reason="structural service unavailable")
    if base["execution_context_sha256"] != candidate["execution_context_sha256"]:
        raise ValueError("candidate launch differs from compiler seed")
    predicted = [base[k] / candidate[k] for k in (PRIMARY, REPEATED)]
    if min(predicted) <= 1 / DEFAULT_ADVANTAGE_RATIO:
        return dict(rejected, predicted=predicted, reason="estimated savings below the deployment threshold")
    for scenario in ("per_cta", "eight_trip_per_cta"):
        earlier, later = base[scenario], candidate[scenario]
        # Per-CTA totals include retained convert_layout, even outside the reduction loop.
        if not (later["lds_bytes"] < earlier["lds_bytes"] and later["barriers"] < earlier["barriers"]
                and later["vmem_wave_packets"] < earlier["vmem_wave_packets"]
                and all(at_most(later[k], earlier[k]) for k in ("global_payload_bytes", "compute_service_ns_cu"))):
            return dict(rejected, predicted=predicted, reason="whole-CTA exchange or issue demand does not fall")
    if not at_most(candidate["wave_exposure"]["dependency_window_ns"], base["wave_exposure"]["dependency_window_ns"]):
        return dict(rejected, reason="longer dependency window")
    capacities = {pack: [residency(resources, record, pack) for record in (default, row)]
                  for pack in ("packed", "unpacked")}
    supply = compare_issue_supply(row["grid"], resources["compute_units"], resources["issue_partitions"],
                                  [default["warps"], row["warps"]], capacities, "single-wave")
    return dict(possible_without_pressure=True, qualified=supply["qualified"], predicted=predicted,
                localized_invocations_per_cta=local, collective_service=paired, issue_supply=supply)

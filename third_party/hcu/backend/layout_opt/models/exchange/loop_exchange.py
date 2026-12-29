"""Compare repeated CTA exchanges against wave-local reductions on projected HCU TTGIR."""

import math

from ...policy.collective_fallback import PRIMARY, REPEATED, at_most
from ..matrix.mmac_issue_supply import compare as compare_issue_supply
from ...core.cost import WaveAdmission, WaveCost, valid_cost

POLICY = "projected-loop-collective-exchange-v1"
SYNC_SITES = "collective_shared_block_sync_sites"
SERVICE_SCENARIOS = (("nominal", PRIMARY, "per_cta", "base_service_demand_ns"),
                     ("eight-trip", REPEATED, "eight_trip_per_cta", "base_eight_trip_demand_ns"))


def finite_work(value):
    return type(value) in (int, float) and (value == 0 or valid_cost(value))


def proven_frequency(site):
    count = site.get("frequency")
    return site.get("frequency_available", True) and finite_work(count) and count == int(count)


def repeated_cross_wave(plan):
    return plan.get("available", False) and any(
        site["operation_name"] == "tt.reduce" and site["cross_warp"]
        and proven_frequency(site) and site["frequency"] > 1
        for site in plan["operations"])


def semantics(site):
    return (site["operation_name"], site["axis"], tuple(site["payload_and_storage_bits"]), site["frequency"])


def synchronization_prices(record):
    """Replace the legacy one-barrier term only for proved repeated reductions."""
    work, plan = record["work"], record["plan"]
    sites = [site for site in plan.get("operations", ()) if site["operation_name"] == "tt.reduce" and site["cross_warp"]]
    if not all(proven_frequency(site) for site in sites):
        return None
    if not any(site["frequency"] > 1 for site in sites):
        return ()
    projection = work.get("physical_wave_work") or {}
    floor = work.get("wave_exposure") or {}
    if (projection.get("method") != "hcu-early-physical-wave-work-v1"
            or floor.get("base_method") != "hcu-early-service-demand-v1"):
        return None
    total, repeated = 0, 0
    for site in sites:
        count = site.get("frequency")
        per_invocation = (site.get("per_invocation") or {}).get(SYNC_SITES)
        weighted = (site.get("frequency_weighted") or {}).get(SYNC_SITES)
        if (not site.get("available") or not site.get("geometry_available") or not site.get("frequency_available")
                or site.get("lowering_path") != "HCU-generic-cross-warp"
                or per_invocation != 2 or weighted != per_invocation * count):
            return None
        total += count
        if count > 1:
            repeated += count

    result = []
    for label, price_field, field, base_field in SERVICE_SCENARIOS:
        ordinary = (work.get(field) or {}).get("barriers")
        physical = projection.get(field) or {}
        counted = physical.get("cta_barriers")
        price = (physical.get("projected_services_ns") or {}).get("cta_sync")
        raw, published = floor.get(base_field), work.get(price_field)
        # Confirm the total difference is explained by the known reduction sites.
        # A retained synchronization keeps its legacy charge and does not move basis.
        if (not all(map(valid_cost, (counted, ordinary, price, raw, published)))
                or raw > published or ordinary < total or counted - ordinary != total
                or physical.get("cross_wave_reduce_invocations") != total):
            return None
        added = (price / counted) * repeated
        adjusted = max(published, raw + added)
        if not valid_cost(added) or not valid_cost(adjusted):
            return None
        result.append(dict(scenario=label, legacy_sync_per_cta=ordinary, corrected_sync_per_cta=ordinary+repeated,
                           existing_other_sync_per_cta=ordinary-repeated, missing_sync_per_cta=repeated,
                           added_sync_ns=added, raw_legacy_ns=raw, legacy_ns=published, corrected_ns=adjusted))
    return tuple(result)


def compare_services(row, default, minimum):
    proofs = [synchronization_prices(arm) for arm in (default, row)]
    # A missing witness on either arm keeps the complete legacy pair.
    corrected = all(proof is not None for proof in proofs)
    costs = []
    for arm, proof in zip((default, row), proofs, strict=True):
        scenarios = (tuple((field["scenario"], field["corrected_ns"]) for field in proof) if corrected and proof else
                     tuple((label, arm["work"].get(key)) for label, key, _, _ in SERVICE_SCENARIOS))
        costs.append(WaveCost(POLICY, scenarios))
    fields = ("reference", "candidate")
    quote = {field: dict(cost.report_scenarios_ns) for field, cost in zip(fields, costs, strict=True)}
    if corrected:
        quote["synchronization"] = dict(zip(fields, proofs, strict=True))
    else:
        quote["synchronization_unavailable"] = [field for field, proof in zip(fields, proofs, strict=True) if proof is None]
    return WaveAdmission(minimum).compare(*costs), quote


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


def price_repeated_exchange(row, default):
    from ...core.profiles import DEFAULT_ADVANTAGE_RATIO

    rejected = dict(possible_without_pressure=False, qualified=False)
    old, new = default["plan"], row["plan"]
    if not repeated_cross_wave(old) or not new.get("available"):
        return dict(rejected, reason="no complete repeated reduction plan"), None
    original, proposed = old["operations"], new["operations"]
    if not all(proven_frequency(site) for site in (*original, *proposed)):
        return dict(rejected, reason="collective execution frequency is unavailable"), None
    if [semantics(s) for s in original] != [semantics(s) for s in proposed]:
        return dict(rejected, reason="collective domains or execution frequencies differ"), None
    local = []
    for before, after in zip(original, proposed):
        if after["cross_warp"] and not before["cross_warp"]:
            return dict(rejected, reason="introduces another cross-wave collective"), None
        if before["operation_name"] == "tt.reduce" and before["cross_warp"] and not after["cross_warp"] and before["frequency"] > 1:
            local.append(before["frequency"])
    if not local:
        return dict(rejected, reason="no loop-carried repetition of a removed shared stage"), None
    stages = (SYNC_SITES, "collective_shared_read_active_warp_issues",
              "collective_shared_write_active_warp_issues")
    paired = {k: [old["values"][k], new["values"][k]] for k in stages}
    if any(after >= before for before, after in paired.values()):
        return dict(rejected, reason="counted collective shared work does not strictly fall"), None
    base, candidate = default["work"], row["work"]
    if not base.get("available") or not candidate.get("available"):
        return dict(rejected, reason="structural service unavailable"), None
    if base["execution_context_sha256"] != candidate["execution_context_sha256"]:
        raise ValueError("candidate launch differs from compiler seed")
    price, quote = compare_services(row, default, 1 / DEFAULT_ADVANTAGE_RATIO)
    priced = dict(rejected, predicted=[value for _, value in price.scenario_speedups], service_prices_ns=quote)
    if not price.comparable:
        return dict(priced, reason="structural service unavailable"), price
    if not price.qualifies:
        return dict(priced, reason="estimated savings below the deployment threshold"), price
    for scenario in ("per_cta", "eight_trip_per_cta"):
        earlier, later = base.get(scenario) or {}, candidate.get(scenario) or {}
        fields = ("lds_bytes", "barriers", "vmem_wave_packets", "global_payload_bytes", "compute_service_ns_cu")
        if not all(finite_work(work.get(field)) for work in (earlier, later) for field in fields):
            return dict(priced, reason="whole-CTA exchange or issue demand is unavailable"), price
        # Per-CTA totals include retained convert_layout, even outside the reduction loop.
        if not (later["lds_bytes"] < earlier["lds_bytes"] and later["barriers"] < earlier["barriers"]
                and later["vmem_wave_packets"] < earlier["vmem_wave_packets"]
                and all(at_most(later[k], earlier[k]) for k in ("global_payload_bytes", "compute_service_ns_cu"))):
            return dict(priced, reason="whole-CTA exchange or issue demand does not fall"), price
    dependency = [(work.get("wave_exposure") or {}).get("dependency_window_ns") for work in (candidate, base)]
    if not all(map(finite_work, dependency)):
        return dict(priced, reason="dependency window is unavailable"), price
    if not at_most(*dependency):
        return dict(priced, reason="longer dependency window"), price
    return dict(priced, possible_without_pressure=True, localized_invocations_per_cta=local, collective_service=paired), price


def apply_capacity(metrics, row, default, resources):
    capacities = {pack: [residency(resources, record, pack) for record in (default, row)]
                  for pack in ("packed", "unpacked")}
    supply = compare_issue_supply(row["grid"], resources["compute_units"], resources["issue_partitions"],
                                  [default["warps"], row["warps"]], capacities, "single-wave")
    return dict(metrics, qualified=supply["qualified"], issue_supply=supply)


def compare(row, default, resources):
    """Compare service prices and capacity for callers that only need metrics."""
    metrics, _ = price_repeated_exchange(row, default)
    return apply_capacity(metrics, row, default, resources) if metrics["possible_without_pressure"] else metrics

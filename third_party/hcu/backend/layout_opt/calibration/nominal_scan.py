"""Compose independently measured scan costs with residual resource demand."""

from functools import cache
import json
from math import isfinite, prod

from ..core.resources import price_path


@cache
def scan_prices():
    source = price_path("nominal-scan-prices.json")
    prices = json.loads(source.read_bytes())["additive_i32_forward_scan"]
    return {(row["elements"], row["threads_per_warp"], row["warps_per_cta"],
             row["size_per_thread"], row["ctas"]): row["ns"] for row in prices}


def adjust_opaque_scan(score, grid, hardware):
    """Replace structural scan approximations with a matched nominal service."""
    scans = score.get("integer_scan_services")
    exposure = score.get("wave_exposure")
    if not scans or not exposure or score.get("aggregate_execution_available") is False:
        return score
    h = hardware["parameters"]
    ctas = prod(grid)
    cus = min(ctas, hardware["resources"]["compute_units"]["value"])
    if cus <= 0:
        return score
    low, high_count = divmod(ctas, cus)
    groups = [(cus - high_count, low)]
    if high_count:
        groups.append((high_count, low + 1))
    if groups[-1][1] > exposure["optimistic_resident_ctas_per_cu"]:
        return score

    remaining = dict(score["per_cta"])
    measured_ns = 0.
    per_scan = []
    prices = scan_prices()
    for scan in scans:
        geometry = tuple(scan[key] for key in ("elements", "threads_per_warp", "warps_per_cta", "size_per_thread"))
        values = [(count, prices.get((*geometry, capacity))) for count, capacity in groups]
        if any(ns is None for _, ns in values):
            continue
        ns = sum(count * ns for count, ns in values) / cus * scan["trip_count"]
        if not isfinite(ns) or ns <= 0:
            continue
        for key, value in scan["original_per_cta"].items():
            remaining[key] = max(0., remaining[key] - value)
        measured_ns += ns
        per_scan.append(dict(index=scan["scan_index"], trip_count=scan["trip_count"], cost_ns=ns))
    if not per_scan:
        return score

    cta_rounds = ctas / cus
    residual_ns = max(remaining["compute_service_ns_cu"] * cta_rounds,
                      remaining["vmem_wave_packets"] * cta_rounds * h["global_batch_interval"]["value"],
                      remaining["global_payload_bytes"] * ctas / h["global_bandwidth"]["value"],
                      remaining["lds_bytes"] * cta_rounds / h["shared_bandwidth"]["value"],
                      remaining["shuffle_bytes"] * cta_rounds / h["wave_exchange_bandwidth"]["value"])
    residual_ns += remaining["barriers"] * cta_rounds * h["barrier_latency"]["value"]
    return dict(score, service_demand_ns=residual_ns + measured_ns,
                nominal_scan_service=dict(original_ns=score["service_demand_ns"], scan_ns=measured_ns,
                                          residual_ns=residual_ns, scans=per_scan))

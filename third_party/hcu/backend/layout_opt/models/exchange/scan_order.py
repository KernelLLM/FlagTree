"""Report normal-TTGIR scan costs for admitted same-width layouts."""

from collections import defaultdict
import json
from math import isfinite

from ...calibration.nominal_scan import adjust_opaque_scan


def _scan_work(score, grid, hardware):
    facts = score.get("normal_scan_projection", {})
    if not score.get("available") or facts.get("disjoint_stores", 0) < 2:
        return None
    scans = facts["integer_scan_services"]
    per_cta = dict(score["per_cta"])
    saved = facts["disjoint_global_bytes_per_cta"]
    if not isfinite(saved) or not 0 < saved <= per_cta["global_payload_bytes"]:
        return None
    per_cta["global_payload_bytes"] -= saved
    estimated = adjust_opaque_scan(dict(score, per_cta=per_cta, integer_scan_services=scans), grid, hardware)
    actual = estimated.get("nominal_scan_service")
    if not actual or len(actual["scans"]) != len(scans):
        return None
    work = estimated["service_demand_ns"]
    return work if isfinite(work) and work > 0 else None


def normal_scan_scores(admitted, load_normal, native, context, price, grid):
    hardware = json.loads(price).get("hardware_profile")
    if hardware is None:
        return {}
    groups = defaultdict(list)
    for row in admitted:
        groups[row["num_warps"]].append(row)
    evidence = {}
    for width, rows in groups.items():
        if len(rows) < 2:
            continue
        scores = []
        for row in rows:
            try:
                normal = load_normal(row)
                if normal is None:
                    break
                physical = json.loads(native.projected_structural_service(normal, context, price, grid))
                cost = _scan_work(physical, grid, hardware)
            except (TypeError, KeyError, OSError, ValueError, RuntimeError):
                break
            if cost is None:
                break
            scores.append((cost, row))
        if len(scores) == len(rows):
            ranked = sorted(scores, key=lambda item: item[0])
            evidence[width] = [dict(trial=row["trial"], nominal_work_ns=cost) for cost, row in ranked]
    return evidence

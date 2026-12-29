"""Conditional whole-batch envelopes from the frozen interpolation support.

A native workload estimate is a sequence of componentwise medians, endpoint
holds and convex interpolations on (issue, completion - issue). Enclosing
*all* anchors of a scope contains every one of those values, including the
ones left after a page/role filter. This is a statement about model inputs,
not the variability of a device. Never extrapolate a hardware price.
"""
from collections import Counter, defaultdict
from math import isfinite

from .batch_return import packet_range


def _scope(record):
    return tuple(record[k] for k in ("direction", "lane_bytes", "waves_per_cta", "packets"))


def _box(anchors):
    if not anchors:
        raise ValueError("missing-batch-anchor")
    issue, tail = [], []
    for point in anchors:
        a, t = point["issue_ns"], point["completion_ns"]
        if not all(type(x) in (int, float) and isfinite(x) for x in (a, t)) or not 0 <= a <= t or t <= 0:
            raise ValueError("invalid-batch-anchor")
        issue.append(a)
        tail.append(t - a)
    return dict(anchors=len(anchors), issue_ns=[min(issue), max(issue)], residual_ns=[min(tail), max(tail)])


def workload_bounds(raw, rates, work, bound):
    """Require an exhaustive one-to-one class inventory before closing a gap."""
    prices = rates.get("buffer_concurrency") or {}
    layer = raw["global_buffer_linear_pricing"]
    if (not prices.get("source") or prices["source"] != layer.get("source")
            or layer.get("sensitivity") or not raw.get("profile_payload_sha256")
            or not raw.get("execution_context_sha256")):
        raise ValueError("unbound-batch-profile")
    pending = {}
    width = raw["num_warps"]
    expected, inventory = Counter(), Counter()
    for op, row in work.items():
        span = packet_range(row)
        lane = row.get("lane_bytes_min")
        if (not span or span[0] != span[1] or type(lane) is not int or lane <= 0
                or lane != row.get("lane_bytes_max") or row["replica_reference_bytes"]):
            raise ValueError("ambiguous-batch-geometry")
        key = (row["direction"], lane, width, span[0])
        if op not in bound:
            pending[op] = key
        expected[key] += row["wave_batches"]
    direct = (raw.get("buffer_concurrency") or {}).get("batches") or ()
    unresolved, masked = set(), set()
    for b in (*direct, *layer["batches"]):
        key = _scope(b)
        inventory[key] += b["wave_batches"]
        if b.get("pricing_level") == "workload":
            if b.get("method") not in ("workload-same", "workload-linear", "workload-linear-bounded",
                                       "workload-boundary") or type(b.get("wave")) is not int or not 0 <= b["wave"] < width:
                raise ValueError("unbound-workload-interpolation")
            unresolved.add(key)
        if b.get("geometry") != "regular":
            masked.add(key)
    if expected != inventory or set(pending.values()) != unresolved:
        raise ValueError("ambiguous-batch-inventory")
    groups = defaultdict(list)
    for row in prices["cases"]:
        if (key := _scope(row)) in unresolved:
            groups[key].append(row)
    for row in prices.get("static_packet_cases", ()):
        if (key := _scope(row)) in unresolved & masked:
            if len(row["wave_endpoints"]) != width:
                raise ValueError("incomplete-static-batch-anchors")
            groups[key].extend(row["wave_endpoints"])
    boxes = {k: _box(groups[k]) for k in unresolved}
    return {op: dict(boxes[k], scope=list(k)) for op, k in pending.items()}

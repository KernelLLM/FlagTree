"""Global-memory service per CTA region visit, not a kernel completion time.

All three demands are linear for a fixed exposure. Wave packet service is
serial wave work (no assumed VALU partition speedup). Payload and segment
pressure share ONE device link. Its per-CTA share is a scenario, not an
assertion about cache hits, DRAM transactions or actual device occupancy.
"""
import json
from math import isfinite, prod, ulp


_SIDES = ("reference", "candidate", "delta")
_FIELDS = ("active_groups", "projected_segments", "projected_bytes")


def _number(value):
    if type(value) not in (int, float) or value < 0 or not isfinite(value):
        raise ValueError("invalid-visit-service-value")
    return value


def prices(payload, grid, tariff):
    """Use the same hardware payload as the native projection. No new table."""
    from ...core.profiles import evaluator_fields
    hw = evaluator_fields(payload)["hardware_profile"]
    params, resources = hw["parameters"], hw["resources"]
    issue, link = params["global_batch_interval"], params["global_bandwidth"]
    cus = resources["compute_units"]["value"]
    size = resources["memory_segment_bytes"]["value"]
    if (hw["target"] != "gfx936" or hw["wave_size"] != 64
            or (issue["domain"], issue["unit"]) != ("wave", "ns")
            or (link["domain"], link["unit"]) != ("device", "byte/ns")
            or type(size) is not int or size <= 0 or size & (size - 1)
            or type(cus) is not int or cus <= 0 or not grid
            or any(type(n) is not int or n <= 0 for n in grid)
            or not _number(tariff) or _number(issue["value"]) != tariff
            or not _number(link["value"])):
        raise ValueError("unbound-memory-service-profile")
    # A local visit has no proof of simultaneous demand from other CUs.
    # Keep both isolated and shared bandwidth, without multiplying by grid.
    return dict(wave_packet_ns=tariff, device_bytes_per_ns=link["value"],
                segment_bytes=size, grid_ctas=prod(grid), compute_units=cus,
                sharing_cus=[1, min(cus, prod(grid))], empty_issue_fraction=[0, 1])


def _interval(lo, hi):
    if not (isfinite(lo) and isfinite(hi) and lo <= hi):
        raise ValueError("invalid-visit-service-interval")
    return [lo, hi]


def _scaled(values, factor, sharing=(1, 1)):
    result = {}
    for name, interval in zip(_SIDES, values, strict=True):
        lo, hi = interval
        # Both layouts use the same share, including for negative deltas.
        start, end = sharing
        result[name] = _interval(lo * factor * (end if lo < 0 else start),
                                 hi * factor * (end if hi > 0 else start))
    return result


def _bottleneck(*terms):
    """Bound max(X)-max(Y) using common resource differences.

    A winning Y_j implies max(X)-max(Y) >= X_j-Y_j. A winning X_i
    supplies the converse upper bound. Never subtract two uncorrelated
    maxima to estimate the effect of the same dynamic mask.
    """
    a, b = ([max(t[name][side] for t in terms) for side in (0, 1)]
            for name in ("reference", "candidate"))
    lo = min(t["delta"][0] for t in terms if t["candidate"][1] >= b[0])
    hi = max(t["delta"][1] for t in terms if t["reference"][1] >= a[0])
    # Also intersect with the absolute ranges. For example, when two
    # resources tie on only one side, their individual deltas can disagree.
    lower, upper = max(lo, a[0] - b[1]), min(hi, a[1] - b[0])
    if lower > upper:
        # Scaling the difference and subtracting scaled endpoints can
        # disagree at roundoff. Retain the joint result in that case.
        if lower - upper > 8 * ulp(max(a[1], b[1])):
            raise ValueError("inconsistent-service-envelope")
        lower, upper = lo, hi
    return dict(reference=a, candidate=b, delta=_interval(lower, upper))


def _inventory(rows, ids, region, work, segment_bytes):
    # Check coverage against the native unmasked projection. Dropping a
    # missing site (even a common one) is unsafe for a max of resources.
    sites = [rows[i] for i in ids]
    if (not sites or any(s["region"] != region or s["segment_bytes"] != segment_bytes for s in sites)
            or sum(s["packets"] for s in sites) != _number(work["global_wave_packets"])
            or sum(s["elements"] * s["element_bytes"] * s["copies"] for s in sites)
            != _number(work["global_payload_bytes"])):
        raise ValueError("unreconciled-memory-inventory")
    inventory = dict(nominal_packets=work["global_wave_packets"])
    for field in _FIELDS:
        inventory[field] = _interval(*(sum(_number(s[field][i]) for s in sites) for i in (0, 1)))
    if inventory["active_groups"][1] > inventory["nominal_packets"]:
        raise ValueError("invalid-active-packet-bound")
    return inventory


def price_region(rates, region, pair, before, after):
    """Use P1.6 joint intervals. Sum work over sites before taking a maximum."""
    ids = pair["sites"]
    if len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("invalid-memory-sites")
    left, right = (_inventory(arm["bounds"], ids, region, arm["work"][region], rates["segment_bytes"])
                   for arm in (before, after))
    return price_work(rates, left, right, pair)


def price_work(rates, left, right, pair):
    """A future grid model may narrow sharing_cus for a known scenario."""
    n, m = left["nominal_packets"], right["nominal_packets"]
    start, end = rates["sharing_cus"]
    if not 1 <= start <= end <= min(rates["grid_ctas"], rates["compute_units"]):
        raise ValueError("invalid-bandwidth-sharing-domain")

    def counts(field):
        lo, hi = pair[field]
        _interval(lo, hi)
        delta = _interval(max(lo, left[field][0] - right[field][1]),
                          min(hi, left[field][1] - right[field][0]))
        return left[field], right[field], delta

    # G + h*(N-G), h in [0,1]. Active-only and nominal issue are two
    # endpoints of the same demand. The unknown h is shared by both arms.
    a, b, delta = counts("active_groups")
    issue = _scaled(([a[0], n], [b[0], m], [min(delta[0], n-m), max(delta[1], n-m)]),
                    rates["wave_packet_ns"])
    per_byte = 1. / rates["device_bytes_per_ns"]
    # Projected bytes already include physical replicas. The segment count
    # is an alternative load on the same link, not extra payload.
    payload = _scaled(counts("projected_bytes"), per_byte)
    segments = _scaled(counts("projected_segments"), rates["segment_bytes"] * per_byte)
    device = _bottleneck(payload, segments)
    device_terms = [device[name] for name in _SIDES]
    shared = _scaled(device_terms, 1., (start, end))
    # Endpoints are sensitivity probes only. Maxima can switch winners
    # inside the domain, so bound the full interval for the visit gate.
    endpoints = [_bottleneck(issue, _scaled(device_terms, u)) for u in (start, end)]
    return dict(reference_work=left, candidate_work=right, issue_ns=issue,
                device_payload_ns=payload, device_segments_ns=segments, device_link_ns=device,
                sharing_endpoints_ns=endpoints, memory_ns=_bottleneck(issue, shared))


def combine(valu_left, valu_right, memory):
    """Keep the two existing local VALU overlap scenarios interval-valued."""
    valu = dict(reference=[valu_left]*2, candidate=[valu_right]*2,
                delta=[valu_left - valu_right]*2)
    serial = {name: _interval(*(x + y for x, y in zip(valu[name], memory[name], strict=True)))
              for name in _SIDES}
    return dict(overlap=_bottleneck(valu, memory), serial=serial)

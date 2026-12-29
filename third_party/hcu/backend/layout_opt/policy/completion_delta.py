"""Paired completion differences for already scheduled Normal layouts.

Negative differences denote a saving. Only paired endpoints on the same
clock can participate in an ordering. Counts have no independent vote.
"""
from math import ceil, isfinite, isclose

from ..core.cost import valid_cost
from ..core.dominance import comparison


def envelope(pairs):
    """The score is worst candidate minus reference. Zero requires a strict witness."""
    if not pairs or any(len(pair) != 2 or not all(map(valid_cost, pair)) for pair in pairs):
        return None
    changes = [0. if isclose(new, old, rel_tol=1e-9) else new - old for old, new in pairs]
    if not all(map(isfinite, changes)):
        return None
    result = comparison((-x, -x) for x in changes)
    if not result:
        return None
    return dict(worst_ns=result["worst"], best_ns=result["best"], nominal_ns=changes[0],
                non_regressing=result["dominance"] in ("strict", "weak"))


def _work(point, rates):
    """Stress packet and group serialization on the busiest balanced CU.

    Both views share one issue port. Payload uses the device link. No cache
    hits or cross-CTA reuse are credited. This is a model scenario, not a
    bound on arbitrary backend wait placement.
    """
    placement = point["partition_placement"]
    g, u = placement["grid_ctas"], placement["compute_units"]
    w, p = placement["waves_per_cta"], placement["partitions"]
    if not all(type(x) is int and x > 0 for x in (g, u, w, p)):
        raise ValueError("invalid launch")
    receipt = point["service_receipt"]
    domain = receipt.get("buffer_domain")
    if not domain:
        if receipt["memory"].get("wave_batches"):
            raise ValueError("missing work")
        return 0., 0., 0.
    c = domain["counts"]
    size, extra, packets, groups = (c[k] for k in ("primary_bytes", "replica_bytes", "wave_packets", "wave_batches"))
    if (not domain.get("proof_sha256") or c.get("unknown") or
            any(type(v) is not int or v < 0 for v in (size, extra, packets, groups)) or
            groups > packets or not groups and (packets or size or extra)):
        raise ValueError("incomplete work")
    # Vary the granularity from one dispatch per batch to one per packet.
    # Do not assume one global latency per request.
    active = min(g, u)
    issue = min(p, w * ceil(g / active))
    return ((size + extra) / rates["global_bandwidth"],
            ceil(groups / active) * rates["global_batch_interval"] / issue,
            ceil(packets / active) * rates["global_batch_interval"] / issue)


def calendar(old, new, rates, *, queues=()):
    """Reprice coupled endpoints. Calendar, bottleneck and port time overlap."""
    if not rates or not all(valid_cost(rates.get(k)) for k in ("global_bandwidth", "global_batch_interval")):
        return None
    try:
        points = (old, new)
        bindings = [x["partition_placement"] for x in points]
        if any(bindings[0][k] != bindings[1][k] for k in ("compute_units", "grid_ctas", "partitions")):
            return None
        work = [_work(x, rates) for x in points]
        nominal = tuple(x["predicted_ns"] for x in points)
        if not all(map(valid_cost, nominal)):
            return None
        # Include the fully overlapped bottleneck as a separate paired
        # scenario. A longer dependency chain can remain hidden by demand.
        if any(not valid_cost(x[k]) for x in points for k in ("critical_path_ns", "resource_demand_ns")):
            return None
        busy = tuple(max(x["critical_path_ns"], x["resource_demand_ns"]) for x in points)
        cases = [nominal, busy]
        for mode in (1, 2):
            cases.append(tuple(max(t, w[0], w[mode]) for t, w in zip(nominal, work)))
        # The same issue work can be completely hidden by the scheduled
        # bottleneck on one arm, but newly exposed on the other. Model only
        # the unmatched part and cap it at the observed slack T - busy.
        # Never add a second packet charge to T or charge path + issue.
        labels = ["calendar", "overlap", "groups", "packets"]
        for name, pressure in (
                ("critical_path", tuple(x["critical_path_ns"] for x in points)),
                ("payload", tuple(w[0] for w in work)),
                ("issue_groups", tuple(w[1] for w in work)),
                ("issue_packets", tuple(w[2] for w in work))):
            common = min(pressure)
            # Growth already visible in the bound is paid. Only the
            # residual can consume slack. These are alternatives, not a sum.
            exposed = tuple(b + min(max(0., t - b), max(0., q - common - (b - min(busy))))
                            for b, t, q in zip(busy, nominal, pressure))
            cases.append(exposed)
            labels.append(name)
        if queues is None:
            return None
        if queues:
            # Let k >= 1 be the same number of effective outstanding
            # requests on both arms. The resource demand is busy/k. If
            # both T and max(T,busy) dominate, max(T,busy/k) also dominates
            # for every k. The queue is already part of T, never add it.
            if len(queues) != 2 or not all(map(valid_cost, queues)):
                return None
            cases.append(tuple(max(t, q) for t, q in zip(nominal, queues)))
            labels.append("serialized_returns")
        verdict = envelope(cases)
        if verdict:
            verdict["endpoints_ns"] = dict(zip(labels, cases))
        return verdict
    except (ArithmeticError, ValueError, KeyError, TypeError):
        return None


def supply(reference, candidate, a, b, grid, profile):
    """Reprice a bound per-CTA service at both register packing endpoints.

    Each partition can consume one ready wave per issue opportunity.
    Carry the actual number of resident CTAs into the latency and tail
    terms, not a second independent comparison of occupancy counters.
    """
    caps = profile["caps"]
    cu, partitions = caps["compute_units"], profile["partitions"]
    if not all(type(v) is int and v > 0 for v in (grid, cu, partitions)):
        return None
    batches = ceil(grid / cu)
    def price(inventory, arm, packing, endpoint):
        width = inventory["width"]
        waves = arm["waves"][packing]
        if width <= 0 or waves % width or waves < width:
            raise ValueError("invalid wave supply")
        resident = min(batches, waves // width)
        full, tail = divmod(batches, resident)
        # Cost is for one CTA at min(width, partitions) active partitions.
        # Recover the issue work, keeping serial latency and barrier terms
        # on the CTA path. Distinct CTA waves can share idle partitions.
        recipe = arm["request_recipe"]
        chain = recipe["ready_base_ns"][endpoint] + arm["vm"] + recipe["latency_ns"]
        issue = (arm["core"] + arm["vm"]) * min(width, partitions)
        def finish(count):
            if not count:
                return 0.
            ready = min(count * width, partitions)
            return max(chain, count * issue / ready, count * arm["link"],
                       count * (arm["collective"] + arm["conversion"][endpoint]))
        return full * finish(resident) + finish(tail)
    # Include the single-CTA (fill/drain) case separately. An increase
    # in resident rounds can be hidden only if the total service permits it.
    pairs = [(price(reference, a, i, j), price(candidate, b, i, j))
             for i in (0, 1) for j in (0, 1)]
    pairs.extend(zip(a["cost"], b["cost"], strict=True))
    result = envelope(pairs)
    if result:
        result["endpoints_ns"] = [list(pair) for pair in pairs]
    return result


def verdict(info):
    """One diagnostic classification. Retain the cause on the receipt."""
    if info.get("hard") or not info.get("pair"):
        return "invalid-candidate"
    if info.get("qualified"):
        return "selected-for-review"
    proof = info.get("support", {}).get("completion", ())
    if (any(x["worst_ns"] > 0 for x in proof) or info.get("conflicts")
            or info.get("direction") in ("slower", "tie")):
        return "non-dominating-candidate"
    return "unbounded-performance-delta"

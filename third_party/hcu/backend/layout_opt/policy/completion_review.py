"""Check that a deployment claim covers the work that changed.

A service bound and a dependency chain can overlap. Neither the sum nor a
calendar alone certifies the direction of a tradeoff. Use existing matched
resource observations, never a count of how many profiles voted for a gain.
"""
from math import isclose

from ..core.cost import RESOURCE_ADMISSION_SOURCE, RESOURCE_CTA_DEMAND_INCREASE, valid_cost
from ..core.identity import candidate_key
from ..core.profiles import UNIFIED_V2, deployment_limits

TRADEOFF = "uncorroborated-path-service-tradeoff"
ENDPOINT = "unpriced-service-without-grid-headroom"
LINEAR = "global-buffer-linear-pricing-unvalidated"


def _resource_disagrees(observation):
    if (not observation.get("comparable") or not observation.get("supply_comparable")
            or RESOURCE_CTA_DEMAND_INCREASE not in (observation.get("reasons") or ())):
        return False
    ratios = observation.get("scenarios") or {}
    return ({"nominal", "eight-trip"} <= ratios.keys()
            and all(valid_cost(r) and r <= 1.0 + 1e-9
                    for r in (*ratios.values(), observation.get("envelope_speedup"))))


def _tradeoff(old, new):
    # Only the linear memory calendar carries this unvalidated overlap.
    if (LINEAR not in deployment_limits(old) or LINEAR not in deployment_limits(new)
            or old.get("failure") or new.get("failure")
            or "calendar_demand_pruned" in old or "calendar_demand_pruned" in new):
        return False
    path, demand = old.get("critical_path_ns"), old.get("resource_demand_ns")
    other, service = new.get("critical_path_ns"), new.get("resource_demand_ns")
    if not all(map(valid_cost, (path, demand, other, service))):
        return False
    return (not isclose(path, other, rel_tol=1e-9) and not isclose(demand, service, rel_tol=1e-9)
            and (other > path) != (service > demand))


def _lost_endpoint(old, new):
    # Losing the reference's calibrated endpoint on a single round leaves
    # no extra blocks that could realize a projected occupancy increase.
    placement = old.get("partition_placement") or {}
    count, units = placement.get("grid_ctas"), placement.get("compute_units")
    return (type(count) is int and type(units) is int and 0 < count <= units
            and not old.get("failure") and valid_cost(old.get("predicted_ns"))
            and str(new.get("failure") or "").startswith("missing buffer concurrency endpoint")
            and not valid_cost(new.get("predicted_ns")))


def completion_conflicts(report, base, queue, observations):
    """Return keyed exclusions for the post-ranking review of Normal pairs."""
    if not base or report.get("layout_opt_policy") != UNIFIED_V2:
        return {}
    rows = {candidate_key(r): r for r in report.get("unified_rows", ())}
    result = {}
    for choice in queue:
        key = candidate_key(choice)
        row = rows.get(key)
        if (not row or not choice.get("materialized_input_sha256")
                or row.get("materialized_input_sha256") != choice["materialized_input_sha256"]):
            continue
        before, after = base.get("scenarios"), row.get("scenarios")
        if not before or not after or len(before) != len(after):
            continue
        pairs = list(zip(before, after))
        if any(not a.get("profile_sha256") or a["profile_sha256"] != b.get("profile_sha256")
               for a, b in pairs):
            continue
        if choice.get("source") == RESOURCE_ADMISSION_SOURCE and key[0] != base["num_warps"]:
            if any(_lost_endpoint(a, b) for a, b in pairs):
                result[key] = ENDPOINT
        elif (choice.get("source") == "unified-event-calendar"
              and _resource_disagrees(observations.get(key) or {})
              and all(_tradeoff(a, b) for a, b in pairs)):
            result[key] = TRADEOFF
    return result

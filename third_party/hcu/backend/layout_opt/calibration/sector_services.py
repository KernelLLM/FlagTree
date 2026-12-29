"""Compare projected fixed-tile layouts using shared HCU buffer-service measurements."""

from collections import Counter
import math

from ..core.cost import has_aggregate_execution

from ..scheduling.issue_envelope import minimum_traffic_speedup, traffic_planes


def read_service(scene, prices):
    total = 0.
    unpriced = Counter()
    for batch in scene["batch_widths"]:
        if batch["effect"] != "read":
            continue
        width = batch["bytes"]
        stride = batch["lane_stride"]
        price = None
        if batch["lanes"] == 64 and stride is not None and stride > 0 and stride % width == 0:
            price = prices.get(str(stride//width), {}).get(str(width))
        if price is None:
            unpriced[width, stride, batch["lanes"]] += batch["count"]
        else:
            total += batch["count"]*price
    return total, unpriced


def dominates_coverage(baseline, candidate):
    """Check all shared pointer phases independently for each read/write service."""
    if baseline.keys() != candidate.keys():
        return False
    for access, sectors in baseline.items():
        for granularity, ref in sectors.items():
            current = candidate[access][granularity]
            common = ref.keys() & current.keys()
            if not common or any(current[phase] > ref[phase] for phase in common):
                return False
    return True


def comparable_scene(reference, alternate, prices):
    if reference["unknown"] or alternate["unknown"] or reference["scalar_sites"] != alternate["scalar_sites"]:
        return None
    if not dominates_coverage(reference["phase_requests"],alternate["phase_requests"]):
        return None
    for effect in ("read","write"):
        r, c = (scene["traffic"].get(effect,{}) for scene in (reference,alternate))
        if c.get("payload",0) > r.get("payload",0) or (effect=="write" and c.get("packets",0)>r.get("packets",0)):
            return None
    before, residual_before = read_service(reference,prices)
    after, residual_after = read_service(alternate,prices)
    if after<=0 or residual_before!=residual_after or before/after <= 1.02:
        return None
    return before,after


def evaluate(reference, candidate, grid, hardware, prices, *, allow_unpriced=False):
    """Bound the observed service improvement under both overlap endpoints."""
    base,base_geo = reference
    alt,alt_geo = candidate
    if not (all(map(has_aggregate_execution, (base, alt))) and base_geo["in_scope"] and alt_geo["in_scope"]):
        return None
    if not allow_unpriced and any("unpriced" in reason or "balanced-ownership" in reason for item in (base,alt)
                                  for reason in item["assumptions"]):
        return None
    exposure0,exposure1 = base["wave_exposure"],alt["wave_exposure"]
    if exposure1["effective_partitions"] < exposure0["effective_partitions"]:
        return None
    paired=[]
    for point, scene in base_geo["scenes"].items():
        service=comparable_scene(scene,alt_geo["scenes"][point],prices)
        if service is None:
            return None
        paired.append(service)
    scales=math.prod(grid)/min(math.prod(grid),hardware["resources"]["compute_units"]["value"])
    bound, series = [],[]
    for work,dup,nominal in (("per_cta","repeated_read_bytes_per_cta","service_demand_ns"),
                             ("eight_trip_per_cta","eight_trip_repeated_read_bytes_per_cta","eight_trip_demand_ns")):
        d, c = base[work],alt[work]
        if any(c[k] > d[k]+1e-9 for k in ("compute_service_ns_cu","lds_bytes","shuffle_bytes","barriers")):
            return None
        default_planes=traffic_planes(d,base[dup],exposure0,grid,hardware)
        current_planes=traffic_planes(c,alt[dup],exposure1,grid,hardware)
        worst,_ = minimum_traffic_speedup(default_planes,current_planes)
        if worst < 1.-1e-12:
            return None
        for before,after in paired:
            b,cost=before*scales,after*scales
            # If two services overlap, use max. If serialized, add the common
            # measured service. Dominance of each component preserves ordering
            # for every intermediate degree of overlap.
            bound.append(min(worst,b/cost))
            series.append((base[nominal]+b)/(alt[nominal]+cost))
    if min(series) <= 1.02:
        return None
    return dict(minimum_predicted_speedup=min(bound),predicted_speedup=min(series),
                minimum_cu_service_speedup=min(b/a for b,a in paired))


def stripe_improvement(reference, alternate):
    """Require reduced covered sectors at aligned and all common pointer phases."""
    if not reference["in_scope"] or not alternate["in_scope"]:
        return False
    for point, start in reference["scenes"].items():
        other = alternate["scenes"][point]
        if start["unknown"] or other["unknown"] or start["scalar_sites"]!=other["scalar_sites"]:
            return False
        if not any(b["effect"]=="read" and b["lane_stride"] is not None
                   and b["lane_stride"]>b["bytes"] for b in start["batch_widths"]):
            return False
        bases = {k:v for k,v in start["phase_requests"].items() if k.startswith("read:")}
        selected = {k:v for k,v in other["phase_requests"].items() if k.startswith("read:")}
        if not bases or bases.keys()!=selected.keys():
            return False
        for sector in ("32","64","128"):
            # Independent pointer roots may each occupy any of their common
            # phases. Sum the worst affine differences to bound their ratio.
            worst = 0.
            for key, ref in bases.items():
                a,b = ref[sector],selected[key][sector]
                phases=a.keys() & b.keys()
                if not phases:
                    return False
                worst += max(1.02*b[p]-a[p] for p in phases)
            if worst >= 0:
                return False
    return True

"""Whole-grid scenarios for the TTGIR paired service path.

Use balanced resident batches, not measured occupancy. CTA-local issue and
device-wide transfer have different exposure. A full-overlap projection and
a phase-ordered projection bracket scheduling assumptions, not device truth.
"""
from math import fsum, isfinite
import json

from ...core.cost import DEFAULT_ADMISSION, WaveCost
from ...scheduling.issue_supply import supply
from ..memory import visit_service
from . import launch_distribution as launch, paired_margin
from .addressing import READ_OPS
from .shared_loop_cost import _tree_bounds

_SIDES = ("reference", "candidate")
_PACKING = ("packed", "unpacked")
_RESOURCES = ("compute", "issue", "link")
_CAPS = ("compute_units", "max_ctas_per_cu", "max_threads_per_cta", "max_waves_per_cu",
         "register_words_per_cu", "register_allocation_words_per_wave",
         "shared_bytes_per_cu", "shared_allocation_bytes_per_cta")
_ZERO = (0., 0.)


def profile(payload, rates):
    """Bind to the same validated gfx936 payload as the visit model."""
    hw = json.loads(payload)["hardware_profile"]
    caps = {k: hw["resources"][k]["value"] for k in _CAPS}
    caps["wave_size"] = hw["wave_size"]
    if (caps["compute_units"] != rates["compute_units"] or caps["wave_size"] != 64
            or any(type(v) is not int or v < 1 for v in caps.values())
            or not 0 < rates["grid_ctas"] < 2**63):
        raise ValueError("invalid-grid-resources")

    def parameter(key, domain, unit):
        row = hw["parameters"][key]
        if (row["domain"], row["unit"]) != (domain, unit) or not visit_service._number(row["value"]):
            raise ValueError("invalid-grid-rate")
        return row["value"]

    return dict(caps=caps, grid_ctas=rates["grid_ctas"],
                scalar_group_ns=caps["wave_size"] / parameter("local_compute_rate", "CU", "element/ns"),
                read_latency_ns=parameter("global_latency", "wave", "ns"))


def _batches(grid, cus, resident):
    """At most two shapes. A partial row leaves some CUs one CTA lighter."""
    if resident < 1:
        raise ValueError("no-resident-cta")
    full, tail = divmod(grid, cus * resident)
    return [dict(repeat=count, ctas=n, active_cus=min(n, cus), hot_ctas=(n + cus - 1) // cus)
            for count, n in ((full, cus * resident), (1, tail)) if count and n]


def _residency(arm, model):
    caps = model["caps"]
    width, p = arm["width"], arm["pressure"]
    if type(width) is not int or not 0 < width * caps["wave_size"] <= caps["max_threads_per_cta"]:
        raise ValueError("invalid-cta-width")
    words = {k + "_words_per_thread": p.get(k + "_peak_words_per_thread") for k in _PACKING}
    if (p.get("available") is not True or p.get("unknown_values") != []
            or any(type(v) is not int or v < 0 for v in words.values())
            or words["packed_words_per_thread"] > words["unpacked_words_per_thread"]):
        raise ValueError("unknown-register-pressure")
    shared = p.get("shared_bytes")
    if p.get("shared_footprint_complete") is not True or type(shared) is not int or shared < 0:
        raise ValueError("unknown-shared-allocation")
    limit = caps["max_ctas_per_cu"]
    # Only the resident-wave component of supply is used. No partition
    # multiplier for serialized wave packets or CU-domain compute service.
    early = dict(pressure_available=True, num_warps=width, shared_candidates={"ttgir": shared}, **words)
    capacity = supply(early, caps, [limit], 1)
    result = {}
    for packing in _PACKING:
        resident = capacity[packing, "ttgir", limit][1] // width
        result[packing] = dict(resident_ctas=resident,
                               batches=_batches(model["grid_ctas"], caps["compute_units"], resident))
    return result


def _memory(quote, hot, ctas):
    # P1.7 already maximized payload and segment pressure on ONE link.
    # Scale the raw link, never the shared visit time.
    def scale(key, factor):
        return visit_service._scaled([quote[key][k] for k in (*_SIDES, "delta")], factor)

    return visit_service._bottleneck(scale("issue_ns", hot), scale("device_link_ns", ctas))


def _visit(tree, values):
    bounds, _ = _tree_bounds(tree, values)
    return [v if isfinite(v) else None for v in (bounds.low, bounds.high)]


def _loads(arm):
    """One ready-latency floor per read phase, conditional on an active load."""
    reads = {}
    sites = arm.get("access", {}).get("sites", ())
    for site, bound in zip(sites, arm.get("bounds", ()), strict=True):
        if site["op"] in READ_OPS:
            pair = reads.setdefault(bound["region"], [False, False])
            for i in (0, 1):
                pair[i] |= bound["active"][i] > 0
    return reads


def _inventory(arm, side, certificate, memory, model, valu):
    expected = set(certificate["priced_region_ids"])
    required = {op["region_id"] for op in certificate["operations"]
                if op["name"] not in {"scf.yield", "tt.return"}}
    work = arm["work"]
    reads = _loads(arm)
    if (required - work.keys() or (work.keys() | arm["regions"].keys()) - expected
            or (memory.keys() | reads.keys()) - work.keys()):
        raise ValueError("incomplete-grid-region-inventory")
    result = {}
    for region in sorted(work):
        w = work[region]
        cost = valu(w)
        scalar = visit_service._number(w["unclassified_scalar_wave_groups"]) * model["scalar_group_ns"]
        quote = memory.get(region)
        if not quote and (region in reads or visit_service._number(w["global_wave_packets"])
                          or visit_service._number(w["global_payload_bytes"])):
            raise ValueError("missing-grid-memory-service")
        # The certificate may contain an empty implicit else. Only an
        # operation-free (or terminator-only) absent arm contributes zero.
        result[region] = dict(
            compute=[cost + scalar] * 2, scalar_ns=scalar,
            issue=quote["issue_ns"][side] if quote else _ZERO,
            link=quote["device_link_ns"][side] if quote else _ZERO,
            ready=[model["read_latency_ns"] if active else 0. for active in reads.get(region, (False, False))])
    return result


def _project(tree, regions, plan, links):
    """Fold mutually exclusive arms and nested visit windows before batching."""
    total = {k: _visit(tree, {r: w[k] for r, w in regions.items()}) for k in _RESOURCES}
    result = {}
    for packing, scenario in plan.items():
        batches = []
        for batch in scenario["batches"]:
            hot, count = batch["hot_ctas"], batch["ctas"]
            # Different CTAs need not take the same arm. Project the
            # resource envelopes over a balanced batch. In the ordered
            # scenario each region completes before its successor starts.
            # Only device traffic is summed across all CTAs in this batch.
            # The busiest CU and the order of phases are not known.
            device = launch.subset(links, count)
            overlap = [None if not isfinite(device[i]) or any(t[i] is None for t in total.values()) else
                       max(hot * total["compute"][i], hot * total["issue"][i], device[i]) for i in (0, 1)]
            ordered = {r: [hot * w["compute"][i] + max(hot * w["issue"][i], count * w["link"][i],
                                                       w["ready"][i]) for i in (0, 1)]
                       for r, w in regions.items()}
            batches.append(batch | dict(overlap=overlap, ordered=_visit(tree, ordered)))
        for mode in ("overlap", "ordered"):
            result[packing + "-" + mode] = [
                None if any(b[mode][i] is None for b in batches) else
                fsum(b["repeat"] * b[mode][i] for b in batches) for i in (0, 1)]
        scenario["batches"] = batches
    return dict(per_visit_ns=regions, per_cta_ns=total, scenarios_ns=result)


def _differences(regions, memory):
    """Retain signed CTA resource bounds even without a finite loop count."""
    left, right = (regions[s] for s in _SIDES)
    values = {k: {} for k in _RESOURCES}
    for r in sorted(left.keys() | right.keys()):
        compute = [x.get(r, {}).get("compute", _ZERO)[0] for x in (left, right)]
        values["compute"][r] = [compute[0] - compute[1]] * 2
        for name, key in (("issue", "issue_ns"), ("link", "device_link_ns")):
            values[name][r] = memory[r][key]["delta"] if r in memory else _ZERO
    return values


def direction(intervals):
    """Direction of reference minus candidate work, with open infinities."""
    if not intervals:
        return "unknown"
    if all(lo == hi == 0 for lo, hi in intervals):
        return "equal"
    if all(lo is not None and lo >= 0 for lo, _ in intervals):
        return "nonincreasing"
    if all(hi is not None and hi <= 0 for _, hi in intervals):
        return "nondecreasing"
    return "mixed"


def _memory_only(result, before, after, memory, pair):
    """A proved logical access trace may survive extra layout conversions.

    Require independent normal trees with identical visits and a complete
    access pairing. This does not certify the conversions or their cost.
    """
    if not pair or not pair.get("proved") or not pair.get("conversion_delta") or not memory:
        return
    a, b = before["control"], after["control"]
    if any(a[k] != b[k] for k in ("origin", "context_sha256", "region_tree", "priced_region_ids")):
        return
    for arm in (before, after):
        if (len(arm["bounds"]) != pair["sites"] or any(not v.get("region") for v in arm["bounds"])
                or {v["region"] for v in arm["bounds"]} != memory.keys()):
            return
    tree = a["region_tree"]
    classes, groups = launch.paired(tree, before, after, result["grid_ctas"])

    def total(key):
        return launch.total(classes, {r: v[key]["delta"] for r, v in memory.items()})

    demand = dict(issue=total("issue_ns"), link=total("device_link_ns"))
    result["relative"] = dict(scope="global-memory-only", resource_delta_ns=demand,
                              visit_delta_ns=dict(memory=total("memory_ns")),
                              direction=direction(demand.values()), access_sha256=pair["logical_sha256"],
                              visit_tree=tree)
    if groups:
        result["launch_groups"] = groups


def _relative(classes, regions, memory, admission):
    """Signed work can be bounded before either absolute grid cost exists."""
    values = _differences(regions, memory)
    sides = {}
    for side in _SIDES:
        sides[side] = {key: {r: w[key] for r, w in regions[side].items()} for key in _RESOURCES}
    links = {k: launch.bounds(classes, v["link"]) for k, v in sides.items()}
    links["delta"] = launch.bounds(classes, values["link"])
    totals = {k: launch.total(classes, costs) for k, costs in values.items()}
    # One common issue/link bottleneck per visit under P1.7 sharing. These
    # work sums are not elapsed kernel time or an independent admission path.
    scenarios = {"overlap": {}, "serial": {}}
    candidates = {name: {} for name in scenarios}
    for r in values["compute"]:
        compute = [regions[s].get(r, {}).get("compute", _ZERO)[0] for s in _SIDES]
        if r in memory:
            combined = visit_service.combine(*compute, memory[r]["memory_ns"])
            for key in scenarios:
                scenarios[key][r] = combined[key]["delta"]
                candidates[key][r] = combined[key]["candidate"]
        else:
            for key, prices in scenarios.items():
                prices[r] = values["compute"][r]
                candidates[key][r] = [compute[1], compute[1]]
    work = {k: launch.total(classes, v) for k, v in scenarios.items()}
    relative = dict(scope="resource-work", resource_delta_ns=totals, visit_delta_ns=work,
                    direction=direction(totals.values()))
    return relative, values, links, paired_margin.prove(classes, scenarios, candidates, admission)


def _joint_batch(tree, arms, memory, differences, batch, links):
    """Cancel matched demands only at identical CTA and link exposure."""
    hot, n = batch["hot_ctas"], batch["ctas"]
    terms = [visit_service._scaled([*(arms[s]["per_cta_ns"][k] for s in _SIDES), differences[k]],
                                   hot) for k in ("compute", "issue")]
    terms.append({k: launch.subset(v, n) for k, v in links.items()})
    overlap = visit_service._bottleneck(*terms)["delta"]
    left, right = (arms[s]["per_visit_ns"] for s in _SIDES)
    ordered = {}
    for region in sorted(left.keys() | right.keys()):
        a, b = left.get(region, {}), right.get(region, {})
        change = hot * (a.get("compute", _ZERO)[0] - b.get("compute", _ZERO)[0])
        if region in memory:
            # The logical load and its predicate are paired. If it issues,
            # its ready floor is common, even when the packet counts differ.
            ready = dict(reference=a["ready"], candidate=b["ready"], delta=_ZERO)
            cost = visit_service._bottleneck(_memory(memory[region], hot, n), ready)
            ordered[region] = [change + d for d in cost["delta"]]
        else:
            ordered[region] = [change] * 2
    return dict(overlap=overlap, ordered=_visit(tree, ordered))


def _grid_delta(tree, arms, memory, result, links):
    values = {}
    for packing in _PACKING:
        a, b = (result["residency"][s][packing] for s in _SIDES)
        if a["resident_ctas"] != b["resident_ctas"]:
            # Different batch boundaries break common-exposure cancellation.
            for mode in ("overlap", "ordered"):
                name = packing + "-" + mode
                x, y = (arms[s]["scenarios_ns"][name] for s in _SIDES)
                values[name] = [x[0] - y[1], x[1] - y[0]]
            continue
        batches = [(row["repeat"], _joint_batch(tree, arms, memory, result["cta_delta_ns"], row, links))
                   for row in a["batches"]]
        for mode in ("overlap", "ordered"):
            values[packing + "-" + mode] = [fsum(n * d[mode][i] for n, d in batches) for i in (0, 1)]
    return values


def estimate(model, before, after, control, service, valu, *, access_pair=None, admission=DEFAULT_ADMISSION):
    """Project what is evidenced; a one-visit grid probe is never a price."""
    grid, cus = model["grid_ctas"], model["caps"]["compute_units"]
    memory = {r: v for r, v in service.items() if "fallback" not in v}
    once = {r: _memory(v, (grid + cus - 1) // cus, grid) for r, v in memory.items()}
    edges = before["edges"] ^ after["edges"]
    result = dict(status="partial", grid_ctas=grid, once_memory_ns=once,
                  changed_edges=len(edges), affected_paths=sorted({(a, b) for a, b, _ in edges}),
                  residency={}, limits=[])
    for side, arm in zip(_SIDES, (before, after)):
        try:
            result["residency"][side] = _residency(arm, model)
        except ValueError as exc:
            result["limits"].append(side + ":" + str(exc))
    if not control or not control["proved"]:
        result["limits"].append("missing-common-control")
        if (control and control.get("reason") == "different-layout-erased-normal-ssa-or-effects"
                and len(memory) == len(service)):
            _memory_only(result, before, after, memory, access_pair)
        return result
    result["control_sha256"] = control["control_sha256"]
    tree = result["visit_tree"] = control["region_tree"]
    try:
        if len(service) != len(memory):
            raise ValueError("missing-grid-memory-service")
        classes, groups = launch.paired(tree, before, after, grid)
        if groups:
            result["launch_groups"] = groups
        regions = {}
        blocked = None
        for side, arm in zip(_SIDES, (before, after)):
            unsupported = arm["limits"] - {"unresolved-reference-memory-geometry",
                                           "unresolved-candidate-memory-geometry"}
            if unsupported:
                blocked = blocked or "unsupported-grid-implementation:" + ",".join(sorted(arm["limits"]))
                if unsupported - {"multi-block-liveness-unproved"}:
                    raise ValueError(blocked)
            regions[side] = _inventory(arm, side, control, memory, model, valu)
        relative, differences, links, margin = _relative(classes, regions, memory, admission)
        result.update(relative=relative, active_margin=margin)
        # Multiple blocks can have a certified logical work difference even
        # when cross-block liveness is insufficient to price completion.
        if blocked:
            result["limits"].append(blocked)
        if result["limits"]:
            return result
        if len(classes) == 1:
            tree = classes[0][1]
        arms = {s: _project(tree, regions[s], result["residency"][s], links[s]) for s in _SIDES}
        result["cta_delta_ns"] = {k: _visit(tree, v) for k, v in differences.items()}
    except ValueError as exc:
        result["limits"].append(str(exc))
        return result
    result.update(arms)
    if any(t[1] is None for arm in arms.values() for t in arm["scenarios_ns"].values()):
        result["limits"].append("unbounded-dynamic-visits")
        result["status"] = "symbolic"
    else:
        result["delta_ns"] = _grid_delta(tree, arms, memory, result, links)
        result["status"] = "finite"
    return result


def compare(result, *, admission=DEFAULT_ADMISSION):
    """Use conservative absolute endpoints even when batch boundaries differ."""
    if result["status"] != "finite" or result["limits"] or result["changed_edges"]:
        return None
    prices = [WaveCost("paired-grid", tuple((k, v[i]) for k, v in result[s]["scenarios_ns"].items()))
              for i, s in enumerate(_SIDES)]
    absolute = admission.compare(*prices)
    if not absolute.comparable:
        return absolute
    # For D = R - C >= 0, R/C >= 1 + D_min / C_max. For uncertain
    # signs retain the independent absolute margin (never infer a gain).
    upper = result["candidate"]["scenarios_ns"]
    ratios = []
    for key, ratio in absolute.scenario_speedups:
        low = result["delta_ns"][key][0]
        if low >= 0:
            ratio = max(ratio, 1. + low / upper[key][1])
        ratios.append((key, ratio))
    return admission.compare_speedups(tuple(ratios))

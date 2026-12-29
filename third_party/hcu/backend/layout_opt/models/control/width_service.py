"""Service bounds for a narrower, logically matched Normal TTGIR launch."""

from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite, prod, ulp

from ...analysis.control_pairing import STAGE, _region_certificate
from ...core.budget import unified_task_budget
from ...core.cost import DIRECTION_ADMISSION
from ...core.dominance import classify
from ...scheduling.issue_supply import supply
from .. import paired_requests
from ..memory import visit_service as memory
from . import launch_distribution as launch, width_slots
from .active_groups import mask_uniformity
from .addressing import ACCESS_OPS, BUFFER_OPS, READ_OPS, access_operands, pair_accesses
from .default_source_cost import _resident_limit
from .grid_completion import _batches
from .memory_bounds import paired_bounds, request_bounds
from .segment_geometry import refine_site
from .shared_loop_cost import Bounds, _tree_bounds


POLICY = "paired-narrow-normal-service-v1"
_SIDES = ("reference", "candidate")
_PACKINGS = ("packed", "unpacked")
_MODES = ("overlap", "ordered")
_ZERO = (0., 0.)


def _digest(value):
    return sha256(value.encode()).hexdigest()


def _atomic_reductions(graph):
    """Give the control reader a leaf for each separately priced reduction."""
    reductions = {n["id"]: n for n in graph["nodes"] if n["operation"] == "tt.reduce"}
    bodies = [b for b in graph["blocks"] if b["parent_operation"] in reductions]
    if (len(bodies) != len(reductions) or len({b["parent_operation"] for b in bodies}) != len(reductions)
            or any(n["region_count"] != 1 or n["memory_effect"] != "none" for n in reductions.values())):
        raise ValueError("unbound-width-reduction-regions")
    internal = {oid for block in bodies for oid in block["operations"]}
    if any(n["region_count"] or n["memory_effect"] != "none" for n in graph["nodes"] if n["id"] in internal):
        raise ValueError("opaque-width-reduction-combiner")
    # Normal is never changed. The generic control reader visits this
    # leaf as a pure operation. The saved receipt keeps the true op name.
    extra_pure = {"arith.maxnumf", "arith.minnumf", "math.floor"}
    leaves = {n["id"]: n["operation"] for n in graph["nodes"] if n["operation"] in extra_pure
              and n["region_count"] == 0 and n["memory_effect"] == "none" and len(n["outputs"]) == 1}
    leaves.update({oid: n["operation"] for oid, n in reductions.items()})
    reduced = [n | dict(operation="tt.bitcast", region_count=0) if n["id"] in leaves else n
               for n in graph["nodes"] if n["id"] not in internal]
    return graph | dict(nodes=reduced, blocks=[b for b in graph["blocks"] if b not in bodies]), leaves


def _control(graph, closure, function, work):
    scope = closure["scoped_work"]
    if scope["structured_control"] or scope["cfg"]:
        summarized, leaves = _atomic_reductions(graph)
        tree, regions, ops, _ = _region_certificate(summarized, scope["structured_control"], function, scope["cfg"])
        ops = [op | dict(name=leaves[op["operation"]]) if op["operation"] in leaves else op for op in ops]
        required = {op["region_id"] for op in ops if op["name"] not in {"tt.return", "scf.yield"}}
    else:
        entry, = [n for n in graph["nodes"] if n["operation"] == "tt.func"]
        block, = [b for b in graph["blocks"] if b["parent_operation"] == entry["id"]]
        if block["region_index"] != 0:
            raise ValueError("unbound-width-entry-block")
        region = f"{function}/0.0"
        tree, regions, ops = dict(kind="root", region_id=region, children=[]), [region], []
        required = {region}
    if work.keys() - set(regions) or required - work.keys():
        raise ValueError("incomplete-width-region-work")
    return dict(region_tree=tree, operations=ops)


def _capacity(regs, arm, profile, grid):
    caps, width = profile["caps"], arm["width"]
    limit = _resident_limit(width, arm["shared"], grid, caps)
    if (width * caps["wave_size"] > caps["max_threads_per_cta"]
            or regs["pressure_available"] is not True):
        raise ValueError("missing-width-residency")
    fields = {f"{k}_words_per_thread": regs[f"{k}_words_per_thread"] for k in _PACKINGS}
    packed, unpacked = fields.values()
    # These are liveness sensitivity scenarios. Beyond the lane capacity
    # spills would need their own service receipts.
    from ..matrix_pressure import VGPRS_PER_LANE

    if any(type(n) is not int for n in (packed, unpacked)) or not 0 <= packed <= unpacked <= VGPRS_PER_LANE:
        raise ValueError("unpriced-width-register-pressure")
    footprint = dict(pressure_available=True, num_warps=width, shared_candidates={"normal": arm["shared"]}, **fields)
    slots = supply(footprint, caps, [limit], profile["partitions"])
    result = {k: slots[k, "normal", limit][1] // width for k in _PACKINGS}
    if not min(result.values()):
        raise ValueError("no-resident-width-cta")
    return result


def _buffer_packet_partitions(graph, nodes, requests, width):
    """Prove packet membership without assuming anything about offsets."""
    values = {v["id"]: v for v in graph["values"]}
    try:
        uniform = mask_uniformity(graph, values)
    except (KeyError, ValueError, TypeError, IndexError):
        uniform = {}
    for op, row in zip(nodes, requests, strict=True):
        if op["operation"] not in BUFFER_OPS:
            continue
        try:
            _, _, mask, payload = access_operands(op, values)
            geometric = dict(row)
            refine_site(geometric, values[payload], width, op["operation"] in READ_OPS, (0, 1))
            shape = geometric["geometry"]
            row["geometry"] = {k: shape[k] for k in ("shape", "packet_bits")}
            row["uniform_mask_bits"] = uniform.get(mask, 0)
        except (ArithmeticError, KeyError, ValueError, TypeError, IndexError):
            continue


def observe(arm, raw, profile, grid):
    """Reuse the exact Normal work, checking the common logical slot identities."""
    module, native, options, service, closure = raw
    context, text = options.layout_execution_context, module.str_nodebug()
    identity, binding = _digest(text), _digest(context)
    if (arm["program"] or identity != arm["normal_sha256"] or service["execution_context_sha256"] != binding
            or json.loads(context)["grid"] != list(grid) or not closure["available"]):
        raise ValueError("unbound-width-normal-input")
    graph = json.loads(native.analyze_early_layout(module, context, STAGE, 1))
    if (graph["available"] is not True or graph["read_only"] is not True or graph["passes_executed"] != 0
            or graph["input_sha256"] != identity or graph["execution_context_sha256"] != binding
            or graph["num_warps"] != arm["width"] or graph["wave_size"] != profile["caps"]["wave_size"]):
        raise ValueError("unbound-width-logical-graph")
    regs = json.loads(native.early_wave_supply_resources(module))
    if regs["input_sha256"] != identity:
        raise ValueError("unbound-width-register-footprint")
    access = paired_requests._logical_inventory(graph, text, arm["width"])
    work = service["physical_wave_work"]["per_control_region_invocation"]
    control = _control(graph, closure, module.get_entry_func_name(), work)
    reductions = {n["id"]: service["normal_operation_regions"][str(n["id"])]
                  for n in graph["nodes"] if n["operation"] == "tt.reduce"}
    visits = {op["operation"]: op["region_id"] for op in control["operations"] if op["name"] == "tt.reduce"}
    if (set(reductions.values()) - work.keys() or control["operations"] and visits != reductions):
        raise ValueError("unmatched-width-reduction-visits")
    requests = request_bounds(graph, service, access, text=text, context=context)
    nodes = [n for n in graph["nodes"] if n["operation"] in ACCESS_OPS]
    receipts = service["projected_memory_request_bounds"]["operations"]
    native_activity = service.get("dynamic_control", {}).get("memory_operations", ())
    ops = {r["operation"]: r for r in receipts}
    activity = {r["operation"]: r for r in native_activity}
    if (len(ops) != len(receipts) or len(activity) != len(native_activity) or activity.keys() - ops.keys()
            or not nodes or set(ops) != {n["id"] for n in nodes}
            or any("unavailable" in r for r in requests)):
        raise ValueError("incomplete-width-slot-inventory")
    _buffer_packet_partitions(graph, nodes, requests, arm["width"])
    populations = [paired_requests._population_bounds(row, ops[op["id"]], activity.get(op["id"]))
                   for op, row in zip(nodes, requests, strict=True)]
    groups = launch.observe(graph, control, context, grid)
    if module.str_nodebug() != text:
        raise ValueError("width-service-observer-changed-input")
    return dict(normal=identity, abi=arm["normal_with_abi_sha256"], context=binding,
                width=arm["width"], resident=_capacity(regs, arm, profile, prod(grid)),
                access=access, requests=requests, populations=populations,
                read=[n["operation"] in READ_OPS for n in nodes], work=work,
                tree=control["region_tree"], launch_groups=groups, reductions=reductions,
                logical_input=(graph, text))


def _requests(before, after, profile, grid):
    access = pair_accesses(before["access"], after["access"])
    arms = before, after
    requests = [p["requests"] for p in arms]
    if (access.get("reasons") == ["different-logical-ssa-or-access-order"]
            and all("logical_input" in p for p in arms)):
        a, b = (width_slots.inventory(*p["logical_input"]) for p in arms)
        if a == b and len(a["masks"]) == len(requests[0]) == len(requests[1]):
            # Preserve all physical receipts. Only the logical mask keys
            # change. The packet geometry remains width-specific.
            requests = [[dict(s, mask=mask) for s, mask in zip(rows, a["masks"], strict=True)] for rows in requests]
            access = dict(proved=True, logical_sha256=a["logical"], sites=len(a["masks"]),
                          changed_layout_sites=range(len(a["masks"])))
    if not access["proved"] or before["read"] != after["read"]:
        raise ValueError("unpaired-width-slots:" + "|".join(access.get("reasons", ())))
    keys, populations = [], {}
    for x, y, a, b in zip(*requests, *(p["populations"] for p in arms), strict=True):
        fields = ("region", "mask", "elements", "element_bytes", "segment_bytes")
        if any(x[k] != y[k] for k in fields):
            raise ValueError("unpaired-width-mask-domain")
        key = x["region"], x["mask"], x["elements"]
        lo, hi = populations.get(key, (0, x["elements"]))
        populations[key] = max(lo, a[0], b[0]), min(hi, a[1], b[1])
        keys.append(key)
    if any(lo > hi for lo, hi in populations.values()):
        raise ValueError("inconsistent-width-mask-population")
    rows = [[paired_requests._with_population(r, populations[k]) for r, k in zip(group, keys, strict=True)]
            for group in requests]
    params, caps = profile["parameters"], profile["caps"]
    tariff = params["global_batch_interval"]
    rates = dict(wave_packet_ns=tariff, device_bytes_per_ns=params["global_bandwidth"],
                 segment_bytes=caps["memory_segment_bytes"], grid_ctas=grid,
                 compute_units=caps["compute_units"], sharing_cus=[1, 1])
    paired = paired_bounds(*rows, tariff, changed=set(access["changed_layout_sites"]))
    if paired["unavailable_sites"] or sum(len(p["sites"]) for p in paired["regions"].values()) != access["sites"]:
        raise ValueError("incomplete-width-request-pair")
    shapes = {r: memory.price_region(rates, r, p, *(arm | dict(bounds=group) for arm, group in zip(arms, rows)))
              for r, p in paired["regions"].items()}
    if any(row["global_wave_packets"] or row["global_payload_bytes"]
           for arm in arms for region, row in arm["work"].items() if region not in shapes):
        raise ValueError("unreconciled-width-memory-region")
    reads = defaultdict(lambda: [False, False])
    for key, read in zip(keys, before["read"], strict=True):
        if read:
            lo, hi = populations[key]
            reads[key[0]][0] |= lo > 0
            reads[key[0]][1] |= hi > 0
    ready = {r: tuple(params["global_latency"] if x else 0. for x in state) for r, state in reads.items()}
    return access["logical_sha256"], shapes, ready


def _local(arm, params, partitions, lanes):
    result = {}
    for region, row in arm["work"].items():
        local = arm["local"].get(region, _ZERO)
        scalar = memory._number(row["unclassified_scalar_wave_groups"]) * lanes / params["local_compute_rate"]
        compute = (memory._number(row["valu_ns_cu"]) + scalar) * partitions
        result[region] = dict(compute=(compute, compute), local=local)
    return result


def _sum(*terms):
    return {k: memory._interval(*(fsum(t[k][i] for t in terms) for i in (0, 1))) for k in (*_SIDES, "delta")}


def _terms(tree, local, requests, ready):
    """Coerce regional contributions through the same control path before batching."""
    fields = ("compute", "local", "issue", "link", "ready")
    region = {k: {} for k in fields}
    for r in sorted(local[0].keys() | local[1].keys()):
        for k in ("compute", "local"):
            a, b = (side.get(r, {}).get(k, _ZERO) for side in local)
            region[k][r] = dict(reference=a, candidate=b, delta=(a[0] - b[1], a[1] - b[0]))
        for k, key in (("issue", "issue_ns"), ("link", "device_link_ns")):
            if r in requests:
                region[k][r] = requests[r][key]
        if r in ready:
            region["ready"][r] = dict(reference=ready[r], candidate=ready[r], delta=_ZERO)
    return {k: {s: _tree_bounds(tree, {r: x[s] for r, x in rows.items()})[0]
                for s in (*_SIDES, "delta")} for k, rows in region.items()}


def _longest(group, count):
    """Minimum possible longest path, given no guarantee of CTA placement."""
    for n, bound in sorted(group, key=lambda entry: entry[1].low):
        count -= n
        if count <= 0:
            return bound.low
    raise ValueError("incomplete-width-cta-classes")


def _compute(group, hot, cold, width, partitions):
    # Treat VALU work as uniform per wave *within* a CTA. With multiple
    # classes, one partition can receive more waves from the longer path.
    # Preserve the heaviest possible wave cohort on both kinds of CU.
    low = launch.subset(group, hot)[0] / min(hot * width, partitions)
    waves = [(n * width, Bounds(v.low / width, v.high / width, 0.)) for n, v in group]
    counts = {(k * width + partitions - 1) // partitions for k in (cold, hot)}
    high = max(launch.subset(waves, count)[1] for count in counts)
    # Averaging hot CTAs and summing wave slots round independently.
    # Expand a roundoff-sized inversion outward. A real contradiction
    # must still fail interval validation, never become a positive gain.
    if low > high and isfinite(low) and isfinite(high):
        error = 8 * ulp(max(abs(low), abs(high)))
        if low - high <= error:
            low, high = max(0., high - error), low + error
    return memory._interval(low, high)


def _exposure(rows, batch, width, partitions, side):
    size, hot = batch["ctas"], batch["hot_ctas"]
    cold = size // batch["active_cus"]
    result = {}
    for name in ("compute", "local", "issue", "link", "ready"):
        group = [(n, t[name][side]) for n, t in rows]
        if name == "ready":
            # Longest ready path of one member of the batch. With unknown
            # placement, the lower bound is the size-th smallest path.
            result[name] = [_longest(group, size), max(v.high for _, v in group)]
        elif name == "compute":
            result[name] = _compute(group, hot, cold, width, partitions)
        elif name == "local":
            # Per-CTA barriers and synchronizations may overlap across
            # resident CTAs. Charge at least the longest local path.
            result[name] = [_longest(group, size), launch.subset(group, hot)[1]]
        else:
            # VMEM packet issue and LDS/local services keep their own
            # domains. A device link serves all CTAs in this batch once.
            result[name] = launch.subset(group, size if name == "link" else hot)
    return result


def _independent(a, b):
    return dict(reference=a, candidate=b, delta=(a[0] - b[1], a[1] - b[0]))


def _rescale_delta(terms, a, b):
    """Lower bound a*A − b*B on one CTA with a common logical path."""
    x, y, d = (terms[k] for k in (*_SIDES, "delta"))
    common = a - b
    side = "low" if common >= 0. else "high"
    return max(a * x.low - b * y.high, a * d.low + common * getattr(y, side),
               b * d.low + common * getattr(x, side))


def _compute_difference(rows, count, widths, partitions, *, reverse=False):
    """Old work average minus the busiest candidate partition of one CU."""
    old, new = reversed(widths) if reverse else widths
    old_share = 1. / min(count * old, partitions)
    # Candidate partition slots are held by at most one whole-wave group
    # per resident CTA. The minimum of per-path affine differences in the
    # slot count is concave. Its minimum on this bounded allocation is at
    # full allocations, at most one partial allocation and empty slots.
    rounds = (count * new + partitions - 1) // partitions
    full, tail = divmod(rounds, new)
    groups = ((full, 1.), (int(bool(tail)), tail / new), (count - full - int(bool(tail)), 0.))
    prices = []
    for _, row in rows:
        x, y, d = (row["compute"][k] for k in (*_SIDES, "delta"))
        prices.append(dict(reference=y, candidate=x, delta=Bounds(-d.high, -d.low, 0.)) if reverse else row["compute"])
    return fsum(n * min(_rescale_delta(t, old_share, share) for t in prices) for n, share in groups if n)


def _same_batch_delta(rows, batch, widths, partitions):
    size, hot = batch["ctas"], batch["hot_ctas"]
    cold = size // batch["active_cus"]
    counts = {cold, hot}
    result = dict(ready=_ZERO)
    result["compute"] = [min(_compute_difference(rows, count, widths, partitions) for count in counts),
                         -min(_compute_difference(rows, count, widths, partitions, reverse=True) for count in counts)]
    for name, slots in (("issue", counts), ("link", {size})):
        values = [(n, t[name]["delta"]) for n, t in rows]
        bounds = [launch.subset(values, count) for count in slots]
        result[name] = [min(b[0] for b in bounds), max(b[1] for b in bounds)]
    if hot == 1:
        bounds = [t["local"]["delta"] for _, t in rows]
        result["local"] = [min(b.low for b in bounds), max(b.high for b in bounds)]
    return result


def _batch_pair(rows, batch, a, b, widths, partitions):
    terms = {k: _independent(a[k], b[k]) for k in a}
    for kind, (low, high) in _same_batch_delta(rows, batch, widths, partitions).items():
        a0, a1 = terms[kind]["delta"]
        lower, upper = max(low, a0), min(high, a1)
        if lower <= upper:
            terms[kind]["delta"] = [lower, upper]
        else:
            terms[kind]["delta"] = _tighten((a0, a1), (low, high), max(a[kind][1], b[kind][1]))
    compute, local, issue, link, ready = (terms[k] for k in ("compute", "local", "issue", "link", "ready"))
    return dict(overlap=memory._bottleneck(compute, local, issue, link, ready),
                ordered=_sum(compute, local, memory._bottleneck(issue, link), ready))


def _project_independent(rows, plans, widths, partitions):
    if plans[0] == plans[1]:
        batches = []
        for batch in plans[0]:
            a, b = (_exposure(rows, batch, width, partitions, side) for width, side in zip(widths, _SIDES, strict=True))
            batches.append((batch["repeat"], _batch_pair(rows, batch, a, b, widths, partitions)))
        return {mode: {key: [fsum(n * row[mode][key][i] for n, row in batches) for i in (0, 1)]
                       for key in (*_SIDES, "delta")} for mode in ("overlap", "ordered")}
    arms = []
    for plan, width, side in zip(plans, widths, _SIDES, strict=True):
        batches = [(b["repeat"], _exposure(rows, b, width, partitions, side)) for b in plan]
        # Changing resident-batch boundaries invalidates per-batch
        # cancellation. Carry the entire interval through each projection.
        arms.append(dict(
            overlap=[fsum(n * max(v[i] for v in t.values()) for n, t in batches) for i in (0, 1)],
            ordered=[fsum(n * (t["compute"][i] + t["local"][i] + max(t["issue"][i], t["link"][i]) + t["ready"][i])
                          for n, t in batches) for i in (0, 1)]))
    return {mode: _independent(arms[0][mode], arms[1][mode]) for mode in ("overlap", "ordered")}


def _add(*terms):
    return [fsum(t[i] for t in terms) for i in (0, 1)]


def _tighten(original, refined, scale=None):
    scale = max(map(abs, (*original, *refined))) if scale is None else scale
    error = 8 * ulp(scale)
    low, high = max(original[0], refined[0] - error), min(original[1], refined[1] + error)
    return memory._interval(low, high)


def _subtract(a, b):
    return [a[0] - b[1], a[1] - b[0]]


def _positive(interval):
    return [max(0., endpoint) for endpoint in interval]


def _peak(intervals):
    return [max(v[i] for v in intervals) for i in (0, 1)]


def _conserved(rows, plan, width, partitions, side):
    """Carry whole-grid link work once and bound only excess over the link."""
    batches = [(b["repeat"], _exposure(rows, b, width, partitions, side)) for b in plan]

    def batch_sum(select):
        return _add(*([repeat * x for x in select(t)] for repeat, t in batches))

    def group(name):
        return [(n, t[name][side]) for n, t in rows]

    def excess(t, names):
        # Bound cancellation at the scale of the two accumulated terms,
        # before taking the positive part of their much smaller residual.
        def difference(key):
            lo, hi = _subtract(t[key], t["link"])
            error = 8 * ulp(max(t[key][1], t["link"][1]))
            return (lo - error, hi + error)

        return _positive(_peak([difference(key) for key in names]))

    wave_cohorts = [(b["hot_ctas"] * width + partitions - 1) // partitions for b in plan]
    hot_slots = sum(b["repeat"] * b["hot_ctas"] for b in plan)
    compute_divisor = max(min(b["hot_ctas"] * width, partitions) for b in plan)
    wave_slots = sum(b["repeat"] * n for b, n in zip(plan, wave_cohorts, strict=True))
    waves = [(n * width, Bounds(v.low / width, v.high / width, 0.)) for n, v in group("compute")]
    compute = _tighten(batch_sum(lambda t: t["compute"]),
                       [launch.subset(group("compute"), hot_slots)[0] / compute_divisor,
                        launch.subset(waves, wave_slots)[1]])
    local = _tighten(batch_sum(lambda t: t["local"]),
                     [launch.maximum_sum(group("local"), plan)[0], launch.subset(group("local"), hot_slots)[1]])
    ready = launch.maximum_sum(group("ready"), plan)
    issue_excess = [(n, Bounds(0., max(0., t["issue"][side].high - t["link"][side].low), 0.)) for n, t in rows]
    # Any excess on the busiest issue CU can only use its own CTAs. Every
    # other CTA adds nonnegative link work, which cannot increase excess.
    memory_excess = _tighten(batch_sum(lambda t: excess(t, ("issue",))), launch.subset(issue_excess, hot_slots))
    overlap_slots = sum(b["repeat"] * min(b["ctas"], max(b["hot_ctas"], n))
                        for b, n in zip(plan, wave_cohorts, strict=True))
    compute_share = min(width, max(wave_cohorts)) / width
    overlap_excess = []
    for n, t in rows:
        work = max(t["compute"][side].high * compute_share,
                   *(t[k][side].high for k in ("local", "issue", "ready")))
        overlap_excess.append((n, Bounds(0., max(0., work - t["link"][side].low), 0.)))
    # The winning resource of any batch touches at most its cohort of CTA
    # slots. Let each selected CTA pay its worst excess, at most once.
    overlap_excess = _tighten(batch_sum(lambda t: excess(t, ("compute", "local", "issue", "ready"))),
                              launch.subset(overlap_excess, overlap_slots))
    link = launch.subset(group("link"), sum(n for n, _ in rows))
    return dict(link=link, ready=ready, overlap=overlap_excess, issue=launch.subset(group("issue"), hot_slots),
                compute=compute, local=local, ordered=_add(compute, local, memory_excess))


def _project(rows, plans, widths, partitions, *, budget=None):
    result = _project_independent(rows, plans, widths, partitions)
    arms = [_conserved(rows, plan, width, partitions, side)
            for plan, width, side in zip(plans, widths, _SIDES, strict=True)]
    link_delta = launch.subset([(n, t["link"]["delta"]) for n, t in rows], sum(n for n, _ in rows))
    ready_delta = (_ZERO if plans[0] == plans[1] else
                   launch.shared_max_difference([(n, t["ready"]["reference"]) for n, t in rows], plans))
    for mode, bounds in result.items():
        a, b = arms
        for arm, side in zip(arms, _SIDES, strict=True):
            absolute = _add(arm["link"], arm[mode], arm["ready"] if mode == "ordered" else _ZERO)
            if mode == "overlap":
                absolute[0] = max(absolute[0], *(arm[k][0] for k in ("compute", "local", "issue", "ready")))
            bounds[side] = _tighten(bounds[side], absolute)
        scale = max(bounds[s][1] for s in _SIDES)
        bounds["delta"] = _tighten(bounds["delta"],
                                   _add(link_delta, _subtract(a[mode], b[mode]),
                                        ready_delta if mode == "ordered" else _ZERO), scale)

    if budget is None:
        budget = unified_task_budget()
    paired = plans[0] == plans[1]

    def price(group, batch, side=None):
        if side is None:
            a, b = (_exposure(group, batch, w, partitions, s) for w, s in zip(widths, _SIDES, strict=True))
            terms = _batch_pair(group, batch, a, b, widths, partitions)
            return tuple(terms[m][k] for m in _MODES for k in (*_SIDES, "delta"))
        t = _exposure(group, batch, widths[_SIDES.index(side)], partitions, side)
        return (_peak(list(t.values())), _add(t["compute"], t["local"], t["ready"], _peak([t["issue"], t["link"]])))

    if paired:
        exact = launch.partition_bounds(rows, plans[0], price, budget)
        if exact is not None:
            for (mode, key), interval in zip(((m, k) for m in _MODES for k in (*_SIDES, "delta")), exact, strict=True):
                scale = max(result[mode][s][1] for s in _SIDES)
                result[mode][key] = _tighten(result[mode][key], interval, scale * sum(b["repeat"] for b in plans[0]))
    else:
        for plan, side in zip(plans, _SIDES, strict=True):
            exact = launch.partition_bounds(rows, plan, lambda group, batch: price(group, batch, side), budget // 2)
            if exact is not None:
                for mode, interval in zip(_MODES, exact, strict=True):
                    scale = result[mode][side][1] * sum(b["repeat"] for b in plan)
                    result[mode][side] = _tighten(result[mode][side], interval, scale)
    for bounds in result.values():
        scale = max(bounds[s][1] for s in _SIDES)
        bounds["delta"] = _tighten(bounds["delta"], _subtract(*(bounds[s] for s in _SIDES)), scale)
    return result


def compare(before, after, profile, grid, *, admission=DIRECTION_ADMISSION):
    """Bound the direction for every represented capacity and tail."""
    if (before["context"] != after["context"] or before["tree"] != after["tree"]
            or before["launch_groups"] != after["launch_groups"] or not 0 < after["width"] < before["width"]
            or before["collectives"] != after["collectives"] or before["work"].keys() != after["work"].keys()):
        raise ValueError("unpaired-width-normal-service")
    cus, partitions = profile["caps"]["compute_units"], profile["partitions"]
    if any(type(n) is not int or n < 1 for n in (grid, cus, partitions)):
        raise ValueError("invalid-width-launch-capacity")
    logical, quotes, ready = _requests(before, after, profile, grid)
    classes, groups = launch.paired(before["tree"], before, after, grid)
    local = [_local(p, profile["parameters"], partitions, profile["caps"]["wave_size"]) for p in (before, after)]
    rows = [(count, _terms(tree, local, quotes, ready)) for count, tree in classes]
    if any(not isfinite(v) for _, case in rows for terms in case.values() for x in terms.values()
           for v in (x.low, x.high)):
        raise ValueError("unpriced-width-control-visits")
    scenarios = []
    widths = before["width"], after["width"]
    task_budget = unified_task_budget()
    for packing in _PACKINGS:
        x, y = before["resident"][packing], after["resident"][packing]
        if y < x:
            raise ValueError("lost-width-resident-ctas")
        hot = (grid + cus - 1) // cus
        requested = [(min(q, x), min(q, y)) for q in range(1, min(hot, y) + 1)]
        case_budget = task_budget // (len(_PACKINGS) * len(requested))
        for quota, (a, b) in enumerate(requested, 1):
            plans = [_batches(grid, cus, limit) for limit in (a, b)]
            for mode, bound in _project(rows, plans, widths, partitions, budget=case_budget).items():
                # When the grid cannot fill even one CTA row, occupancy
                # capacity cannot replace a lost independent wave. Include
                # an endpoint with one previously hidden read exposed. The
                # ordered endpoint already charges the entire dependency.
                if mode == "overlap" and grid <= cus:
                    from ...scheduling.exposed_wait import lost_overlap
                    latency = max((pair[1] for pair in ready.values()), default=0.)
                    loss = lost_overlap(*widths, partitions, latency)
                    if loss:
                        bound["wait_exposure_ns"] = [0., loss]
                        bound["delta"] = [bound["delta"][0] - loss, bound["delta"][1]]
                        lo, hi = bound["candidate"]
                        bound["candidate"] = [lo, hi + loss]
                d = bound["delta"][0]
                candidate_high = bound["candidate"][1]
                if not isfinite(d) or not isfinite(candidate_high) or candidate_high <= 0.:
                    raise ValueError("empty-or-unbounded-width-scenario")
                margin = d - (admission.minimum_speedup - 1.) * candidate_high
                gain = 1. + d / candidate_high if d > 0. else 1.
                scenarios.append(dict(packing=packing, quota=quota, mode=mode, batches=plans, **bound,
                                      common_batch_placement=plans[0] == plans[1],
                                      margin_ns=margin, minimum_speedup=gain))
    gain = min(s["minimum_speedup"] for s in scenarios)
    return dict(policy=POLICY, context_sha256=before["context"], logical_sha256=logical,
                grid_ctas=grid, compute_units=cus, profile_partitions=partitions,
                reference_resident=before["resident"], candidate_resident=after["resident"],
                reference_normal_sha256=before["normal"], candidate_normal_sha256=after["normal"],
                reference_abi_sha256=before["abi"], candidate_abi_sha256=after["abi"],
                launch_groups=groups, scenarios=scenarios, minimum_speedup=gain,
                dominance=classify(s["delta"] for s in scenarios),
                qualifies=admission.qualifies_speedup(gain) and all(s["margin_ns"] > 0. for s in scenarios))

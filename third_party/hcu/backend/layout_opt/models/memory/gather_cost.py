"""Price a wave-local gather at three folding scenarios, without changing the physical inventory."""
import json

from ...policy import nonmatrix_width as nm
from ..control.default_source_cost import _normal_service
from ...policy.nonmatrix_width import _count, _positive, _require
from ..exchange.transport_estimate import scoped_transport
from ...core.identity import ordinary_event_identity
from ...policy.width_cost import inventory


def _demand(rows, sites, proof):
    # The same structural columns and vector gathers must exist on both
    # sides. Wave-only lowering performs register selection after shuffle.
    columns, vectors = proof[3:]
    gathers = [s for s in sites if s["operation"] == "tt.gather"]
    _require(len(gathers) == len(rows) >= _count(columns) + _count(vectors)
             and len(sites) == len(rows) + 1
             and sum(s["operation"] == "tt.reduce" for s in sites) == 1, "collective mismatch")
    shape = []
    work = [[0, 0], [0, 0]]
    for row, site in zip(rows, gathers):
        rank, axis, src, idx, per_column, words = map(_count, row)
        _require((rank, axis) in ((1, 0), (2, 1)) and axis == site["axis"] and
                 0 < per_column <= src and idx and words and not site["warp_axis_rank"],
                 "unclosed wave routing")
        shape.append([rank, axis, site["axis_groups"], site["axis_elements"], words])
        # Index mapping plus a selection and a comparison per source
        # register. A source-register visit moves one payload.
        work[axis][0] += idx * (rank + 2 * per_column)
        work[axis][1] += idx * per_column * words
    _require(sum(x[1] for x in shape) == columns, "extra column gather")
    return shape, work


def _project(service, closure, shared, grid, profile, demand):
    # Complete only the one missing term on a private service projection.
    # The caller has a typed proof of a single block ending in one reduce.
    physical = service["physical_wave_work"]
    _require(physical["unresolved"] == ["gather physical packets unresolved"]
             and not physical["complete"] and not closure["issues"] and not closure["operations"]
             and not closure["scoped_work"]["cfg"] and not shared
             and not closure["scoped_work"]["matrix"]["dots"], "unsupported traffic or work")
    regions = dict(physical["per_control_region_invocation"])
    active, = [k for k, v in regions.items() if v["reduce_intra_wave_combine_wave_groups"]]
    base = regions[active]
    alu, exchange = [sum(pair) for pair in zip(*demand)]
    ns = profile["caps"]["wave_size"] / _positive(profile["parameters"]["local_compute_rate"])
    regions[active] = dict(base, valu_wave_groups=_count(base["valu_wave_groups"]) + alu,
                           valu_ns_cu=nm._work(base["valu_ns_cu"]) + ns * alu,
                           shuffle_wave_words=_count(base["shuffle_wave_words"]) + exchange)
    projection = dict(physical, unresolved=[], complete=True, per_control_region_invocation=regions)
    arm = inventory(1, shared, dict(service, physical_wave_work=projection), closure, grid, profile)
    _require(not any(arm["totals"][5:]) and arm["totals"][0], "unpriced synchronization")
    return active, arm, regions[active]


def _observe(v, desc, options, grid, native, measure, profile, proof):
    key = ordinary_event_identity(v, desc)
    _require(v.get_int_attr("ttg.num-warps") == options.num_warps == 1
             and v.get_int_attr("ttg.num-ctas") == 1, "width changed")
    sites = json.loads(native.early_collective_supply_facts(v))["collective_sites"]
    shape, work = _demand(native.wave_gather_work(v), sites, proof)
    ctx = options.layout_execution_context
    service = _normal_service(native, v, ctx, options.layout_analytic_resource_fallback_profile, grid)
    closure = json.loads(native.analyze_current_layout_transport_closure(v, ctx))
    shared = measure(v)
    active, arm, _ = _project(service, closure, shared, grid, profile, work)
    reg = json.loads(native.early_wave_supply_resources(v))
    _require(reg["pressure_available"] and reg["input_sha256"] == key["normal_sha256"], "unbound pressure")
    residents, words = nm._register_supply(reg, arm, profile)
    ops = service["projected_memory_request_bounds"]["operations"]
    _require(ops and all(op["bound_available"] and op["control_region"] in arm["regions"] for op in ops),
             "unbounded request")
    memory = [{k: x for k, x in row.items() if k != "operation"} for row in ops]
    # Include the incoming and outgoing shuffle even when a conversion
    # moves from a dominating block into the active branch. No frequency
    # estimate for an untaken branch enters the decision.
    stages = scoped_transport(closure, profile, 1, shared)
    region, = stages
    stage, = stages[region]
    _require((active == region or active.startswith(region + "/")) and stage["kind"] == "warp-shuffle"
             and all(not r["requires_lds"] and not r["frequency"]["unknown_loop_depth"]
                     and not r["frequency"]["known_loop_trips"] for r in closure["conversion_routes"]),
             "ambiguous exchange path")
    costs = {}
    # Include the folded lower endpoint, the dynamic-only one where
    # constant columns fold away, and the native pre-folding projection.
    for label, demand in (("folded", [[0, 0]]), ("vectors", work[:1]), ("all", work)):
        _, projected, hot = _project(service, closure, shared, grid, profile, demand)
        block = dict(width=1, totals=projected["regions"][active])
        costs[label] = nm._prices(block, hot, [stage], grid, profile)["cost"]
    scalar = {r: _count(z["unclassified_scalar_wave_groups"])
              for r, z in service["physical_wave_work"]["per_control_region_invocation"].items()}
    return dict(key, active=active, regions=arm["regions"], shape=shape, control=closure["scoped_work"],
                memory=memory, residents=residents, words=words, costs=costs, gather=work, scalar=scalar)


def _compare(x, y):
    for k in ("shape", "active", "memory", "control", "scalar"):
        _require(x[k] == y[k], "changed scope, gather, memory or control")
    _require(x["regions"].keys() == y["regions"].keys(), "missing region")
    for key, a in x["regions"].items():
        b = y["regions"][key]
        _require(len(a) == len(b) == 11 and a[:3] == b[:3] and a[5:] == b[5:]
                 and b[3] <= a[3] and b[4] <= a[4], "increased regional work")
    for a, b in zip(x["residents"], y["residents"]):
        _require(_positive(a) <= _positive(b), "lost resident wave")
    for a, b in zip(x["words"], y["words"]):
        _require(_positive(a) >= _positive(b), "increased register pressure")
    _require(len(x["residents"]) == len(y["residents"]) == len(x["words"]) == len(y["words"]) == 2, "incomplete pressure")
    ratios = []
    for mode in ("folded", "vectors", "all"):
        a, b = x["costs"][mode], y["costs"][mode]
        _require(len(a) == len(b) == 2, "unpriced endpoint")
        ratios.extend(_positive(s) / _positive(t) for s, t in zip(a, b))
    gain = min(ratios)
    return dict(minimum=gain, costs=[x["costs"], y["costs"]], gather=[x["gather"], y["gather"]],
                words=[x["words"], y["words"]])


def price(pair, desc, options, grid, native, measure, profile, proof):
    _require(len(proof) == 5 and all(_count(k) for k in proof), "incomplete gather proof")
    args = desc, options, grid, native, measure, profile, proof
    return _compare(_observe(pair[0], *args), _observe(pair[1], *args))

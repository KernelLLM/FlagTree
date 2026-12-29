"""Price loop-local exchanges and repeated memory operations at exact visit counts."""
import json

from ...policy import nonmatrix_width as nm
from ..control.default_source_cost import _normal_memory, _normal_service
from ...policy.nonmatrix_width import _count, _positive, _require
from ..exchange.sync import observe_exact_sync
from ..exchange.transport_estimate import scoped_transport
from ...core.identity import ordinary_event_identity
from ...policy.width_cost import inventory


def _visits(controls, regions, trips):
    root, = [k for k in regions if "/scf." not in k]
    _require(controls and all(x["kind"] == "scf.for" and x["region"] == root and
                              x["scalar_expression_available"] and x["exact_trips"] == trips
                              for x in controls), "unknown or nonuniform count")
    visits = {root: 1}
    for i in range(len(controls)):
        visits[root + "/scf.for." + str(i) + "/0.0"] = trips
    _require(visits.keys() == regions.keys(), "unpriced nested region")
    return root, visits


def _observe(v, desc, options, grid, native, measure, profile, proof, parent):
    width, trips, moves, stores, reads, _ = proof
    ctx = options.layout_execution_context
    key = ordinary_event_identity(v, desc)
    _require(v.get_int_attr("ttg.num-warps") == width == options.num_warps
             and v.get_int_attr("ttg.num-ctas") == 1,
             "width changed")
    service = _normal_service(native, v, ctx, options.layout_analytic_resource_fallback_profile, grid)
    closure = json.loads(native.analyze_current_layout_transport_closure(v, ctx))
    arm = inventory(width, measure(v), service, closure, grid, profile) | key
    physical = service["physical_wave_work"]
    work = physical["per_control_region_invocation"]
    control = closure["scoped_work"]
    _require(not arm["program"] and arm["resident"] == arm["peak"] == 1 and not control["cfg"]
             and not physical.get("unresolved") and set(work) == set(arm["regions"]), "incomplete physical work")
    root, visits = _visits(control["structured_control"], work, trips)
    plan = json.loads(native.analyze_current_layout_collective_facts(v, ctx))
    sites = json.loads(native.early_collective_supply_facts(v))
    folds = sites["collective_sites"]
    _require(folds and len(folds) == len(plan["operations"]) and all(
        x["operation"] == "tt.reduce" and x["axis_groups"] == width and x["warp_axis_rank"] == 0
        for x in folds) and all(x["cross_warp"] is False for x in plan["operations"]),
        "different reduction ownership")
    sync = observe_exact_sync(v, options, native, closure, collective_regions={})
    _require(sync["normal_sha256"] == key["normal_sha256"]
             and sync["allocated_shared_bytes"] == arm["shared"], "unbound scratch")
    # A common entry conversion may feed a loop. Compare its entire cost
    # unchanged. Only closed, loop-local transfers can earn a saving.
    routes = closure["conversion_routes"]
    _require(len(routes) == len(sites["conversion_sites"]) and all(
        x["transport_kind"] == "implicit-layout-conversion" and x["physical_waves"] == width
        for x in closure["operations"]), "unbound transport")
    removed = 0
    for site, route in zip(sites["conversion_sites"], routes):
        if route["frequency"]["control_region"] == root:
            continue
        dep = site["dependency"]
        _require(route["route"] == "lds" and site["route"] == "shared-transfer"
                 and dep["same_block_ssa_closed"] and dep["value_flow_closed"]
                 and "atomic-memory" not in dep["observable_consumers"], "unsupported loop exchange")
        removed += 1
    terms = scoped_transport(closure, profile, min(width, profile["partitions"]), arm["shared"])
    _require(removed == (moves if parent else 0) and terms.keys() <= work.keys()
             and sum(map(len, terms.values())) == sum(r["route"] != "register-only-or-identity" for r in routes)
             and sum(len(val) for k, val in terms.items() if k != root) == removed, "unexpected movement")
    accesses = service["projected_memory_request_bounds"]["operations"]
    roles = [op["kind"] for op in accesses]
    _require(roles.count("store") == stores and roles.count("load") >= reads
             and all(op["bound_available"] and not op["data_dependent_address"]
                     and op["kind"] in ("load", "store") for op in accesses), "unknown writeback")
    raw = json.loads(native.early_wave_supply_resources(v))
    _require(raw["input_sha256"] == key["normal_sha256"] and raw["pressure_available"], "unbound supply")
    _require(ordinary_event_identity(v, desc) == key, "changed during review")
    return dict(**key, arm=arm, root=root, visits=visits, work=work, memory=_normal_memory(service, work),
                words=[_count(raw[x + "_words_per_thread"]) for x in ("packed", "unpacked")],
                moves=terms, barriers=sync["per_region_inserted"], roles=roles, folds=folds)


def _tariff(obs, grid, profile, mode):
    duration = 0.0
    fences = 0
    for key, visits in obs["visits"].items():
        terms = obs["moves"].get(key, [])
        totals = list(obs["arm"]["regions"][key])
        packets, payload = obs["memory"][key][mode]
        totals[:2] = payload, packets
        part = nm._prices(dict(obs["arm"], totals=totals), obs["work"][key], terms, grid, profile,
                          obs["barriers"].get(key, 0))
        # Common entry transfers are charged fully to both sides.
        duration += visits * part["cost"][int(key == obs["root"])]
        fences += visits * part["total_barriers"]
    return _positive(duration), _count(fences)


def _entry(obs):
    # Common subexpression elimination renumbers operations. Preserve every
    # tariff, bound, order and multiplicity. Only the local ordinal can move.
    return [{key: value for key, value in term.items() if key != "operation"}
            for term in obs["moves"].get(obs["root"], [])]


def _compare(x, y, grid, profile):
    root = x["root"]
    _require(y["root"] == root and x["folds"] == y["folds"] and x["visits"] == y["visits"]
             and y["arm"]["shared"] <= x["arm"]["shared"] and len(y["roles"]) <= len(x["roles"])
             and _entry(x) == _entry(y), "changed entry, reduction or scratch")
    for key in x["visits"]:
        _require(y["barriers"].get(key, 0) <= x["barriers"].get(key, 0)
                 and all(a <= b for a, b in zip(y["memory"][key]["segment-upper"],
                                                x["memory"][key]["segment-upper"])), "larger transfer bound")
    prices = {}
    for mode in ("nominal", "masked-empty", "segment-upper"):
        before, old_sync = _tariff(x, grid, profile, mode)
        after, new_sync = _tariff(y, grid, profile, mode)
        prices[mode] = [before, after]
    ratio = min(a / b for a, b in prices.values())
    return dict(minimum=ratio, prices=prices, barrier_visits=[old_sync, new_sync],
                shared=[v["arm"]["shared"] for v in (x, y)], words=[v["words"] for v in (x, y)])


def price(pair, desc, options, grid, native, measure, profile, proof):
    width, trips, moves, stores, reads, edits = map(_count, proof)
    _require(width > 1 and trips > 1 and 0 < moves <= edits and stores, "incomplete row proof")
    args = desc, options, grid, native, measure, profile, proof
    return _compare(_observe(pair[0], *args, True), _observe(pair[1], *args, False), grid, profile)

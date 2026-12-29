"""Cost evidence for comparing fixed single-wave broadcast layouts."""
from itertools import accumulate, product
import json
from math import ceil, fsum, isfinite, prod
from operator import mul

from ..policy import nonmatrix_width as nm
from ..models.control.default_source_cost import _normal_memory, _normal_service, price_normal_regions
from ..models.exchange.sync import observe_exact_sync
from ..models.memory.replicated_reads import MODES, require
from ..core.identity import digest, ordinary_event_identity
from ..core.cost import (
    DEFAULT_ADMISSION, RESOURCE_ADMISSION_SOURCE, RESOURCE_MISSING_LDS_MODE,
    RESOURCE_UNKNOWN_ALLOCATION, SECONDARY_ADMISSION,
)
from ..policy.width_cost import inventory

# The gfx936 E4M3FN -> F32 lowering goes through F16. Count the nine
# compare/select pairs (NaN plus eight table entries), final extension,
# and optionally the six bit and exponent operations. These are issue
# scenarios, not lower bounds on the number of machine instructions.
CAST_ISSUES = (9 * 2 + 1, 9 * 2 + 1 + 6)


def visits(controls, regions):
    keys = sorted(regions, key=len)
    require(controls and len(keys) == len(controls) + 1, "unbound control flow")
    for c, outer, inner in zip(controls, keys, keys[1:]):
        require(c["kind"] == "scf.for" and c["region"] == outer and inner.startswith(outer + "/")
                and c["expressions"] and c["scalar_expression_available"] and not c["successors"]
                and type(c["exact_trips"]) is int and c["exact_trips"] > 0, "inexact nested loop")
    return keys, list(accumulate((c["exact_trips"] for c in controls), mul, initial=1))


def _prices(arm, profile, work, keys, freq, groups, release):
    caps, params = profile["caps"], profile["parameters"]
    k = keys[-1]
    slots = range(1, 1 + min(arm["resident_cta_limit"], profile["partitions"]))
    # Wave-local shared traffic is charged by scoped_transport. Budget
    # an additional loop backedge release, even if the backend folds it.
    extra = release * ceil(arm["grid_ctas"] / caps["compute_units"]) * freq[-1] * params["barrier_latency"]
    prices = {}
    for tariff in (CAST_ISSUES if groups else (1,)):
        delta = (tariff - 1) * groups * caps["wave_size"] / params["local_compute_rate"]
        adjusted = dict(work)
        adjusted[k] = dict(work[k], valu_ns_cu=work[k]["valu_ns_cu"] + delta)
        probe = dict(arm, physical_regions=adjusted)
        for batch, mode, wait in product(slots, MODES, ("issue-ready", "operand-ready")):
            costs = price_normal_regions(probe, profile, batch, mode, wait)
            require(costs.keys() == work.keys(), "unaccounted control region")
            price = [fsum(costs[r][i] * n for r, n in zip(keys, freq)) + extra for i in (0, 1)]
            require(0 < price[0] <= price[1] and isfinite(price[1]), "invalid endpoints")
            prices.setdefault(f"{batch}/{mode}/{wait}", []).append(price)
    return prices, extra


def _observe(row, options, grid, native, load, measure, profile):
    module, descriptor = load(row)
    require(module.verify() and module.get_int_attr("ttg.num-warps") == module.get_int_attr("ttg.num-ctas") == 1,
            "requires one wave")
    ident = ordinary_event_identity(module, descriptor)
    reg = json.loads(native.early_wave_supply_resources(module))
    require(reg["pressure_available"] and reg["input_sha256"] == ident["normal_sha256"], "unbound registers")
    ctx = options.layout_execution_context
    data = _normal_service(native, module, ctx, options.layout_analytic_resource_fallback_profile, grid)
    closure = json.loads(native.analyze_current_layout_transport_closure(module, ctx))
    work = data["physical_wave_work"]["per_control_region_invocation"]
    controls = closure["scoped_work"]["structured_control"]
    shared = measure(module)
    arm = inventory(1, shared, data, closure, grid, profile) | ident
    require(not arm["program"] and work.keys() == arm["regions"].keys(), "matrix or incomplete inventory")
    keys, freq = visits(controls, work)
    waves, pressure = nm._register_supply(reg, arm, profile)
    require(min(waves) >= min(arm["resident"], profile["partitions"]), "insufficient issue supply")
    facts = json.loads(native.early_collective_supply_facts(module))
    plan = json.loads(native.analyze_current_layout_collective_facts(module, ctx))
    combiners, stores = nm._writeback(module)
    require(stores and plan["available"] and not plan["explicit_shared_operation_ids"], "unbound writeback")
    domain = nm._per_visit_collectives(facts, plan, combiners, arm, profile)
    require(domain and all(not op["cross_warp"] and op["frequency_available"]
                           and op["frequency"] == freq[-1] for op in plan["operations"]), "nonlocal reduction")
    nm._conversions(closure, facts, profile, arm)
    lds = [x for x in closure["conversion_routes"] if x["route"] == "lds"]
    sync = observe_exact_sync(module, options, native, closure)
    require(sync["normal_sha256"] == ident["normal_sha256"] and sync["allocated_shared_bytes"] == shared
            and len(lds) == len(sync["effects"]) == len(sync["fences"]) == int(shared > 0),
            "unexpected scratch effects")
    if lds:
        x, = lds
        require(x["frequency"]["control_region"] == keys[-1] and x["repetitions"] == 1 and not x["cta_barriers"]
                and all(p["dependency_mode"] == "wave-write-before-read" for p in closure["operations"])
                and sync["per_region_inserted"] == {keys[-1]: 1}, "unexpected scratch frequency")
        nm._allocation_releases(arm, sync["effects"], sync["fences"],
                                {x["operation"]: ("ttg.convert_layout", x["scratch_bytes"])})
    groups = native.broadcast_software_cast_groups(module)
    require(groups >= 0 and data["assumptions"].get("generic-issue:tt.fp_to_fp", 0) == int(groups > 0),
            "unknown conversion issue count")
    accesses = data["projected_memory_request_bounds"]["operations"]
    require(accesses and all(x["kind"] in ("load", "store") and x["bound_available"] for x in accesses)
            and sum(x["kind"] == "store" for x in accesses) == len(stores), "unbounded memory requests")
    memory = [(x["kind"], x["control_region"], x["charged_payload_bytes"],
               x["has_ssa_mask"], x["data_dependent_address"]) for x in accesses]
    upper = [[x["maximum_payload_bytes"], x["maximum_wave_issue_slots"]] for x in accesses]
    contract = digest(json.dumps([controls, keys, domain, stores, descriptor, memory], sort_keys=True, allow_nan=False))
    pricing = dict(closure=closure, normal_shared_bytes=shared, width=1, resident_cta_limit=arm["peak"],
                   grid_ctas=prod(grid), dot_regions={}, memory_regions=_normal_memory(data, work),
                   synchronous_local_only=False)
    prices, extra = _prices(pricing, profile, work, keys, freq, groups, len(lds))
    require(ident == ordinary_event_identity(module, descriptor), "mutated normal")
    return dict(identity=ident, contract=contract, shared=shared, pressure=pressure, waves=waves,
                inventory=[arm["regions"][k] for k in keys], visits=freq, groups=groups,
                releases=len(lds), release_ns=extra, prices=prices, upper=upper)


def compare(a, b):
    require(a["contract"] == b["contract"] and a["visits"] == b["visits"], "changed dataflow")
    require(a["shared"] == 0 and b["shared"] > 0 and a["releases"] == 0 and b["releases"] == 1,
            "expected one extra wave-local exchange")
    require(all(len(x[k]) == 2 for x in (a, b) for k in ("waves", "pressure"))
            and all(u <= v for u, v in zip(a["waves"], b["waves"]))
            and all(u >= v for u, v in zip(a["pressure"], b["pressure"])), "pressure or wave loss")
    require(a["groups"] == b["groups"] == 0 or a["groups"] > b["groups"] > 0, "unproved cast sharing")
    require(len(a["upper"]) == len(b["upper"]) > 0
            and all(len(x) == len(y) == 2 and 0 < y[0] <= x[0] and 0 < y[1] <= x[1]
                    for x, y in zip(a["upper"], b["upper"])), "increased memory exposure")
    before, after = a["inventory"], b["inventory"]
    require(before and before[:-1] == after[:-1], "changes outside the inner loop")
    x, y = before[-1], after[-1]
    require(len(x) == len(y) == 11 and x[0] == y[0] and x[1] > y[1] and x[2] == y[2]
            and x[3] > y[3] and x[4:] == y[4:], "insufficient local work reduction")
    n = len(CAST_ISSUES) if a["groups"] else 1
    aa, bb = a["prices"], b["prices"]
    require(aa and aa.keys() == bb.keys(), "missing scenario")
    checks = []
    for key in aa:
        require(len(aa[key]) == len(bb[key]) == n, "incomplete conversion scenarios")
        require(all(0 < lo <= hi and isfinite(hi) for lo, hi in (*aa[key], *bb[key])), "invalid prices")
        lower, upper = [x[0] for x in aa[key]], [y[1] for y in bb[key]]
        checks.append((min(x / y for x, y in zip(lower, upper)), fsum(lower) / fsum(upper)))
    weakest, midpoint = map(min, zip(*checks))
    require(DEFAULT_ADMISSION.qualifies_speedup(midpoint) and SECONDARY_ADMISSION.qualifies_speedup(weakest),
            "insufficient paired benefit")
    return dict(worst=weakest, midpoint=midpoint)


def missing_exchange(peer):
    reasons = set(peer.get("resource_rejections", ()))
    return (not peer["admitted"] and not peer["blocked"] and not peer["comparable"]
            and peer.get("source") == RESOURCE_ADMISSION_SOURCE
            and peer.get("rejection") == "resource-comparison-unavailable"
            and reasons == {RESOURCE_UNKNOWN_ALLOCATION, RESOURCE_MISSING_LDS_MODE}
            and isfinite(peer["conservative_speedup"]) and isfinite(peer["envelope_speedup"])
            and DEFAULT_ADMISSION.qualifies_speedup(peer["conservative_speedup"])
            and DEFAULT_ADMISSION.qualifies_speedup(peer["envelope_speedup"]))

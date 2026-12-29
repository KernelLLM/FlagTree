"""Cost bounds for fixed conditional read layouts with an unknown branch frequency."""
from collections import Counter
import json
from math import isfinite, prod

from ...policy import nonmatrix_width as nm
from ..control.default_source_cost import _normal_memory, _normal_service
from ...core.identity import digest, ordinary_event_identity
from ...core.cost import DEFAULT_ADMISSION, SECONDARY_ADMISSION
from ...policy.width_cost import inventory

MODES = ("nominal", "masked-empty", "segment-upper")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def scope(controls, regions):
    loop, branch = controls
    require((loop["kind"], branch["kind"]) == ("scf.for", "scf.if")
            and all(c["scalar_expression_available"] and c["expressions"] and not c["successors"] for c in controls),
            "requires one structured loop with a single predicate")
    outer, inner, optional = sorted(regions, key=len)
    require(outer == loop["region"] and inner == branch["region"]
            and inner.startswith(outer + "/") and optional.startswith(inner + "/"), "ambiguous nested regions")
    n = loop["exact_trips"]
    require(type(n) is int and n > 0, "unknown trip count")
    return n, (outer, inner, optional)


def _observe(row, options, grid, native, load, measure, profile):
    module, descriptor = load(row)
    w = options.num_warps
    require(module.verify() and module.get_int_attr("ttg.num-warps") == w and
            module.get_int_attr("ttg.num-ctas") == 1, "invalid materialization")
    ident = ordinary_event_identity(module, descriptor)
    reg = json.loads(native.early_wave_supply_resources(module))
    require(reg["pressure_available"] and reg["input_sha256"] == ident["normal_sha256"], "unbound registers")
    ctx = options.layout_execution_context
    data = _normal_service(native, module, ctx, options.layout_analytic_resource_fallback_profile, grid)
    closure = json.loads(native.analyze_current_layout_transport_closure(module, ctx))
    work = data["physical_wave_work"]["per_control_region_invocation"]
    controls = closure["scoped_work"]["structured_control"]
    shared = measure(module)
    arm = inventory(w, shared, data, closure, grid, profile) | ident
    require(not arm["program"] and prod(grid) <= profile["caps"]["compute_units"]
            and arm["resident"] == arm["peak"] == 1, "unsupported launch or matrix work")
    # Only a single CTA is available per CU. Bound both packing modes by
    # the same resident-wave calculation used by the ordinary width policy.
    waves, pressure = nm._register_supply(reg, arm, profile)
    n, keys = scope(controls, arm["regions"])
    optional = keys[-1]
    facts = json.loads(native.early_collective_supply_facts(module))
    plan = json.loads(native.analyze_current_layout_collective_facts(module, ctx))
    combiners, stores = nm._writeback(module)
    require(stores, "no bound writeback")
    # Only frequency is opaque. Require complete geometry and explicitly
    # reconcile every missing observation with the single optional region.
    missing = "unknown invocation frequency/control path; no one-trip imputation"
    ops = plan["operations"]
    require(not plan["available"] and ops and not plan["explicit_shared_operation_ids"]
            and all(x["frequency_available"] is False and x["frequency"] is None
                    and x["available"] is False and x["reason"] == missing for x in ops)
            and plan["issues"] == [dict(operation=x["operation"], reason=missing) for x in ops],
            "incomplete conditional reduction facts")
    domain = nm._per_visit_collectives(facts, plan, combiners, arm, profile)
    require(domain and arm["totals"][6] > 0, "no pre-existing cross-wave reduction")
    regions = data["normal_operation_regions"]
    require(all(regions[str(x["operation"])] == optional for x in plan["operations"])
            and all(x["frequency"]["control_region"] == optional for x in closure["conversion_routes"]),
            "scratch in multiple control regions")
    movement = nm._conversions(closure, facts, profile, arm)
    # All scratch users are in the same synchronous block. The first must
    # also have a release, for the path from the previous loop iteration.
    sites, effects = nm._scratch_sync(module, native, options, arm, closure, plan, region=optional)
    require(effects and len(effects) == len(sites) and all(e["site"] in sites for e in effects),
            "incomplete scratch release including backedge")
    memory = _normal_memory(data, work)
    accesses = data["projected_memory_request_bounds"]["operations"]
    require(accesses and all(op["kind"] in ("load", "store") and op["bound_available"] for op in accesses),
            "unbounded memory requests")
    roles = Counter(op["kind"] for op in accesses)
    require(roles["store"] == len(stores), "unmatched stores")
    result = {}
    for mode in MODES:
        prices = []
        for key in keys:
            values = list(arm["regions"][key])
            packets, payload = memory[key][mode]
            require(all(isfinite(v) and v >= 0 for v in (packets, payload)), "invalid memory envelope")
            values[:2] = [payload, packets]
            branch = key == optional
            prices.append(nm._prices(dict(arm, totals=values), work[key], movement if branch else (),
                                     grid, profile, len(sites) if branch else 0))
        result[mode] = [p["cost"] for p in prices]
    require(ident == ordinary_event_identity(module, descriptor), "mutated normal")
    contract = digest(json.dumps([controls, descriptor, domain, stores, keys], sort_keys=True, allow_nan=False))
    return dict(identity=ident, contract=contract, trips=n, shared=shared,
                pressure=pressure, waves=waves, accesses=dict(roles),
                inventory=[arm["regions"][k] for k in keys], prices=result, releases=sites, effects=effects,
                fences=[p["total_barriers"] for p in prices])


def compare(a, b):
    n = a["trips"]
    require(type(n) is int and n > 0, "invalid trip count")
    require(a["contract"] == b["contract"] and n == b["trips"], "control, descriptor or writeback changed")
    require(b["shared"] <= a["shared"] and len(a["waves"]) == 2 and a["waves"] == b["waves"],
            "lost register supply or increased scratch")
    require(len(a["pressure"]) == 2 and all(y <= x for x, y in zip(a["pressure"], b["pressure"], strict=True)),
            "higher register pressure")
    require(a["accesses"]["store"] == b["accesses"]["store"] and a["accesses"]["load"] >= b["accesses"]["load"],
            "additional memory operations")
    for x, y in zip(a["inventory"], b["inventory"], strict=True):
        require(all(v <= u for u, v in zip(x[:4], y[:4])) and x[4:] == y[4:], "increased work or changed collective")
    require(b["inventory"][2][2] < a["inventory"][2][2] and b["inventory"][2][3] < a["inventory"][2][3],
            "no reduction of repeated reads and pointwise issue")

    # For both layouts each CTA executes P + n*L + k*B, 0 <= k <= n.
    # Nonnegative costs make the busiest CTA the one with the largest k
    # for both arms. The ratio of the two affine costs is monotone or flat.
    # Check both endpoints with old-issue vs new-completion, using the same
    # k on both sides. Average costs before dividing, never average ratios.
    result = {}
    for mode in MODES:
        def bounds(prices, j):
            prefix, body, branch = prices[mode]
            for lo, hi in (prefix, body, branch):
                require(0 <= lo <= hi and isfinite(hi), "invalid per-visit bounds")
            base = prefix[j] + n * body[j]
            return [base, base + n * branch[j]]

        before, after = bounds(a["prices"], 0), bounds(b["prices"], 1)
        require(all(isfinite(v) and v > 0 for v in before + after), "invalid prices")
        ratios = [x / y for x, y in zip(before, after)]
        result[mode] = dict(reference=before, alternative=after, ratios=ratios, midpoint=sum(before) / sum(after))
    lower = min(min(v["ratios"]) for v in result.values())
    midpoint = min(v["midpoint"] for v in result.values())
    require(DEFAULT_ADMISSION.qualifies_speedup(midpoint) and SECONDARY_ADMISSION.qualifies_speedup(lower),
            "insufficient paired benefit")
    return dict(scenarios=result, worst=lower, midpoint=midpoint)

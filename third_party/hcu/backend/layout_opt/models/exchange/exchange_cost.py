"""Common pricing and evidence for verified same-width encodings.

Use only the frozen, verified normal program. Include all repeated reads and
issue packets at their original tariff. No credit for speculative cache hits.
"""
from hashlib import sha256
import json
from math import fsum, prod

from ...policy.nonmatrix_width import (
    _conversions, _count, _positive, _prices, _register_supply, _require,
    _scratch_sync, _work, _writeback,
)
from .transport_estimate import scoped_transport
from ...core.identity import digest
from ...analysis.wave_visits import distribution, outline
from ...policy.width_cost import _issue_mix, _observe


def _span(mapping, request, lanes):
    rank, axis, size, threads = map(_count, mapping)
    _require(rank > axis and size and threads and lanes % threads == 0, "unknown blocked store")
    slots = _count(request["maximum_element_request_slots"])
    packets = _count(request["charged_wave_packets"])
    _require(slots and packets and slots % (lanes * packets) == 0, "unproved store vector")
    vector = slots // (lanes * packets)
    # If size exceeds vector, adjacent lanes may be separated by holes
    # at the granularity of each actual store. Never assume extra merging.
    return dict(rank=rank, axis=axis, size=size, threads=threads, vector=vector,
                exposure=max(1, size / vector), dependent=request["data_dependent_address"],
                region=request["control_region"], masked=request["has_ssa_mask"])


def _store_lanes(module, native, requests, lanes):
    ops = [op for op in requests if op["kind"] == "store"]
    _require(hasattr(native, "blocked_store_lanes"), "store mapping unavailable")
    sites = native.blocked_store_lanes(module)
    _require(len(sites) == len(ops) > 0, "missing store mapping")
    return [_span(s, op, lanes) for s, op in zip(sites, ops)]


def _guard_store(x, y):
    old, new = x["store_lanes"], y["store_lanes"]
    _require(len(old) == len(new) > 0, "unpaired store sites")
    for a, b in zip(old, new):
        _require(all(a[k] == b[k] for k in ("rank", "masked", "dependent", "region")),
                 "unpaired store domain")
        if a["dependent"] or a["masked"] or b["vector"] == 1:
            _require(b["exposure"] <= a["exposure"], "wider scalar store span")
        if a["dependent"] and x["width"] == y["width"]:
            # At unchanged issue width, do not shift exchange work onto
            # additional memory instructions feeding an indirect store.
            key = a["region"]
            _require(y["prices"][key]["vm"] <= x["prices"][key]["vm"],
                     "extra memory issue on indirect write path")


def _supported(arm, reference):
    return (not arm["program"] and not any(arm["totals"][4:]) and arm["peak"] == arm["resident"] == 1
            and (arm["shared"] > 0 if reference else arm["shared"] == 0))


def _empty_returns(module, flow, priced):
    if not flow["cfg"]:
        return []
    from ...analysis.source_visits import _Scope, _outline_graph

    scope = _Scope(_outline_graph(module), flow, module.get_entry_func_name())
    result = []
    for block, key in scope.region_of.items():
        if key in priced:
            continue
        op, = (scope.nodes[i] for i in scope.blocks[block]["operations"])
        _require(op["operation"] == "tt.return" and not op["inputs"], "missing active block cost")
        result.append(key)
    return sorted(result)


def _evidence(row, reference, load, options, grid, native, measure, profile):
    arm = _observe(row, load, options, grid, native, measure, profile)
    _require(_supported(arm, reference), "not full scratch elimination")
    _require("_nonmatrix" in arm, "missing nonmatrix observation")
    module, _, _, service, closure = arm["_nonmatrix"]
    flow = closure["scoped_work"]
    _require(not flow["structured_control"], "unproved loop")
    tree = outline(module, flow)
    ctx = options.layout_execution_context
    regs = json.loads(native.early_wave_supply_resources(module))
    _require(regs["pressure_available"] is True and regs["input_sha256"] == arm["normal_sha256"],
             "unbound register supply")
    live, words = _register_supply(regs, arm, profile)
    facts = json.loads(native.early_collective_supply_facts(module))
    plan = json.loads(native.analyze_current_layout_collective_facts(module, ctx))
    combiners, writes = _writeback(module)
    _require(plan["available"] and not (combiners or plan["operations"] or facts["collective_sites"]),
             "collective ownership")
    req = service["projected_memory_request_bounds"]
    mix = _issue_mix(req, arm["regions"])
    _require(writes and len(writes) == sum(op["kind"] == "store" for op in req["operations"]),
             "unknown store effects")
    memory = []
    for op in req["operations"]:
        _require(op["bound_available"] and op["kind"] in ("load", "store") and
                 all(type(op[k]) is bool for k in ("has_ssa_mask", "data_dependent_address")),
                 "unproved addressing")
        memory.append(tuple(op[k] for k in ("kind", "control_region", "has_ssa_mask", "data_dependent_address")))
    # A change in physical bytes must be entirely explained by read replication.
    work = {}
    for k, info in mix.items():
        reads = _count(info["load_bytes"] - arm["regions"][k][2])
        work[k] = (reads, info["store_bytes"])
    _require(any(x for x, _ in work.values()), "missing read traffic")
    terms = _conversions(closure, facts, profile, arm)
    _require(bool(terms) == reference, "new or missing communication")
    regions = scoped_transport(closure, profile, min(profile["partitions"], arm["width"]), arm["shared"])
    _require(len(regions) <= 1, "cross-region scratch reuse")
    releases, effects = _scratch_sync(module, native, options, arm, closure, plan, region=next(iter(arm["regions"])))
    physical = service["physical_wave_work"]["per_control_region_invocation"]
    _require(physical.keys() == arm["regions"].keys(), "unbound physical work")
    prices = {}
    for key, totals in arm["regions"].items():
        prices[key] = _prices(dict(width=arm["width"], totals=totals), physical[key], regions.get(key, ()),
                              grid, profile, len(releases) if key in regions else 0)
    _require(sha256(module.str_nodebug().encode()).hexdigest() == arm["normal_sha256"], "changed normal program")
    lanes = _store_lanes(module, native, req["operations"], profile["caps"]["wave_size"])
    return dict(store_lanes=lanes, tree=tree, cfg=flow["cfg"], empty=_empty_returns(module, flow, prices),
                words=words, waves=live, width=arm["width"], shared=arm["shared"],
                stores=digest(repr(writes)), memory=memory, work=work, prices=prices,
                releases=releases, effects=effects, normal_sha256=arm["normal_sha256"],
                normal_with_abi_sha256=arm["normal_with_abi_sha256"])


def _bound(prices, latency, end):
    # Charge the common memory startup once per path, including branches
    # and joins. The empty blocks themselves have no independent startup.
    values = {None: _positive(latency["global_latency"])}
    for key, v in prices.items():
        ready = v["core"] + v["vm"] + v["conversion"][end] + v["collective"]
        ready += v["reuse_barriers"] * latency["barrier_latency"]
        values[key] = max(ready, v["link"])
    return values


def _same_allocation(x, y, caps):
    """Check both liveness estimates in hardware allocation units."""
    lanes = _count(caps["wave_size"])
    quantum = _count(caps["register_allocation_words_per_wave"])
    _require(lanes and quantum, "unknown register allocation")

    def units(words):
        return (_count(words) * lanes + quantum - 1) // quantum

    _require(len(x["words"]) == len(y["words"]) == 2 and
             all(0 < units(b) <= units(a) for a, b in zip(x["words"], y["words"])),
             "larger register allocation")


def _projected_guard(x, y, caps):
    # Do not move stores onto a different lane mapping or speculate on
    # indirect or conditional paths. Only direct operand copies can trade
    # additional issue for the complete elimination of their exchange.
    _same_allocation(x, y, caps)
    _require(len(x["prices"]) == len(y["prices"]) == 1 and not x["empty"] and not y["empty"]
             and not x["cfg"] and not y["cfg"] and x["store_lanes"]
             and x["store_lanes"] == y["store_lanes"]
             and all(not dep for _, _, _, dep in x["memory"]), "unproved projected traffic")
    for key, a in x["prices"].items():
        b = y["prices"][key]
        # The full change in VMEM issue, VALU issue and link occupancy
        # must fit inside the saved transfer service even before reuse
        # barriers are credited. Do not discount duplicate payloads.
        debit = fsum(max(0, _work(b[k]) - _work(a[k])) for k in ("core", "vm", "link"))
        _require(_count(a["conversion_barriers"]) >= 2 and len(a["conversion"]) == 2
                 and all(_positive(price) > debit for price in a["conversion"])
                 and b["conversion"] == [0, 0], "uncovered projected read cost")


def _access_guard(x, y, caps=None):
    _guard_store(x, y)
    # Preserve every memory site and logical footprint. Shared copies
    # can be coalesced later by normal lowering, with no credit here.
    _require(x["memory"] == y["memory"] and x["stores"] == y["stores"]
             and x["work"] == y["work"], "changed memory sites or logical footprint")
    _require(all(not price["total_barriers"] for price in y["prices"].values()), "synchronization left")
    if caps is not None:
        _projected_guard(x, y, caps)
        return
    for key, price in x["prices"].items():
        next_price = y["prices"][key]
        _require(next_price["core"] <= price["core"] and next_price["vm"] <= price["vm"],
                 "issue inflation")


def _paths(x, y, groups, latency, size):
    # A single CTA row finishes when its last CTA finishes. Use the
    # maximum known path and reject any deterioration on shorter paths.
    _require(x["tree"] == y["tree"] and x["cfg"] == y["cfg"] and x["empty"] == y["empty"]
             and x["prices"].keys() == y["prices"].keys(), "unpaired control")
    _require(size > 0 and sum(groups.values()) == size and all(len(paths) == 1 and _count(count) > 0
             for paths, count in groups.items()), "unknown CTA paths")
    paths = [paths[0] for paths in groups]
    _require(all(path and all(_count(n) > 0 and (k in x["prices"] or k in x["empty"]) for k, n in path)
                 for path in paths), "unpriced active region")
    results = []
    for endpoint in (0, 1):
        def cost(a):
            overlap = {key: dict(v, link=min(v["link"], x["prices"][key]["link"]))
                       for key, v in a["prices"].items()}
            terms = _bound(overlap, latency, endpoint)
            if a is y:
                # Even when VMEM overlaps the exchange, serialize any *extra*
                # transfer charge against the critical path. Do not
                # double-count the excess if the path is link-bound.
                for key, price in a["prices"].items():
                    prior = x["prices"][key]["link"]
                    extra = max(0, price["link"] - prior)
                    terms[key] += extra
            return [terms[None] + fsum(terms.get(k, 0) * n for k, n in path) for path in paths]

        before, after = cost(x), cost(y)
        _require(all(_positive(b) <= _positive(a) for a, b in zip(before, after)), "slower CTA path")
        results.append(dict(before=before, after=after, speedup=max(before) / max(after)))
    return min(e["speedup"] for e in results), results


def _compare(x, y, groups, latency, size, projected_caps=None):
    _require(x["width"] == y["width"] and x["shared"] > 0 and not y["shared"]
             and any(p["conversion_barriers"] for p in x["prices"].values()), "no synchronization removed")
    # Eliminating synchronization pays for the move. Equal register
    # demand earns no credit but preserves the original supply.
    _require(all(len(v[k]) == 2 for v in (x, y) for k in ("words", "waves"))
             and (projected_caps is not None or all(0 < b <= a for a, b in zip(x["words"], y["words"])))
             and all(b >= a > 0 for a, b in zip(x["waves"], y["waves"])), "register demand increased")
    _access_guard(x, y, projected_caps)
    return _paths(x, y, groups, latency, size)


def price(pair, desc, options, grid, native, measure, profile, proof):
    conversions, projected = map(_count, proof)
    _require(conversions > projected, "missing exchange")
    row = dict(num_warps=options.num_warps, trial=0)

    def observe(module, reference):
        return _evidence(row, reference, lambda _: (module, desc), options, grid, native, measure, profile)

    x, y = observe(pair[0], True), observe(pair[1], False)
    groups = distribution(x["tree"], x["cfg"], options.layout_execution_context, grid,
                          options.layout_analytic_unified_task_budget)
    gain, checks = _compare(x, y, groups, profile["parameters"], prod(grid), profile["caps"] if projected else None)
    return dict(minimum=gain, endpoints=checks, regions=[x["prices"], y["prices"]],
                words=[x["words"], y["words"]], stores=[x["store_lanes"], y["store_lanes"]])

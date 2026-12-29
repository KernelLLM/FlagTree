"""Ordinary non-matrix width reviews on verified Normal TTGIR."""
from collections import defaultdict
from hashlib import sha256
import json
from math import ceil, fsum, isfinite, prod

from ..models.exchange.transport_estimate import scoped_transport
from ..models import paired_requests
from ..core.cost import (
    DEFAULT_ADMISSION, DIRECTION_ADMISSION, RESOURCE_ADMISSION_SOURCE, RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_ENVELOPE_REGRESSION,
    RESOURCE_MISSING_LDS_MODE, RESOURCE_NO_INDEPENDENT_REDUCTION, RESOURCE_NOMINAL_MARGIN, RESOURCE_UNKNOWN_ALLOCATION,
)

POLICY = "nonmatrix-wave-exchange-v4"
_REPRICED = frozenset({RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_ENVELOPE_REGRESSION, RESOURCE_MISSING_LDS_MODE,
                       RESOURCE_NO_INDEPENDENT_REDUCTION, RESOURCE_NOMINAL_MARGIN, RESOURCE_UNKNOWN_ALLOCATION})
_EVIDENCE_ERRORS = (ValueError, RuntimeError, KeyError, TypeError, ArithmeticError, IndexError, AttributeError, OSError)


def _eligible(previous):
    return previous["trial"] == 0 and repriceable(previous)


def repriceable(previous):
    # Only the resource model's CTA demand, issue, register and LDS terms are
    # replaced. Never override capacity loss, unknown work or a backend veto.
    reasons = set(previous.get("resource_rejections", ()))
    return (not previous.get("admitted")
            and previous["source"] == RESOURCE_ADMISSION_SOURCE and bool(reasons) and reasons <= _REPRICED
            and previous.get("rejection") in reasons | {"resource-comparison-unavailable"})


def _require(proved, reason):
    if not proved:
        raise ValueError(reason)


def _count(n):
    _require(type(n) is int and n >= 0, "invalid nonmatrix count")
    return n


def _work(n):
    _require(type(n) in (int, float) and isfinite(n) and n >= 0, "invalid nonmatrix service")
    return n


def _positive(n):
    _require(_work(n) > 0, "empty nonmatrix service")
    return n


def screen(a, b, *, admission=DEFAULT_ADMISSION):
    """Do not compensate for a new collective or missing bytes with parallelism."""
    w, v = a["width"], b["width"]
    _require(0 < _count(w) < _count(v) and not a["program"] and not b["program"], "not nonmatrix widening")
    x, y = a["totals"], b["totals"]
    _require(x[6] == y[6], "cross-wave reduction sites changed")
    _require(x[5] == y[5], "collective synchronization changed")
    _require(a["regions"].keys() == b["regions"].keys() and len(a["regions"]) == 1,
             "unproved control multiplicity")
    _require(x[0] == y[0] > 0 and x[2] == y[2], "payload or repeated reads changed")
    _require(y[4] * w <= x[4] * v, "per-wave shuffle demand increased")
    _require(y[1] and y[3], "empty issue evidence")
    ratio = min(x[i] * v / (y[i] * w) for i in (1, 3))
    _require(admission.qualifies_speedup(ratio), "insufficient per-wave issue relief")
    return ratio


def _writeback(module, *, absorb_reshape=False):
    """Inspect operation kinds and SSA edges, never symbol names or printed IR."""
    bodies, producers, reductions = defaultdict(list), {}, []
    values, arguments, writes = {}, set(), []

    def origin(arg):
        # A conversion may change lane ownership but not the logical SSA value.
        # Verify its physical write/read protocol separately in _conversions.
        _require(arg.id() in values, "unresolved writeback value")
        return values[arg.id()]

    def visit(op):
        name = op.get_name()
        if ("atomic" in name or name in ("tt.scan", "tt.histogram", "tt.call", "tt.extern_elementwise",
                                          "tt.inline_asm_elementwise", "ttg.local_store", "ttg.local_alloc")
                or op.get_bool_attr("isVolatile")):
            raise ValueError("unproved writeback or side effect")
        block = op.get_block()
        if block is not None and block.id() not in arguments:
            arguments.add(block.id())
            for i in range(block.get_num_arguments()):
                values[block.get_argument(i).id()] = ("argument", i)
        if name in ("math.absf", "math.exp", "math.exp2", "arith.uitofp") and op.get_num_results() == 1:
            producers[op.get_result(0).id()] = name
        if absorb_reshape and name in ("tt.reshape", "ttg.convert_layout") and op.get_num_operands() == op.get_num_results() == 1:
            if producers.get(op.get_operand(0).id()) == "math.absf":
                producers[op.get_result(0).id()] = "math.absf"
        if name.startswith(("arith.", "math.")) or name == "tt.reduce.return":
            bodies[block.get_parent().id()].append(op)
        if name == "tt.reduce":
            _require(op.get_num_operands() == 1 and op.get_num_regions() == 1, "unproved reduction tuple")
            reductions.append((op.get_region(0).id(), op.get_operand(0).id()))

        if op.get_num_results() or name in ("tt.store", "hcug.buffer_store"):
            operands = tuple(origin(op.get_operand(i)) for i in range(op.get_num_operands()))
            if name in ("tt.store", "hcug.buffer_store"):
                writes.append((name, operands))
            for i in range(op.get_num_results()):
                if name == "ttg.convert_layout":
                    _require(len(operands) == op.get_num_results() == 1, "unknown conversion signature")
                    value = operands[0]
                else:
                    value = sha256(repr((name, i, operands)).encode()).hexdigest()
                values[op.get_result(i).id()] = value

    module.walk(visit)
    result = []
    for region, arg in reductions:
        body = bodies[region]
        _require(len(body) == 2, "unproved reduction combiner")
        op, ret = body
        block = op.get_block()
        _require(ret.get_name() == "tt.reduce.return" and ret.get_num_operands() == 1
                 and op.get_num_results() == 1 and op.get_result(0).id() == ret.get_operand(0).id()
                 and op.get_num_operands() == block.get_num_arguments() == 2
                 and all(op.get_operand(i).id() == block.get_argument(i).id() for i in range(2)),
                 "unproved reduction operands")
        result.append((op.get_name(), arg in producers))
    return result, writes


def _collectives(facts, plan, combiners, arm, profile):
    _require(plan["available"] is True and
             all(r["available"] is True and r["frequency_available"] is True and r["frequency"] == 1
                 for r in plan["operations"]),
             "unbound reduction geometry")
    return _per_visit_collectives(facts, plan, combiners, arm, profile)


def _per_visit_collectives(facts, plan, combiners, arm, profile, *, modular=()):
    sites, routes = facts["collective_sites"], plan["operations"]
    _require(len(sites) == len(routes) == len(combiners),
             "incomplete collective plan")
    words = profile["caps"]["wave_size"]
    domain, transfer = [], [0] * 6
    for site, route, (combine, magnitude) in zip(sites, routes, combiners):
        _require(site["operation"] == route["operation_name"] == "tt.reduce"
                 and route["geometry_available"] is True
                 and site["axis"] == route["axis"] and route["warp_size"] == words
                 and route["threads_per_cta"] == words * arm["width"],
                 "unbound reduction geometry")
        reg, lane, warp = (_count(site[k + "_axis_rank"]) for k in ("register", "lane", "warp"))
        _require(reg + lane + warp <= 63 and 2 ** (reg + lane + warp) == site["axis_elements"]
                 and _count(site["axis_groups"]) and 2 ** warp <= arm["width"] and 2 ** lane <= words
                 and route["cross_warp"] is bool(warp), "unproved reduction coverage")
        # A lane/register repartition is only allowed within the same wave for
        # order-independent integer extrema/bit operations or magnitude extrema.
        integer = bool(modular) and route["operation"] in modular and combine in {"arith.addi", "arith.muli"}
        local = (not warp and (integer or combine in {"arith.maxsi", "arith.minsi", "arith.maxui", "arith.minui",
                                          "arith.andi", "arith.ori", "arith.xori"}
                               or magnitude and combine in {"arith.maxnumf", "arith.minnumf"}))
        if not local:
            _require(not warp or integer or combine in {"arith.maxnumf", "arith.minnumf", "arith.maxsi", "arith.minsi",
                                             "arith.maxui", "arith.minui", "arith.andi", "arith.ori", "arith.xori"},
                     "order-sensitive cross-wave tree")
        per = route["per_invocation"]
        barriers = _count(per["collective_shared_block_sync_sites"])
        _require(barriers == (2 if warp else 0), "unproved collective release")
        counts = [barriers, int(bool(warp))]
        for side in ("read", "write"):
            for unit in ("warp_issues", "lane_bytes"):
                counts.append(_count(per["collective_shared_" + side + "_active_" + unit]))
        transfer = [u + v for u, v in zip(transfer, counts)]
        domain.append((site["axis"], site["axis_elements"], site["axis_groups"],
                       tuple(route["payload_and_storage_bits"]), combine, warp, () if local else (reg, lane)))
    _require(transfer == list(arm["totals"][5:11]), "collective traffic does not reconcile")
    return domain


def _conversions(closure, facts, profile, arm, *, scoped=False):
    routes, sites = closure["conversion_routes"], facts["conversion_sites"]
    _require(len(routes) == len(sites) == len({_count(r["operation"]) for r in routes}),
             "unbound conversion sites")
    kinds = {"register-only": "register-only-or-identity", "intra-wave-shuffle": "warp-shuffle",
             "shared-transfer": "lds"}
    for site, route in zip(sites, routes):
        dep = site["dependency"]
        _require(route["route"] == kinds[site["route"]] and dep["same_block_ssa_closed"] is True
                 and dep["value_flow_closed"] is True and "atomic-memory" not in dep["observable_consumers"],
                 "unclosed conversion consumer")
    for packet in closure["operations"]:
        _require(packet["transport_kind"] == "implicit-layout-conversion"
                 and packet["physical_waves"] == arm["width"], "unsupported shared transfer")
    issue = min(arm["width"], profile["partitions"])
    stages = scoped_transport(closure, profile, issue, arm["shared"])
    _require(stages.keys() <= arm["regions"].keys(), "unbound exchange region")
    terms = [s for group in stages.values() for s in group]
    _require(len(terms) == sum(r["route"] != "register-only-or-identity" for r in routes),
             "unpriced exchange")
    return stages if scoped else terms


def _allocation_releases(arm, effects, fences, sizes):
    """Bind the planner to the allocated intervals and every intervening release."""
    _require(len(effects) == len(sizes) == len({e["site"] for e in effects}), "incomplete scratch inventory")
    inserted = set()
    for row in fences:
        site = _count(row["site"])
        _require(row["inserted"] is True and site in sizes and site not in inserted,
                 "unbound or duplicate scratch release")
        inserted.add(site)

    # Straight-line, synchronous scratch operations. A fence orders all previous
    # uses, not just the immediately preceding operation. Do not credit an
    # overlapping multi-wave interval unless the target actually released it.
    active = []
    for effect in effects:
        site = _count(effect["site"])
        op, size = sizes[site]
        _require(op == effect["name"] and len(effect["intervals"]) == 1, "unexpected scratch effect")
        start, count = map(_count, effect["intervals"][0])
        _require(0 < size <= count and start + count <= arm["shared"], "unbound scratch extent")
        if site in inserted:
            active.clear()
        if arm["width"] > 1:
            _require(all(start >= hi or start + count <= lo for lo, hi in active),
                     "scratch reused without a release")
        active.append((start, start + count))
    # A wave-local order edge is not a physical rendezvous between waves.
    return sorted(inserted) if arm["width"] > 1 else []


def _scratch_sync(module, native, options, arm, closure, plan, *, region=None, reduction_regions=None):
    from ..models.control.default_source_cost import _synchronous_local_only
    from ..models.exchange.sync import observe_exact_sync

    _require(_synchronous_local_only(module), "unproved asynchronous effects")
    if reduction_regions is None:
        if region is None:
            region, = arm["regions"]
        _require(region in arm["regions"], "unknown scratch region")
        reduction_regions = {op["operation"]: region for op in plan["operations"]}
    _require(reduction_regions.keys() == {op["operation"] for op in plan["operations"]}
             and set(reduction_regions.values()) <= arm["regions"].keys(), "unknown scratch region")
    sizes, collective_regions = {}, {}
    for route in closure["conversion_routes"]:
        if route["route"] == "lds":
            sizes[_count(route["operation"])] = ("ttg.convert_layout", _count(route["scratch_bytes"]))
    for op in plan["operations"]:
        size = _count(op["scratch_bytes"])
        _require((size > 0) == op["cross_warp"], "unproved reduction scratch")
        if size:
            site = _count(op["operation"])
            _require(site not in sizes, "overlapping shared site identities")
            sizes[site] = ("tt.reduce", size)
            collective_regions[site] = reduction_regions[site]
    if not sizes:
        _require(not arm["shared"], "unexplained scratch allocation")
        return [], []
    facts = observe_exact_sync(module, options, native, closure, collective_regions=collective_regions)
    _require(facts["normal_sha256"] == arm["normal_sha256"] and facts["allocated_shared_bytes"] == arm["shared"],
             "mismatched synchronization proof")
    sites = _allocation_releases(arm, facts["effects"], facts["fences"], sizes)
    return sites, facts["effects"]


def _prices(arm, physical, terms, grid, profile, reuse=0, *, memory=None, trace_requests=False):
    """Per CTA, same clock units as the hardware profile. Never a timing label."""
    p, caps = profile["parameters"], profile["caps"]
    waves = min(arm["width"], _count(profile["partitions"]))
    lanes = caps["wave_size"]
    x = arm["totals"]
    units = min(prod(grid), caps["compute_units"])
    packets, payload = (x[1], x[0]) if memory is None else memory
    link = payload * units / _positive(p["global_bandwidth"])
    vm = packets * _positive(p["global_batch_interval"]) / waves
    scalar = _count(physical["unclassified_scalar_wave_groups"]) * lanes / _positive(p["local_compute_rate"])
    alu = _work(physical["valu_ns_cu"]) + scalar
    shuffle = x[4] * lanes * 4 / _positive(p["wave_exchange_bandwidth"])
    # Divide single-CTA lane work over real issue partitions only. Extra
    # resident waves are a feasibility check, never additional issue units.
    core = (alu + shuffle) * profile["partitions"] / waves
    fence = _positive(p["barrier_latency"])
    reduce = (x[8] + x[10]) / _positive(p["shared_bandwidth"])
    reduce += x[5] * fence + 2 * x[6] * _positive(p["shared_latency"])
    conversion_sync = sum(_count(t["bounds"][0]["cta_barriers"]) for t in terms)
    inter_op = _count(reuse) * fence
    prices, movement, ready_base = [], [], []
    for endpoint in (0, 1):
        # The transport tariff includes the CTA release on the dependent path.
        # An issue-only bound needs the same release added exactly once.
        stages = [t["bounds"][endpoint] for t in terms]
        issue = fsum(_work(t["issue_ns"]) for t in stages) + conversion_sync * fence
        completion = fsum(max(_work(t["dependency_ns"]), t["issue_ns"]) for t in stages)
        exchange = max(issue, completion) if endpoint else issue
        movement.append(exchange)
        ready_base.append(core + reduce + exchange + inter_op)
        latency = _positive(p["global_latency"]) if packets else 0.
        ready = core + vm + reduce + exchange + inter_op + latency
        prices.append(_positive(max(link, ready)))
    result = dict(cost=prices, conversion=movement, conversion_barriers=conversion_sync, collective=reduce,
                  collective_barriers=x[5], reuse_barriers=reuse, total_barriers=x[5] + conversion_sync + reuse,
                  core=core, vm=vm, link=link, partitions=waves)
    if trace_requests:
        result["request_recipe"] = dict(ready_base_ns=ready_base, packet_ns=p["global_batch_interval"] / waves,
                                        latency_ns=_positive(p["global_latency"]),
                                        link_ns_per_byte=units / p["global_bandwidth"])
    return result


def observe(arm, raw, profile, grid, *, bound_requests=False):
    """Validate SSA ownership, global writes and all synchronized phases before pricing."""
    from .width_cost import _issue_mix
    module, native, options, service, closure = raw
    _require(not closure["scoped_work"]["cfg"] and not closure["scoped_work"]["structured_control"]
             and service["aggregate_execution_available"] is True, "unproved flow")
    text = module.str_nodebug()
    regs = json.loads(native.early_wave_supply_resources(module))
    _require(regs["input_sha256"] == arm["normal_sha256"] == sha256(text.encode()).hexdigest()
             and regs["pressure_available"] is True,
             "missing normal register supply")
    facts = json.loads(native.early_collective_supply_facts(module))
    plan = json.loads(native.analyze_current_layout_collective_facts(module, options.layout_execution_context))
    combiners, stores = _writeback(module)
    domain = _collectives(facts, plan, combiners, arm, profile)
    requests = service["projected_memory_request_bounds"]
    _issue_mix(requests, arm["regions"])
    memory = []
    for op in requests["operations"]:
        _require(type(op["has_ssa_mask"]) is bool and op["data_dependent_address"] is False,
                 "unproved addressing")
        memory.append((op["kind"], op["charged_payload_bytes"], op["has_ssa_mask"]))
    _require({m[0] for m in memory} == {"load", "store"}, "no matched read and write")
    _require(len(stores) == sum(m[0] == "store" for m in memory), "unbound store sequence")
    terms = _conversions(closure, facts, profile, arm)
    releases, effects = _scratch_sync(module, native, options, arm, closure, plan)
    _require(module.str_nodebug() == text, "widening evidence changed input")
    region = next(iter(arm["regions"]))
    physical = service["physical_wave_work"]["per_control_region_invocation"][region]
    price = _prices(arm, physical, terms, grid, profile, len(releases), trace_requests=bound_requests)
    if bound_requests:
        from ..models.matrix.cost import _memory_bounds

        # Preserve P2's independent envelope when the logical pair cannot be
        # proved. Its mask populations remain independent.
        ops = requests["operations"]
        unconditional = [op for op in ops if op["has_ssa_mask"] is False]
        low = tuple(sum(_count(op[field]) for op in unconditional)
                    for field in ("charged_wave_packets", "charged_payload_bytes"))
        physical_regions = {region: physical}
        high = _memory_bounds(service, physical_regions)[region]
        price["request_bounds"] = [
            _prices(arm, physical, terms, grid, profile, len(releases), memory=bound)["cost"]
            for bound in (low, high)
        ]
    ceilings, words = _register_supply(regs, arm, profile)
    return dict(domain=domain, stores=sha256(repr(stores).encode()).hexdigest(), memory=memory,
                words=words, waves=ceilings, releases=releases, scratch_effects=effects, **price)


def _register_supply(regs, arm, profile):
    ceilings, words = [], []
    caps = profile["caps"]
    alignment = _positive(caps["register_allocation_words_per_wave"])
    for field in ("packed_words_per_thread", "unpacked_words_per_thread"):
        live = _positive(_count(regs[field]))
        words.append(live)
        allocated = ceil(live * caps["wave_size"] / alignment) * alignment
        resident = min(arm["resident"], caps["register_words_per_cu"] // (allocated * arm["width"]))
        _require(resident >= 1, "no resident CTA")
        ceilings.append(resident * arm["width"])
    return ceilings, words


def compare(a, b, nominal):
    _require(a["domain"] == b["domain"], "reduction ownership changed")
    _require(a["memory"] == b["memory"] and a["stores"] == b["stores"], "writeback or read contract changed")
    for arm in (a, b):
        for key in ("words", "waves", "cost"):
            _require(len(arm[key]) == 2 and all(_positive(x) for x in arm[key]), "incomplete endpoint pair")
    _require(all(y >= x for x, y in zip(a["waves"], b["waves"])), "lost resident wave supply")
    _require(all(y < x for x, y in zip(a["words"], b["words"])), "no register relief")
    low, high = a["cost"], b["cost"]
    if "request_bounds" in a or "request_bounds" in b:
        low, high = a["request_bounds"][0], b["request_bounds"][1]
    ratios = [_positive(x) / _positive(y) for x, y in zip(low, high, strict=True)]
    return min(_positive(nominal), *ratios)


def _active_site(row, op, arm, wave_size):
    """Per memory op, active byte slots by physical wave, not ISA transactions."""
    kind = op["kind"]
    ownership = {"load": "all-owner-slots", "store": "canonical-store-free-variable-masks"}
    _require(row["operation"] == op["operation"] and row["owner_slot_policy"] == ownership[kind]
             and row["available"] is True and row["executed_in_scenario"] is True and row["mask_known"] is True
             and row["geometry_only"] is True and row["loop_multiplicity_applied"] is False,
             "unproved active memory slots")
    width = _count(arm["width"])
    element, vector = _count(row["element_bytes"]), _count(row["vector_elements"])
    _require(element and vector and len(row["batches"]) == _count(row["access_batches"]),
             "incomplete active packet geometry")
    load = [0] * width
    seen = set()
    for packet in row["batches"]:
        w, group = _count(packet["warp"]), _count(packet["register_group"])
        lanes, slots = _count(packet["active_lanes"]), _count(packet["active_element_slots"])
        _require(w < width and lanes <= wave_size and lanes <= slots <= lanes * vector
                 and (w, group) not in seen, "invalid active packet")
        seen.add((w, group))
        load[w] += slots * element
    total = sum(load)
    _require(total == _count(row["active_element_slots"]) * element <= _count(op["maximum_payload_bytes"]),
             "active payload mismatch")
    return (kind, _count(row["pointer_argument"]), element, total), load


def _active_grid(arm, raw, grid, profile):
    """For masked launches fitting one CTA per CU, bind every CTA. No sampled mask extrapolation."""
    from itertools import product

    module, native, options, service, _ = raw
    binding = options.layout_execution_context
    digest = sha256(binding.encode()).hexdigest()
    _require(json.loads(binding)["grid"] == list(grid) and service["execution_context_sha256"] == digest,
             "unbound predicate context")
    ops = service["projected_memory_request_bounds"]["operations"]
    wave_size = profile["caps"]["wave_size"]
    partitions = min(arm["width"], profile["partitions"])
    geometry, peak = [], {"load": 0, "store": 0}
    for xyz in product(*(range(d) for d in grid)):
        scene = dict(schema="early-layout-scenario-v1", program_id=list(xyz), loop_iterations=[])
        graph = json.loads(native.early_sector_graph(module, binding, json.dumps(scene)))
        _require(graph["available"] is True and graph["read_only"] is True and graph["passes_executed"] == 0
                 and graph["input_sha256"] == arm["normal_sha256"] and graph["execution_context_sha256"] == digest
                 and graph["num_warps"] == arm["width"] and graph["wave_size"] == wave_size
                 and graph["scenario_supplied"] is True and graph["program_id"] == list(xyz)
                 and graph["bound_loop_iterations"] == 0, "mismatched predicate evidence")
        rows = graph["memory_accesses"]
        sites = {r["operation"]: r for r in rows}
        _require(len(rows) == len(ops) == len(sites) and sites.keys() == {op["operation"] for op in ops},
                 "incomplete predicate sites")
        current, charges = [], {"load": 0, "store": 0}
        for op in ops:
            logical, distribution = _active_site(sites[op["operation"]], op, arm, wave_size)
            kind, _, _, total = logical
            # A packet group can use no more than the real issue partitions.
            # Retain the busiest physical wave at every site instead of dividing by nominal width.
            charges[kind] += max(max(distribution), ceil(total / partitions))
            current.append((logical, distribution))
        geometry.append(current)
        for kind in charges:
            peak[kind] = max(peak[kind], charges[kind])
    _require(sha256(module.str_nodebug().encode()).hexdigest() == arm["normal_sha256"],
             "predicate proof changed input")
    contract = [[item for item, _ in cta] for cta in geometry]
    return dict(ctas=len(geometry), contract_sha256=sha256(repr(contract).encode()).hexdigest(),
                peak_bytes=peak, first_cta=geometry[0])


def _active_ratio(a, b):
    _require(a["ctas"] == b["ctas"] and a["contract_sha256"] == b["contract_sha256"],
             "active writeback or read extent changed")
    return min(_positive(a["peak_bytes"][k]) / _positive(b["peak_bytes"][k]) for k in ("load", "store"))


def _narrow_collectives(result, arm, facts, plan, combiners, profile):
    from ..models.control.width_slots import modular_reductions

    ops, sites = plan["operations"], facts["collective_sites"]
    ids = [_count(r["operation"]) for r in ops]
    _require(len(ids) == len(set(ids)) == len(combiners) == len(sites)
             and set(ids) == result["reductions"].keys() and not plan["explicit_shared_operation_ids"],
             "unmatched-width-collective-operations")
    if not plan["available"]:
        # Visit multiplicity is carried by the common CFG/SCF tree.
        frequency = "unknown invocation frequency/control path; no one-trip imputation"
        missing = [dict(operation=p["operation"], reason=frequency) for p in ops if not p["available"]]
        _require(missing and plan["issues"] == missing and all(p["frequency_available"] is False
                 and p["frequency"] is None and p["reason"] == frequency for p in ops if not p["available"]),
                 "unpriced-width-collective-geometry")
    grouped = defaultdict(list)
    for site, op, combine in zip(sites, ops, combiners, strict=True):
        grouped[result["reductions"][op["operation"]]].append((site, op, combine))
    modular = ()
    if any(c[0] in {"arith.addi", "arith.muli"} for c in combiners):
        try:
            modular = modular_reductions(*result["logical_input"])
        except _EVIDENCE_ERRORS:
            pass
    # Integer extrema and bit operations permit an ownership change.
    # Keep the physical tree attached to other combiners.
    associative = {"arith.maxsi", "arith.minsi", "arith.maxui", "arith.minui", "arith.andi", "arith.ori", "arith.xori"}
    domain = {}
    for region, totals in arm["regions"].items():
        site, route, combine = zip(*grouped[region], strict=True) if grouped[region] else ((), (), ())
        scope = _per_visit_collectives(dict(collective_sites=site), dict(operations=route), combine,
                                       arm | dict(totals=totals), profile, modular=modular)
        if scope:
            domain[region] = [d[:-2] if d[4] in associative or op["operation"] in modular else d
                              for d, op in zip(scope, route, strict=True)]
    return domain


def _observe_narrow(arm, raw, profile, grid):
    from ..models.control import width_service
    from ..models.control.default_source_cost import _synchronous_local_only

    module, native, options, _, closure = raw
    result = width_service.observe(arm, raw, profile, grid)
    _require(_synchronous_local_only(module) and not any(row["wave_sync_sites"] for row in result["work"].values()),
             "unpriced-width-local-synchronization")
    values = arm["totals"]
    if not result["reductions"] and not arm["shared"] and not any(values[4:]) and all(
            r["route"] == "register-only-or-identity" for r in closure["conversion_routes"]):
        # Register-only conversion must have no physical transfer inventory.
        _require(not closure["operations"], "unpriced-width-local-transfer")
        return result | dict(local={}, collectives={})
    facts = json.loads(native.early_collective_supply_facts(module))
    plan = json.loads(native.analyze_current_layout_collective_facts(module, options.layout_execution_context))
    combiners, _ = _writeback(module, absorb_reshape=True)
    domain = _narrow_collectives(result, arm, facts, plan, combiners, profile)
    terms = _conversions(closure, facts, profile, arm, scoped=True)
    releases, _ = _scratch_sync(module, native, options, arm, closure, plan, reduction_regions=result["reductions"])
    sites = {r["operation"]: r["frequency"]["control_region"] for r in closure["conversion_routes"] if r["route"] == "lds"}
    sites.update(result["reductions"])
    counts = defaultdict(int)
    for site in releases:
        counts[sites[site]] += 1
    params, lanes = profile["parameters"], profile["caps"]["wave_size"]
    local = {}
    for region, totals in arm["regions"].items():
        reuse = counts[region] * _positive(params["barrier_latency"])
        if not (any(totals[4:]) or region in terms or reuse):
            continue
        prices = _prices(arm | dict(totals=totals), result["work"][region], terms.get(region, ()),
                         grid, profile, counts[region])
        # The lower endpoint need not charge a fused shuffle. Its upper
        # endpoint still includes all of the projected lane traffic.
        shuffle = totals[4] * lanes * 4 / _positive(params["wave_exchange_bandwidth"])
        fixed = prices["collective"] + reuse
        local[region] = tuple(fixed + t + endpoint for t, endpoint in zip(prices["conversion"], (0., shuffle), strict=True))
    _require(sha256(module.str_nodebug().encode()).hexdigest() == arm["normal_sha256"], "width transfer observer changed input")
    return result | dict(local=local, collectives=domain)


def review_narrow(audit, ref, reference_raw, pending, profile, grid, *, admission):
    """Price narrowed t0 through the existing width proof and backend queue."""
    from ..models.control import width_service
    from .width_cost import _width_choice

    log = audit.setdefault("nonmatrix_review", dict(policy=POLICY, checks=[]))
    log["narrow_policy"] = width_service.POLICY
    left, qualified = None, []
    for item, previous, raw in pending:
        arm = item["inventory"]
        check = dict(num_warps=arm["width"], accepted=False)
        log["checks"].append(check)
        try:
            _require(0 < arm["width"] < ref["width"] and arm["shared"] <= ref["shared"]
                     and arm["resident"] >= ref["resident"], "lost-narrow-width-capacity")
            _require(item["materialized_input_sha256"] == previous["materialized_input_sha256"],
                     "unbound-narrow-width-candidate")
            if left is None:
                try:
                    left = _observe_narrow(ref, reference_raw, profile, grid)
                    log["reference"] = dict(normal_sha256=left["normal"], abi_sha256=left["abi"],
                                            resident_ctas=left["resident"])
                except _EVIDENCE_ERRORS as exc:
                    left = dict(reason=str(exc))
            _require("reason" not in left, "reference: " + left.get("reason", ""))
            right = _observe_narrow(arm, raw, profile, grid)
            check["candidate"] = dict(normal_sha256=right["normal"], abi_sha256=right["abi"],
                                      resident_ctas=right["resident"])
            proof = check["paired_service"] = width_service.compare(left, right, profile, prod(grid), admission=admission)
            if proof["dominance"] == "weak":
                check["weak_offer"] = _width_choice(
                    item, previous, ref, proof["minimum_speedup"], admitted=False, registered=True)
            _require(proof["qualifies"], "no-strict-narrow-width-service-gain")
            gain = proof["minimum_speedup"]
        except _EVIDENCE_ERRORS as exc:
            check["reason"] = str(exc)
            continue
        check.update(accepted=True, gain=gain)
        item.update(primary_reason=item.pop("reason"), comparable=True, original_pressure_ratio=item["pressure_ratio"],
                    pressure_ratio=gain)
        qualified.append((item, previous))
    return qualified


def review(audit, ref, reference_raw, pending, profile, grid, *, admission=DEFAULT_ADMISSION):
    """Last chance for a wider ordinary layout. Leave the final queue and risk filters to the caller."""
    log = audit.setdefault("nonmatrix_review", dict(policy=POLICY, checks=[]))
    left, qualified, request_reference = {}, [], None
    for item, previous, raw in pending:
        arm = item["inventory"]
        check = dict(num_warps=arm["width"], accepted=False)
        log["checks"].append(check)
        try:
            nominal = check["issue_ratio"] = screen(ref, arm, admission=admission)
            supplemental = item.get("review_normal_service", False)
            _require(supplemental or _eligible(previous), "unpriced policy or capacity loss")
            bounds = {"bound_requests": True} if supplemental else {}
            if supplemental not in left:
                label = "bounded_reference" if supplemental else "reference"
                left[supplemental] = log[label] = observe(ref, reference_raw, profile, grid, **bounds)
            reference = left[supplemental]
            right = check["candidate"] = observe(arm, raw, profile, grid, **bounds)
            gain = check["gain"] = compare(reference, right, nominal)
            if supplemental:
                check["independent_request_gain"] = gain
                try:
                    if request_reference is None:
                        try:
                            request_reference = paired_requests.observe(ref, reference_raw, grid)
                        except _EVIDENCE_ERRORS as exc:
                            request_reference = {"reason": str(exc)}
                    if "reason" in request_reference:
                        raise ValueError("reference: " + request_reference["reason"])
                    request_candidate = paired_requests.observe(arm, raw, grid)
                    pair = check["paired_requests"] = paired_requests.compare(
                        request_reference, request_candidate, reference, right, admission=admission)
                    if pair["qualifies"]:
                        gain = check["gain"] = max(gain, min(nominal, pair["minimum_speedup"]))
                except _EVIDENCE_ERRORS as exc:
                    check["paired_requests"] = dict(proved=False, reason=str(exc))
            if item.get("reprice_supply"):
                from .completion_delta import supply
                delta = supply(ref, arm, reference, right, prod(grid), profile)
                check["completion"] = delta
                _require(delta and delta["non_regressing"], "non-dominating-candidate")
                if any(m[2] for m in reference["memory"]):
                    pair = check.get("paired_requests") or {}
                    if pair.get("proved") and not pair.get("qualifies") and admission is DIRECTION_ADMISSION:
                        from .coupled_width import quote
                        from .width_cost import _width_choice
                        check["supply_profile"] = dict(partitions=profile["partitions"],
                                                       caps=dict(compute_units=profile["caps"]["compute_units"]))
                        joint = quote(ref, arm, reference, right, pair, check["supply_profile"], prod(grid))
                        if joint:
                            check.update(paired_service=joint, prior=dict(previous),
                                         weak_offer=_width_choice(item, previous, ref, 1.,
                                                                  admitted=False, registered=True),
                                         reason="deferred-paired-weak-service")
                            continue
                    _require(check.get("paired_requests", {}).get("proved") and
                             check["paired_requests"].get("qualifies"), "unbounded-performance-delta")
            _require(admission.qualifies_speedup(gain), "nonmatrix width below margin")
            if any(m[2] for m in reference["memory"]) and prod(grid) <= profile["caps"]["compute_units"]:
                if "active_reference" not in log:
                    log["active_reference"] = _active_grid(ref, reference_raw, grid, profile)
                active = check["active_candidate"] = _active_grid(arm, raw, grid, profile)
                relief = check["active_ratio"] = _active_ratio(log["active_reference"], active)
                gain = check["gain"] = min(gain, relief)
                _require(admission.qualifies_speedup(gain), "insufficient active wave relief")
        except _EVIDENCE_ERRORS as exc:
            check["reason"] = str(exc)
            continue
        check["accepted"] = True
        item.update(primary_reason=item.pop("reason"), comparable=True, pressure_ratio=gain)
        qualified.append((item, previous))
    return qualified

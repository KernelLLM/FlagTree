"""Resolve equal Wave prices and otherwise unpriced lane-local reductions at a fixed width.

Only frozen, verified normal TTGIR is read here. A reorder cannot add a candidate.
An unpriced proposal must also dominate under paired conditional visits. Neither
a midpoint estimate alone nor a local change alone is an admission.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import prod

from .nonmatrix_width import _writeback
from ..core.identity import candidate_key, digest, ordinary_event_identity
from ..core.cost import DEFAULT_ADMISSION, DIRECTION_ADMISSION, valid_cost
from ..analysis.wave_visits import outline, paired_review
from .width_cost import _normal_service, inventory, physical_profile

POLICY = "wave-reduction-locality-v2"
_UNAVAILABLE = (ArithmeticError, AttributeError, ImportError, IndexError, KeyError, OSError, RuntimeError,
                TypeError, ValueError)


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _positive(n):
    _require(type(n) is int and n > 0, "unknown work")
    return n


def _steps(lanes, order, axis):
    """Binary reduction: low two lane bits use a quad, next two a row, high two cross rows."""
    _require(sorted(order) == list(range(len(lanes))) and axis in order and prod(lanes) == 64
             and all(_positive(v) & (v - 1) == 0 for v in lanes), "unknown lane decomposition")
    stride = prod(lanes[d] for d in order[:order.index(axis)])
    return tuple(stride << i for i in range(lanes[axis].bit_length() - 1))


def _geometry(module, facts, native, context, width, service):
    from triton._C.libtriton.gluon_ir import GluonOpBuilder
    ops = []
    builder = GluonOpBuilder(module.context)
    module.walk(lambda op: ops.append(op) if op.get_name() == "tt.reduce" else None)
    plan = json.loads(native.analyze_current_layout_collective_facts(module, context))
    combine, stores = _writeback(module)
    sites = facts["collective_sites"]
    _require(stores and len(combine) == len(sites) == len(ops) == len(plan["operations"]) > 0,
             "unbound reduction sites")
    regions = service["normal_operation_regions"]
    groups = defaultdict(list)
    for op, site, effect, (kind, magnitude) in zip(ops, sites, plan["operations"], combine):
        axis = site["axis"]
        _require(site["operation"] == effect["operation_name"] == "tt.reduce"
                 and effect["geometry_available"] and effect["axis"] == axis
                 and effect["threads_per_cta"] == width * 64 and effect["warp_size"] == 64
                 and effect["payload_and_storage_bits"] == [32] and effect["cross_warp"] is False
                 and site["warp_axis_rank"] == 0 and effect["scratch_bytes"] == 0, "nonlocal collective")
        layout = builder.get_gluon_layout_from_tensor(op.get_operand(0))
        _require(not layout.cga_layout and prod(layout.warps_per_cta) == width
                 and layout.warps_per_cta[axis] == 1, "unsupported collective layout")
        steps = _steps(layout.threads_per_warp, layout.order, axis)
        _require(len(steps) == site["lane_axis_rank"] and len(steps) > 0
                 and 2 ** (len(steps) + site["register_axis_rank"]) == site["axis_elements"],
                 "partial lane coverage")
        region = regions[str(effect["operation"])]
        key = (region, kind, magnitude, axis, site["axis_elements"], site["axis_groups"],
               tuple(layout.size_per_thread), tuple(layout.threads_per_warp), tuple(layout.warps_per_cta),
               tuple(d for d in layout.order if d != axis),
               tuple(d for d in layout.order if layout.size_per_thread[d] > 1))
        freq = _positive(effect["frequency"]) if effect["frequency_available"] else None
        groups[key].append((steps, freq))
    return groups, sha256(repr(stores).encode()).hexdigest()


def _shuffles(closure, facts, width):
    counts = Counter()
    tail = Counter()
    routes, sites = closure["conversion_routes"], facts["conversion_sites"]
    _require(len(routes) == len(sites), "unbound conversions")
    for route, site in zip(routes, sites):
        _require(route["available"] and not route["requires_lds"], "unknown or shared conversion")
        if route["route"] == "register-only-or-identity" and site["route"] == "register-only":
            continue
        use = site["dependency"]
        _require(route["route"] == "warp-shuffle" and site["route"] == "intra-wave-shuffle"
                 and use["value_flow_closed"], "unclosed shuffle")
        shape, visit = route["wave_geometry"], route["frequency"]
        _require(shape["physical_waves"] == width, "unbound wave count")
        units = _positive(shape["packed_words_per_wave"]) * (len(shape["mixed_transpositions"]) + 1)
        counts[visit["control_region"]] += units
        if (not visit["known_loop_trips"] and not visit["unknown_branch_depth"]
                and not visit["unknown_loop_depth"] and not shape["mixed_transpositions"]
                and use["same_block_ssa_closed"] and use["observable_consumers"] == ["global-or-shared-store"]):
            tail[visit["control_region"]] += units
    return counts, tail


def _observe(row, options, grid, native, load, measure, profile, tie):
    w = row["num_warps"]
    module, descriptor = load(row)
    identity = ordinary_event_identity(module, descriptor)
    _require(module.verify() and module.get_int_attr("ttg.num-warps") == w, "invalid frozen arm")
    raw = module.str_nodebug()
    facts = json.loads(native.early_collective_supply_facts(module))
    _require(facts["collective_sites"] and all(t["operation"] == "tt.reduce" and not t["warp_axis_rank"]
             for t in facts["collective_sites"]), "no local reduction")
    if not tie and row["trial"] == 0:
        _require(len(facts["collective_sites"]) > 1, "no duplicate reduction")
    _require(module.get_int_attr("ttg.num-ctas") == 1 and measure(module) == 0, "shared scratch")
    registers = json.loads(native.early_wave_supply_resources(module))
    _require(registers["pressure_available"] and registers["input_sha256"] == identity["normal_sha256"],
             "unbound pressure")
    pressure = [_positive(registers[key + "_words_per_thread"]) for key in ("packed", "unpacked")]
    ctx = options.layout_execution_context
    closure = json.loads(native.analyze_current_layout_transport_closure(module, ctx))
    service = _normal_service(native, module, ctx, options.layout_analytic_resource_fallback_profile, grid)
    work = inventory(w, 0, service, closure, grid, profile)
    _require(not work["program"] and not any(work["totals"][5:]), "matrix or shared work")
    requests = service["projected_memory_request_bounds"]["operations"]
    _require(requests and all(r["bound_available"] and r["kind"] in ("load", "store") for r in requests),
             "unproved memory issue")
    # SSA instruction numbers can shift when a duplicate subexpression disappears.
    memory = [{k: v for k, v in r.items() if k != "operation"} for r in requests]
    groups, stores = _geometry(module, facts, native, ctx, w, service)
    moves, tail = _shuffles(closure, facts, w)
    physical = service["physical_wave_work"]["per_control_region_invocation"]
    _require(all(not item["wave_sync_sites"] for item in physical.values()), "unpriced wave barrier")
    regions = work["regions"]
    _require(set(moves) <= regions.keys() and all(key[0] in regions for key in groups), "unbound region")
    _require(module.str_nodebug() == raw and identity == ordinary_event_identity(module, descriptor),
             "normal module changed")
    flow = closure["scoped_work"]
    return dict(identity=identity, width=w, stores=stores, memory=memory, cfg=flow["cfg"],
                peak=work["peak"], physical=physical, service=service, closure=closure,
                tree=None if tie else outline(module, flow),
                structured=flow["structured_control"], pressure=pressure, regions=regions,
                groups=groups, moves=moves, tail=tail)


def _distances(before, after, tie):
    _require(before.keys() == after.keys(), "reduction domains differ")
    removed = repeated = 0
    distant = [0, 0]
    for key, original in before.items():
        current = after[key]
        extra = len(original) - len(current)
        # When paths have unknown frequencies, credit only duplicate order-independent extrema.
        if extra:
            _, kind, magnitude, *_ = key
            _require(not tie and extra > 0 and ((magnitude and kind in ("arith.maxnumf", "arith.minnumf"))
                     or kind in ("arith.maxui", "arith.minui", "arith.maxsi", "arith.minsi")),
                     "unproved change in reduction multiplicity")
            removed += extra
        for (lhs, f), (rhs, g) in zip(sorted(original), sorted(current)):
            _require(f == g and len(lhs) == len(rhs) and all(y <= x for x, y in zip(lhs, rhs)),
                     "longer or changed reduction")
            if not tie:
                continue
            _require(f is not None, "unknown repetition")
            for x, y in zip(lhs, rhs):
                distant[0] += f * (x >= 16)
                distant[1] += f * (y >= 16)
                if f > 1 and x >= 16 and y < 4:
                    repeated += f
    return removed, repeated, distant


def compare(a, b, tie, *, admission=DEFAULT_ADMISSION):
    _require(all(a[k] == b[k] for k in ("width", "cfg", "structured", "memory", "stores")),
             "launch, flow or memory changed")
    _require(all(y <= x for x, y in zip(a["pressure"], b["pressure"])), "higher register pressure")
    left, right = a["regions"], b["regions"]
    _require(left.keys() == right.keys(), "region set changed")
    improved = []
    for region, orig in left.items():
        new = right[region]
        _require(orig[:3] == new[:3] and all(y <= x for x, y in zip(orig, new)), "regional work increased")
        for field in ("valu_ns_cu", "unclassified_scalar_wave_groups"):
            _require(b["physical"][region][field] <= a["physical"][region][field], "regional issue increased")
        # The local margin is distinct from the grid-weighted ratio.
        if new[3] and new[4] < orig[4] and admission.qualifies_speedup(orig[3] / new[3]):
            improved.append(region)
    removed, repeated, distant = _distances(a["groups"], b["groups"], tie)
    saved = a["moves"] - b["moves"]
    extra = b["moves"] - a["moves"]
    if tie:
        # A one-time exit permutation may replace repeated cross-row operations.
        _require(extra <= b["tail"] - a["tail"] and repeated > sum(extra.values())
                 and distant[0] > distant[1], "no repeated cross-row relief")
    else:
        _require(not extra and saved and removed and improved, "no structural dominance")
    return dict(removed=removed, distant=distant, repeated=repeated, extra_moves=sum(extra.values()),
                saved_moves=sum(saved.values()), improved_regions=improved,
                before=a["pressure"], after=b["pressure"])


def _peers(queue):
    if not queue:
        return []
    first = queue[0]
    if (not first.get("admitted") or first.get("blocked") or not valid_cost(first.get("conservative_speedup"))
            or not first.get("scenario_speedups") or not all(map(valid_cost, first["scenario_speedups"].values()))
            or first.get("matrix_axis_order") or first.get("symbolic_visit_prices")):
        return []
    return [q for q in queue[1:] if all(first.get(k) == q.get(k) for k in
            ("num_warps", "source", "conservative_speedup", "scenario_speedups"))
            and q["trial"] > 0 and q.get("admitted") and not q.get("blocked")
            and not q.get("matrix_axis_order") and not q.get("symbolic_visit_prices")]


def _unpriced(pool, report, options):
    from .dispatch import secondary_event_keys
    w = options.num_warps
    if (pool["admitted"] or tuple(pool["reference"]) != (w, 0) or report.get("backend_attempts")
            or secondary_event_keys(report) or report.get("wave_risk", {}).get("removed")):
        return []
    return [d for d in pool["decisions"] if d["num_warps"] == w and d["trial"] > 0
            and not d["blocked"] and not d["admitted"] and not d["comparable"]
            and d.get("rejection") == "missing-reference-cost" and not d.get("resource_rejections")]


def choose(report, options, grid, native, load, measure, first, alternatives, *, tie):
    if (not alternatives or options.arch != "gfx936" or options.warp_size != 64 or options.num_ctas != 1
            or report.get("wave_risk", {}).get("errors")
            or not (report.get("frozen_logical_lineage") or {}).get("layout_only")):
        return None
    details = report["wave_locality"] = dict(policy=POLICY, tie=tie, reference=candidate_key(first), checks=[])
    rows = {candidate_key(r): r for r in report["unified_rows"]}
    try:
        profile = physical_profile(options)
        head = rows[candidate_key(first)]
        _require(head["materialized_input_sha256"] == first["materialized_input_sha256"], "head changed")
        ref = _observe(head, options, grid, native, load, measure, profile, tie)
        _require(first.get("normal_projection_sha256", ref["identity"]["normal_sha256"]) ==
                 ref["identity"]["normal_sha256"], "head projection changed")
    except _UNAVAILABLE as exc:
        details["unavailable"] = str(exc)
        return None
    winners = []
    for alt in alternatives:
        key = candidate_key(alt)
        check = dict(key=key, accepted=False)
        details["checks"].append(check)
        try:
            row = rows[key]
            _require(row["materialized_input_sha256"] == alt["materialized_input_sha256"], "candidate changed")
            candidate = _observe(row, options, grid, native, load, measure, profile, tie)
            _require(alt.get("normal_projection_sha256", candidate["identity"]["normal_sha256"]) ==
                     candidate["identity"]["normal_sha256"], "peer projection changed")
            from .decision import active
            proof = compare(ref, candidate, tie, admission=DIRECTION_ADMISSION if active(report) else DEFAULT_ADMISSION)
            if not tie:
                proof["paired"] = paired_review(ref, candidate, options, grid, profile)
        except _UNAVAILABLE as exc:
            check["reason"] = str(exc)
            continue
        check.update(proof, accepted=True)
        gain = proof["repeated"] - proof["extra_moves"] if tie else proof["paired"]["nominal_floor"]
        winners.append((gain, proof["removed"], proof["saved_moves"], -key[1], candidate["identity"], alt))
    if not winners:
        return None
    *_, identity, winner = max(winners, key=lambda p: p[:4])
    details.update(winner=candidate_key(winner), baseline=ref["identity"], candidate=identity)
    return winner


def reorder(queue, report, options, grid, native, load, measure):
    """Run after the existing risk filter. Move at most one already-admitted peer to the head."""
    peers = _peers(queue)
    if not peers:
        return queue
    winner = choose(report, options, grid, native, load, measure, queue[0], peers, tie=True)
    if not winner:
        return queue
    binding = report["wave_locality"]["candidate"]
    choice = dict(winner, normal_projection_sha256=binding["normal_sha256"], locality_binding=binding)
    return [choice] + [item for item in queue if item is not winner]


def refine(pool, report, options, grid, native, load, measure):
    """Preserve old primary, risk, secondary, width and backend decisions. Price a single same-width proposal."""
    previous = choose(report, options, grid, native, load, measure, report["unified_baseline"],
                      _unpriced(pool, report, options), tie=False)
    if previous is None:
        return pool
    audit = report["wave_locality"]
    audit["previous"] = previous
    ref, arm = audit["baseline"], audit["candidate"]
    return admit_unpriced(pool, previous, ref, arm, POLICY)


def admit_unpriced(pool, previous, ref, arm, policy):
    """Bind an unpriced same-width replacement to the verified normal and descriptor."""
    choice = dict(num_warps=previous["num_warps"], trial=previous["trial"], source=policy, admitted=True,
                  comparable=True, blocked=False, rejection=None, evidence_sources=[*previous["evidence_sources"], policy],
                  materialized_input_sha256=previous["materialized_input_sha256"],
                  baseline_normal_sha256=ref["normal_sha256"], normal_projection_sha256=arm["normal_sha256"],
                  locality_binding=arm,
                  width_reference_abi=ref["normal_with_abi_sha256"], width_candidate_abi=arm["normal_with_abi_sha256"])
    order = [choice]
    return pool | dict(decisions=[choice if x is previous else x for x in pool["decisions"]], admitted=order,
                       uncovered=[k for k in pool["uncovered"] if tuple(k) != candidate_key(choice)],
                       admitted_sha256=digest(json.dumps([pool["reference_identity"], order],
                                                        sort_keys=True, allow_nan=False)))

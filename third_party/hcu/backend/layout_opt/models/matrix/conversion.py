"""Price software FP8 casts on verified ordinary matrix layouts."""
from dataclasses import dataclass
from itertools import product
import json
from math import ceil, fsum, isfinite, prod

from .. import scalar_pressure
from ..control.default_source_cost import (
    _normal_service, _supported_spill_modes, estimate_normal_arm, physical_regression, price_normal_regions,
)
from ..control.matrix_supply import compare_scalar_supply
from ..exchange.sync import observe_exact_sync
from ..exchange.transport_estimate import physical_profile
from .cost import _logical_memory_contract
from ...analysis.control_pairing import STAGE as NORMAL_GRAPH_STAGE
from ...core.identity import candidate_key, digest, ordinary_event_identity
from ...core.cost import DEFAULT_ADMISSION, DIRECTION_ADMISSION, RESOURCE_ENVELOPE_REGRESSION, can_refine_unpriced_resource_work
from ...core.profiles import UNIFIED_V2
from ...policy.authority import may_compare_normal_service
from ...policy.width_cost import POLICY as WIDTH, promote_variant

POLICY = "normal-software-matrix-cast-v1"
JOINT_POLICY = "normal-software-matrix-cast-pair-v1"
# Fp8E4M3FN_to_Fp16_oneValue in ElementwiseOpHCUToLLVM.cpp expands each
# lane to eight compare/select pairs, a NaN pair and six sign, exponent
# and mask operations. Model scenarios, not hardware instruction bounds.
CAST_ISSUES = (8 * 2, 8 * 2 + 2 + 6)
_UNAVAILABLE = (ValueError, KeyError, TypeError, AttributeError, RuntimeError, ArithmeticError, IndexError, OSError)


def _check(ok, why):
    if not ok:
        raise ValueError(why)


def _operand(matrix, width, wave, placement=None):
    """Count an invariant conversion exactly once, including physical copies."""
    dots, paths = matrix["dots"], matrix["operand_paths"]
    _check(matrix["available"] and matrix["complete"] and matrix["input_unchanged"]
           and dots and len(paths) == len(dots),
           "incomplete matrix paths")
    rows = []
    for dot, path in zip(dots, paths):
        cast, = (s for s in ("lhs", "rhs") if any(x["operation"] == "tt.fp_to_fp" for x in path[s]["chain"]))
        operations = [x["operation"] for x in path[cast]["chain"]]
        _check(operations.count("tt.fp_to_fp") == 1, "incomplete cast chain")
        prior = operations[:operations.index("tt.fp_to_fp")]
        if placement is not None:
            _check(prior and prior[-1] == "ttg.convert_layout", "missing relocated operand conversion")
            prior = prior[:-1]
        _check(all(op == "tt.trans" for op in prior), "cast and matrix element ownership differ")
        split = dot["matrix_warps_per_cta"]
        _check(len(split) == 2 and min(split) > 0, "incomplete two-axis split")
        copies = split[1 if cast == "lhs" else 0]
        elements = prod(dot[cast + "_shape"])
        groups = width * dot[cast + "_elements_per_lane"]
        _check(dot["available"] and dot["warps_per_cta"] == width == prod(split)
               and dot["service"].startswith("f16_f32_") and elements > 0 and copies > 0
               and groups * wave == copies * elements, "unbound cast multiplicity")
        if placement is not None:
            before, after = placement
            _check(type(before) is int and type(after) is int and before > after > 0
                   and width * before == groups and width * after * wave == elements,
                   "unbound relocated cast multiplicity")
            groups, copies = width * after, 1
        rows.append((cast, elements, copies, groups))
    _check(all(x == rows[0] for x in rows), "incompatible consumers of the cast")
    return rows[0]


def _fences(arm, proof):
    closure = arm["closure"]
    _check(proof["normal_sha256"] == arm["normal_sha256"]
           and proof["allocated_shared_bytes"] == arm["normal_shared_bytes"], "unbound shared memory")
    inserted = {x["site"] for x in proof["fences"] if x["inserted"]}
    explicit = [r for r in closure["operations"] if r["transport_kind"] == "explicit-local"]
    _check(all(x["dependency_group"] is not None and x["dependency_mode"] == "cta-write-before-read"
               for x in explicit), "incomplete explicit LDS pairs")
    # The shared transport tariff already covers the producer-to-consumer release.
    reads = {x["operation"] for x in explicit if x["read"]}
    _check(reads <= inserted, "unmatched cross-wave read")
    internal = sum(v["cta_barriers"] for v in closure["conversion_routes"] if v["requires_lds"])
    return len(inserted - reads), len(inserted) + internal


def _observe(row, options, grid, native, load, measure, profile, *, placement=None, joint=False):
    mod, desc = load(row)
    identity = ordinary_event_identity(mod, desc)
    w = row["num_warps"]
    arm = estimate_normal_arm(mod, row, options, grid, native, measure, profile)
    flow = arm["closure"]["scoped_work"]
    region, = arm["physical_regions"]
    _check(not flow["structured_control"] and not flow["cfg"] and not arm["scan_regions"]
           and arm["synchronous_local_only"] and list(arm["dot_regions"]) == [region],
           "requires complete straight-line normal work")
    _check(arm["normal_sha256"] == identity["normal_sha256"], "wrong normal module")
    matrix = json.loads(native.projected_mmac_replica_facts(mod, True, True) if joint else
                        native.projected_mmac_replica_facts(mod, True))
    _check(matrix["input_sha256"] == identity["normal_sha256"], "unbound matrix")
    site = _operand(matrix, w, profile["caps"]["wave_size"], placement)
    # Reuse across unrolled dots is proved by exactly one cast in the entire
    # normal program. The generic structural tariff must have charged one issue.
    service = _normal_service(native, mod, options.layout_execution_context,
                              options.layout_analytic_resource_fallback_profile, grid)
    _check(service["assumptions"].get("generic-issue:tt.fp_to_fp") == 1,
           "conversion changed or already priced")
    facts = json.loads(native.early_collective_supply_facts(mod))
    _check(all(s["operation"] == "tt.reduce" and not s["warp_axis_rank"] for s in facts["collective_sites"]),
           "unproved cross-wave reduction")
    memory = arm["normal_memory_accesses"]
    _check(memory and all(v["bound_available"] and v["kind"] in ("load", "store") for v in memory),
           "unbound memory or atomic")
    sync = _fences(arm, observe_exact_sync(mod, options, native, arm["closure"]))
    scalar = None
    if joint:
        try:
            context = options.layout_execution_context
            graph = json.loads(native.analyze_early_layout(mod, context, NORMAL_GRAPH_STAGE, 1))
            if graph.get("execution_context_sha256") != digest(context):
                graph = None
        except _UNAVAILABLE:
            graph = None
        try:
            scalar = scalar_pressure.observe(matrix, identity["normal_sha256"], w, graph)
        except _UNAVAILABLE as exc:
            scalar = dict(available=False, reason=str(exc))
    _check(ordinary_event_identity(mod, desc) == identity and mod.verify(), "mutated normal")
    stores = [{k: v for k, v in m.items() if k not in ("operation", "logical_operation")}
              for m in memory if m["kind"] == "store"]
    _check(stores, "missing writeback")
    return dict(arm=arm, identity=identity, operand=site, fences=sync, stores=stores,
                reductions=facts["collective_sites"], region=region, desc=desc,
                scalar_pressure=scalar,
                logical_memory=_logical_memory_contract(service) if joint else None)


def _matrix_contract(arm):
    dots = arm["closure"]["scoped_work"]["matrix"]["dots"]
    return [tuple(dot[k] for k in ("control_region", "service", "lhs_shape", "rhs_shape",
                                  "result_shape", "services_per_cta")) for dot in dots]


def _same_logical_memory(a, b):
    """Pair logical SSA and memory sites, retaining separate physical prices."""
    left, right = (arm.get("logical_memory") for arm in (a, b))
    if not left or not right or left[0] != right[0] or left[1].keys() != right[1].keys():
        return False
    for site, (contract, choices) in left[1].items():
        other, other_choices = right[1][site]
        if contract != other or contract[3] or choices.keys() != other_choices.keys():
            return False
    return True


def _joint_supply(a, b, profile):
    """Preserve ready matrix waves for both CTA groups and register estimates."""
    x, y = a["arm"], b["arm"]
    grid = x["grid_ctas"]
    units = profile["caps"]["compute_units"]
    _check(type(grid) is int and type(units) is int and grid > 0 and units > 0
           and y["grid_ctas"] == grid, "unbound matrix grid")
    groups = sorted({grid // min(units, grid), ceil(grid / units)})
    scenarios = {}
    for mode in ("capacity", "packed", "unpacked"):
        old, new = (arm["issue_residency"][mode] for arm in (x, y))
        _check(all(type(v) is int and 0 < v <= arm["resident_cta_limit"]
                   for v, arm in ((old, x), (new, y))), "invalid matrix register residency")
        supply = []
        for count in groups:
            for slots in range(1, min(count, max(old, new)) + 1):
                before, after = (min(slots, limit) * arm["register_pressure"]["active_matrix_waves"]
                                 for limit, arm in ((old, x), (new, y)))
                _check(0 < before <= after, "lost Normal matrix ready-wave supply")
                supply.append((count, slots, before, after))
        scenarios[mode] = dict(reference_cta_limit=old, candidate_cta_limit=new, ready_waves=supply)
    return scenarios


def _relative(a, b, profile, *, joint=False):
    output = ("region", "reductions", "desc") if joint else ("region", "stores", "reductions", "desc")
    _check(all(a[k] == b[k] for k in output), "different output contract")
    x, y = a["arm"], b["arm"]
    if joint:
        _check(x["width"] < y["width"] and _matrix_contract(x) == _matrix_contract(y), "logical matrix work changed")
        _check(_same_logical_memory(a, b), "unproved common logical memory work")
    else:
        _check(x["width"] == y["width"] and x["dot_regions"] == y["dot_regions"], "matrix work changed")
    _check(x["grid_ctas"] == y["grid_ctas"] and x["grid_ctas"] > 0, "grid changed")
    _check(a["operand"][:2] == b["operand"][:2] and a["operand"][2] > b["operand"][2],
           "no reduction of physical cast copies")
    _check(y["normal_shared_bytes"] <= x["normal_shared_bytes"]
           and not physical_regression(x, y, profile["partitions"]), "resource reserve")
    _check(joint or b["fences"][1] <= a["fences"][1], "new fences")
    old, new = [arm["register_pressure"] for arm in (x, y)]
    _check(all(n <= o for o, n in zip(old["peak_words_per_lane"], new["peak_words_per_lane"], strict=True))
           and new["maximum_accumulator_elements"] <= old["maximum_accumulator_elements"]
           and max(new["maximum_operand_elements"]) <= max(old["maximum_operand_elements"]), "register pressure grew")
    for region in x["physical_regions"]:
        p, q = x["physical_regions"][region], y["physical_regions"][region]
        _check((joint or q["global_wave_packets"] <= p["global_wave_packets"])
               and p["global_payload_bytes"] - p["duplicate_read_bytes"]
               == q["global_payload_bytes"] - q["duplicate_read_bytes"], "unique payload or memory issue changed")
    return _supported_spill_modes(x, y)


def _prices(data, profile, slots, modes):
    arm, region = data["arm"], data["region"]
    p = arm["physical_regions"][region]
    extra = data["operand"][3] * profile["caps"]["wave_size"] / profile["parameters"]["local_compute_rate"]
    reuses = data["fences"][0] * profile["parameters"]["barrier_latency"]
    reuses *= ceil(arm["grid_ctas"] / profile["caps"]["compute_units"])
    for count, memory, wait, spill in product(slots, ("nominal", "segment-upper", "masked-empty"),
                                                ("issue-ready", "operand-ready"), modes):
        bounds = []
        for cost in CAST_ISSUES:
            revised = dict(p, valu_ns_cu=p["valu_ns_cu"] + (cost - 1) * extra)
            priced = price_normal_regions(dict(arm, physical_regions={region: revised}), profile, count,
                                           memory, wait, spill_mode=spill)
            _check(list(priced) == [region], "uncovered operations")
            lo, hi = priced[region]
            _check(0 < lo <= hi and isfinite(hi), "invalid normal price")
            bounds.append((lo + reuses, hi + reuses))
        yield f"{count}/{memory}/{wait}/{spill}", bounds


def compare(a, b, profile, *, joint=False, admission=DEFAULT_ADMISSION):
    modes = _relative(a, b, profile, joint=joint)
    supply = _joint_supply(a, b, profile) if joint else {}
    if joint:
        new = b["arm"]["register_pressure"]
        if any(new["overflow_words_per_lane"]):
            _check(new["spill_price_available"] and all(new["spill_work"].get(k) == 0 for k in (
                "packed_unaccounted_pressure_words", "unpacked_unaccounted_pressure_words")),
                "unpriced register spill")
        prices = [], []
        for mode, review in supply.items():
            sizes = review["reference_cta_limit"], review["candidate_cta_limit"]
            slots = range(1, max(sizes) + 1)
            for arm, limit, target in zip((a, b), sizes, prices, strict=True):
                adjusted = arm | {"arm": arm["arm"] | {"resident_cta_limit": limit}}
                target.extend((f"{mode}/{key}", value) for key, value in _prices(adjusted, profile, slots, modes))
        x, y = map(dict, prices)
    else:
        slots = range(1, max(v["arm"]["resident_cta_limit"] for v in (a, b)) + 1)
        x, y = [dict(_prices(v, profile, slots, modes)) for v in (a, b)]
    _check(x and x.keys() == y.keys(), "missing shared scenarios")
    ratios = {k: [lo / hi for (lo, _), (_, hi) in zip(x[k], y[k], strict=True)] for k in x}
    if joint and any(contract[2] for contract, _ in a["logical_memory"][1].values()):
        # Mask membership is shared logically, but the participating physical
        # packets can differ. Include an independent mask/segment stress case.
        for key, low in x.items():
            if "/masked-empty/" in key:
                upper = y[key.replace("/masked-empty/", "/segment-upper/")]
                ratios[f"{key}/independent-mask"] = [
                    lo / hi for (lo, _), (_, hi) in zip(low, upper, strict=True)]
    lower = min(min(g) for g in ratios.values())
    # Price stress cannot supply the admission margin. Rank the base work by
    # the ratio of paired mean costs, never by an average of speedups.
    mean = min(fsum(v[0] for v in x[k]) / fsum(v[1] for v in y[k]) for k in x if k.endswith("/none"))
    _check(isfinite(mean) and isfinite(lower), "invalid paired service ratio")
    if not joint:
        _check(admission.qualifies_speedup(lower), "insufficient conditional margin")
    proof = dict(reference_copies=a["operand"][2], candidate_copies=b["operand"][2], minimum=lower, mean=mean,
                 reference_fences=a["fences"][1], candidate_fences=b["fences"][1], scenarios=ratios)
    if supply:
        proof["issue_residency"] = supply
    return proof


def _eligible(row):
    # A shared issue estimate against the original width can omit dot work.
    # Only supersede it for unpriced work at the selected width. Exclude
    # capacity losses and priced event evidence from this comparison.
    return (can_refine_unpriced_resource_work(row)
            and (not row.get("blocked") or (row.get("comparable")
                                           and row.get("rejection") == RESOURCE_ENVELOPE_REGRESSION)))


def refine(pool, queue, report, axes, options, grid, native, load, measure):
    """The original widening decision must already have survived risk review."""
    if not queue or queue[0].get("source") != WIDTH or queue[0]["trial"] or options.arch != "gfx936":
        return pool
    head = queue[0]
    w = head["num_warps"]
    if w <= options.num_warps or head.get("width_candidate_abi") is None:
        return pool
    peers = [v for v in pool["decisions"] if v["num_warps"] == w and candidate_key(v) in axes
             and not v.get("admitted") and _eligible(v)]
    if not peers:
        return pool
    audit = dict(policy=POLICY, head=[w, 0], checks=[], cast_issues=CAST_ISSUES)
    report["matrix_conversion"] = audit
    errors = (ValueError, KeyError, TypeError, AttributeError, RuntimeError, ArithmeticError, IndexError, OSError)
    try:
        profile = physical_profile(options)
        base = _observe(head, options, grid, native, load, measure, profile)
        _check(base["identity"]["normal_with_abi_sha256"] == head["width_candidate_abi"]
               and base["identity"]["normal_sha256"] == head.get("normal_projection_sha256"), "unbound width head")
    except errors as exc:
        audit["unavailable"] = str(exc)
        return pool
    from ...policy.decision import active
    admission = DIRECTION_ADMISSION if active(report) else DEFAULT_ADMISSION
    wins = []
    for old in peers:
        note = dict(key=candidate_key(old))
        audit["checks"].append(note)
        try:
            alt = _observe(old, options, grid, native, load, measure, profile)
            proof = compare(base, alt, profile, admission=admission)
        except errors as exc:
            note["rejected"] = str(exc)
            continue
        note.update(proof)
        wins.append((proof["mean"], proof["minimum"], -old["trial"], old, alt["identity"]))
    if not wins:
        return pool
    _, _, _, previous, binding = max(wins, key=lambda x: x[:3])
    audit.update(winner=candidate_key(previous), previous=previous, binding=binding, reference=base["identity"])
    return promote_variant(pool, head, previous, binding, POLICY,
                           service_minimum=next(v["minimum"] for v in audit["checks"]
                                                if v["key"] == candidate_key(previous)) if active(report) else None)


def _normal_binding(row, observation):
    identity = observation["identity"]
    _check(row.get("physical_input_sha256") == identity["normal_sha256"]
           and row.get("normal_ttgir_sha256") == identity["normal_with_abi_sha256"]
           and not row.get("ordinary_event_identity_conflict"), "unbound verified Normal pair")
    return identity


@dataclass(frozen=True)
class MatrixCastSuffix:
    module: object
    parent: dict
    binding: dict
    shared: int

    def bind(self, original, metadata):
        desc = metadata.get("tensordesc_meta")
        _check(original.verify() and ordinary_event_identity(original, desc) == self.parent,
               "changed ordinary cast parent or descriptor")
        _check(self.module.verify() and ordinary_event_identity(self.module, desc) == self.binding,
               "changed priced cast suffix")
        return self.module, self.binding

    def check_backend(self, stages, metadata):
        _check(metadata.get("shared") == self.shared, "matrix cast shared allocation changed during lowering")
        facts = scalar_pressure.assembly_registers(stages["amdgcn"][1])
        _check(facts["spill_free_metadata"], "matrix cast suffix has unproved spill-free lowering")


def _observe_suffix(row, prior, options, grid, native, load, measure, profile, duplicate):
    from ...transforms.cast_placement import compare as compare_placement

    original, desc = load(row)
    parent = ordinary_event_identity(original, desc)
    _check(parent == prior["identity"], "unbound matrix cast parent")
    private = duplicate(original)
    _check(private is not original and private.verify() and ordinary_event_identity(private, desc) == parent,
           "failed private matrix cast replay")
    counts = native.move_cast_before_replica(private)
    _check(len(counts) == 2 and all(type(n) is int for n in counts) and counts[0] > counts[1] > 0
           and prior["operand"][3] == counts[0] * row["num_warps"], "unproved cast multiplicity")
    binding = ordinary_event_identity(private, desc)
    _check(private.verify() and binding != parent and ordinary_event_identity(original, desc) == parent,
           "invalid matrix cast suffix or changed parent")
    # The new Normal module is outside the frozen pool. Measure its allocation
    # independently and bind the resulting quote to its own descriptor ABI.
    scoped = {k: v for k, v in row.items() if k != "physical_input_sha256"}
    after = _observe(scoped, options, grid, native, lambda _: (private, desc), measure, profile,
                     placement=tuple(counts), joint=True)
    _check(after["identity"] == binding, "matrix cast suffix changed during observation")
    local = compare_placement(prior, after, profile)
    post = MatrixCastSuffix(private, parent, binding, after["arm"]["normal_shared_bytes"])
    return after, post, dict(per_thread=counts, local=local)


def _staged(report, rows, events, pool, row, after, moved, proof, options, grid, native, load, measure, profile):
    """Separate width supply, same-width conversion, and cast placement.

    Keep the joint no-spill sensitivity in the audit. An unknown allocation is
    not a spill prediction. Only nominate a conditional direction if the priced
    pressure scenarios agree with both local edges and actual ready supply.
    """
    from ...policy.width_cost import compare as compare_width, widening_review

    width = row["num_warps"]
    parent = rows[width, 0]
    previous, = (d for d in pool["decisions"] if candidate_key(d) == (width, 0))
    _check(may_compare_normal_service(previous, events[width, 0], scope="matrix"), "closed width parent")
    audit = report["width_cost"]
    ref = audit["reference"]
    arm, = (v["inventory"] for v in audit["candidates"] if candidate_key(v) == (width, 0))
    for point, actual in ((ref, report["unified_baseline"]), (arm, parent)):
        _check(point["normal_sha256"] == actual["physical_input_sha256"]
               and point["normal_with_abi_sha256"] == actual["normal_ttgir_sha256"], "width binding")
    gain = compare_width(ref, arm, profile["partitions"])
    _check(gain and gain > 1 and widening_review(ref, arm)["raw_safe"], "uncovered width pressure")
    _check(all(v["reference_cta_limit"] <= v["candidate_cta_limit"] and v["ready_waves"]
               and all(b > a for _, _, a, b in v["ready_waves"]) for v in proof["issue_residency"].values()),
           "unproved ready waves")
    stressed = [min(v) for k, v in proof["scenarios"].items() if k.split("/")[4] != "none"]
    _check(stressed and min(stressed) > 1, "no corroborating pressure plan")
    anchor = _observe(parent, options, grid, native, load, measure, profile, joint=True)
    _normal_binding(parent, anchor)
    _check(_same_logical_memory(anchor, after), "different logical memory")
    local = compare(anchor, after, profile, admission=DIRECTION_ADMISSION)
    placed = compare(anchor, moved, profile, admission=DIRECTION_ADMISSION)
    return dict(parent=candidate_key(parent), binding=anchor["identity"], width_gain=gain,
                pressure_minimum=min(stressed), conversion=local, placed=placed)


def refine_joint(pool, report, axes, options, grid, native, load, measure, *, duplicate=None,
                 measure_private=None, suffixes=None, staged=None):
    """Compare frozen width-plus-cast candidates with the compiler default."""
    if (pool["admitted"] or options.arch != "gfx936" or report.get("layout_opt_policy") != UNIFIED_V2):
        return pool
    base = report.get("unified_baseline")
    lineage = report.get("frozen_logical_lineage") or {}
    if (not base or candidate_key(base) != (options.num_warps, 0)
            or tuple(pool["reference"]) != candidate_key(base)
            or lineage.get("layout_only") is not True or not report.get("fixed_program_sha256")
            or lineage.get("fixed_program_sha256") != report["fixed_program_sha256"]):
        return pool
    events = {candidate_key(row): row for row in report["unified_event_evidence"]}
    rows = {candidate_key(row): row for row in report["unified_rows"]}
    normal = {candidate_key(row): row for row in (report.get("default_source_cost") or {}).get("candidates", ())}
    peers = [d for d in pool["decisions"] if d["num_warps"] > options.num_warps and candidate_key(d) in axes
             and may_compare_normal_service(d, events.get(candidate_key(d)), scope="matrix")]
    if not peers:
        return pool
    audit = report["joint_matrix_conversion"] = dict(policy=JOINT_POLICY, reference=candidate_key(base),
                                                     checks=[], cast_issues=CAST_ISSUES)
    try:
        profile = physical_profile(options)
        before = _observe(base, options, grid, native, load, measure, profile, joint=True)
        reference = _normal_binding(base, before)
    except _UNAVAILABLE as exc:
        audit["unavailable"] = str(exc)
        return pool
    from ...policy.decision import active
    admission = DIRECTION_ADMISSION if active(report) else DEFAULT_ADMISSION
    may_move = (duplicate is not None and measure_private is not None and suffixes is not None
                and getattr(options, "layout_analytic_matrix_cast_placement", False)
                and not getattr(options, "layout_analytic_mmac_operand_placement", False)
                and callable(getattr(native, "move_cast_before_replica", None)))
    order = []
    for previous in peers:
        key = candidate_key(previous)
        note = dict(key=key)
        audit["checks"].append(note)
        try:
            row = rows[key]
            _check(previous["materialized_input_sha256"] == row["materialized_input_sha256"],
                   "unbound frozen layout variant")
            _check(not normal.get(key, {}).get("physical_guard"), "verified matrix physical guard")
            after = _observe(row, options, grid, native, load, measure, profile, joint=True)
            candidate = _normal_binding(row, after)
        except _UNAVAILABLE as exc:
            note["rejected"] = str(exc)
            continue
        proof, suffix = None, None
        note.update(binding=candidate, reference_binding=reference)
        note["scalar_register_supply"] = compare_scalar_supply(before, after, profile)
        try:
            ordinary = note["ordinary"] = compare(before, after, profile, joint=True)
            if admission.qualifies_speedup(ordinary["minimum"]):
                proof = ordinary
            else:
                note["ordinary_rejected"] = "insufficient conditional margin"
        except _UNAVAILABLE as exc:
            note["ordinary_rejected"] = str(exc)
        if may_move:
            try:
                moved, post, shift = _observe_suffix(row, after, options, grid, native, load, measure_private,
                                                     profile, duplicate)
                note["suffix"] = shift | dict(binding=post.binding)
                note["suffix"]["scalar_register_supply"] = compare_scalar_supply(before, moved, profile)
                moved_proof = note["suffix"]["joint"] = compare(before, moved, profile, joint=True)
                if not admission.qualifies_speedup(moved_proof["minimum"]):
                    note["suffix_rejected"] = "insufficient conditional margin"
                    if staged is not None and active(report) and proof is None:
                        try:
                            edge = _staged(report, rows, events, pool, row, after, moved, moved_proof,
                                           options, grid, native, load, measure, profile)
                            note["staged"] = edge
                            # Only the same-width edge ranks peer splits. No product of ratios.
                            staged[key] = ({"same-width-service": edge["conversion"]["mean"]}, post)
                        except _UNAVAILABLE as exc:
                            note["staged_rejected"] = str(exc)
                elif proof is None or moved_proof["minimum"] >= proof["minimum"]:
                    proof, suffix = moved_proof, post
            except _UNAVAILABLE as exc:
                note["suffix_rejected"] = str(exc)
        if proof is None:
            continue
        if suffix is not None:
            suffixes[key] = suffix
        note["selected"] = "cast-suffix" if suffix is not None else "ordinary"
        order.append(dict(num_warps=key[0], trial=key[1], source=JOINT_POLICY, admitted=True, comparable=True,
                          blocked=False, rejection=None, pressure_ratio=proof["minimum"],
                          comparison_kind="conditional-resource", whole_kernel_time=False,
                          evidence_sources=[*previous["evidence_sources"], JOINT_POLICY],
                          materialized_input_sha256=row["materialized_input_sha256"],
                          baseline_normal_sha256=reference["normal_sha256"],
                          normal_projection_sha256=candidate["normal_sha256"],
                          width_reference_abi=reference["normal_with_abi_sha256"],
                          width_candidate_abi=candidate["normal_with_abi_sha256"]))
        if active(report):
            order[-1].update(conditional_ratios={k: min(v) for k, v in proof["scenarios"].items()},
                             minimum_ratio=proof["minimum"])
        if suffix is not None:
            order[-1]["post_layout_binding"] = suffix.binding
    if not order:
        return pool
    order.sort(key=lambda row: (-row["pressure_ratio"], candidate_key(row)))
    by_key = {candidate_key(row): row for row in order}
    return pool | dict(decisions=[by_key.get(candidate_key(row), row) for row in pool["decisions"]],
                       admitted=order, uncovered=[k for k in pool["uncovered"] if tuple(k) not in by_key],
                       admitted_sha256=digest(json.dumps([pool["reference_identity"], order],
                                                        sort_keys=True, allow_nan=False)))

"""Separate scalar-eligible Normal SSA words from device register allocation."""

from collections import Counter
from math import isfinite
import re

from ..scheduling.issue_supply import round_up


_MODES = ("packed", "unpacked")
_SCALAR_ROOTS = {"arith.constant", "tt.get_program_id", "tt.get_num_programs"}
_UNIFORM_PURE = {
    "arith.addi", "arith.andi", "arith.cmpf", "arith.cmpi", "arith.divsi", "arith.divui",
    "arith.extsi", "arith.extui", "arith.index_cast", "arith.index_castui",
    "arith.maxsi", "arith.maxui", "arith.minsi", "arith.minui", "arith.muli",
    "arith.ori", "arith.remsi", "arith.remui", "arith.select", "arith.shli",
    "arith.shrsi", "arith.shrui", "arith.subi", "arith.trunci", "arith.xori",
    "tt.addptr", "tt.bitcast", "tt.int_to_ptr", "tt.ptr_to_int",
}
_SCALAR_KINDS = {"uniform-mask", "uniform-pointer", "uniform-value"}
_NOTE = ("sgpr_count", "vgpr_count", "sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size")
_LANE = ("v_writelane_b32", "v_readlane_b32", "v_readfirstlane_b32")


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid-register-evidence-count")
    return value


def _scalar_type(value):
    ty = value["type"]
    return (not value.get("shape") and
            (ty.startswith("!tt.ptr<") or re.fullmatch(r"(?:[if]\d+|bf16|index)", ty) is not None))


def _scalar_values(graph, sites):
    """Bind the graph to liveness through the complete named operator inventory."""
    values = {v["id"]: v for v in graph["values"]}
    nodes = graph["nodes"]
    if len(sites) != len(nodes) or len(values) != len(graph["values"]):
        raise ValueError("unpaired-scalar-ssa-inventory")
    function, = (op["id"] for op in nodes if op["operation"] == "tt.func")
    entry = next(b for b in graph["blocks"] if b["parent_operation"] == function)
    proven = {vid for vid in entry["arguments"] if _scalar_type(values[vid])}
    pairs = {}
    reverse = {}
    for node, site in zip(nodes, sites, strict=True):
        name = node["operation"]
        if node["id"] != site["operation"] or name != site["name"]:
            raise ValueError("unpaired-scalar-ssa-operation")
        for source, pressure in (("inputs", "reads"), ("outputs", "writes")):
            for vid, pid in zip(node[source], site[pressure], strict=True):
                if pairs.setdefault(pid, vid) != vid or reverse.setdefault(vid, pid) != pid:
                    raise ValueError("unpaired-scalar-ssa-value")
        inputs = node["inputs"]
        if ((name in _SCALAR_ROOTS and not inputs) or
                (name in _UNIFORM_PURE and inputs and all(vid in proven for vid in inputs))):
            proven.update(vid for vid in node["outputs"] if _scalar_type(values[vid]))
    return {pid: values[vid] for pid, vid in pairs.items()}, {reverse[vid] for vid in proven if vid in reverse}


def observe(facts, identity, width, graph=None):
    """Summarize concurrent SSA words, retaining one footprint per live alias."""
    raw = facts["encoded_register_pressure"]
    if (facts["input_sha256"] != identity or facts.get("input_unchanged") is not True
            or facts.get("complete") is not True or raw.get("schema") != "early-ssa-pressure-v1"
            or raw.get("available") is not True or raw.get("unknown_values") != []):
        raise ValueError("unbound-normal-scalar-pressure")
    sites = raw["allocation_sites"]
    if (raw.get("allocation_site_schema") != "normal-ssa-allocation-sites-v1"
            or [s["operation"] for s in sites] != [p["operation"] for p in raw["live_points"]]):
        raise ValueError("incomplete-normal-scalar-live-points")
    values, scalars = {}, set()
    graph_gap = None
    try:
        if (not graph or graph.get("available") is not True or graph.get("input_sha256") != identity
                or graph.get("passes_executed") != 0 or graph.get("read_only") is not True
                or graph.get("num_warps") != width):
            raise ValueError("missing-bound-normal-ssa-graph")
        values, scalars = _scalar_values(graph, sites)
    except (KeyError, TypeError, ValueError, StopIteration) as error:
        graph_gap = str(error)

    footprints = {}
    coverage = Counter()
    for value in raw["footprints"]:
        vid = value["value"]
        words = tuple(_integer(value[mode + "_words"]) for mode in _MODES)
        if vid in footprints or value.get("known") is not True or words[0] > words[1]:
            raise ValueError("invalid-normal-scalar-footprint")
        ty = values.get(vid, {})
        if value.get("descriptor_address_proxy"):
            kind = "descriptor-address-proxy"
        elif vid in scalars or value.get("uniform") is True:
            dtype = ty.get("element_type", ty.get("type"))
            kind = ("uniform-mask" if dtype == "i1" else
                    "uniform-pointer" if dtype and dtype.startswith("!tt.ptr<") else "uniform-value")
        elif ty.get("shape") or value.get("materialized_tensor"):
            kind = "vector-tensor"
        else:
            kind = "uniformity-unproved"
        coverage[kind] += 1
        footprints[vid] = (value["alias_group"], words, kind)

    points = []
    for point in raw["live_points"]:
        groups = {}
        for vid in point["live_values"]:
            alias, words, kind = footprints[vid]
            old_words, uniform = groups.get(alias, ((0, 0), True))
            widest = tuple(map(max, zip(old_words, words, strict=True)))
            groups[alias] = widest, uniform and kind in _SCALAR_KINDS
        scalar = sum(words[1] for words, uniform in groups.values() if uniform)
        residual = tuple(sum(words[i] for words, uniform in groups.values() if not uniform) for i in range(2))
        combined = tuple(sum(words[i] for words, _ in groups.values()) for i in range(2))
        if combined != tuple(point[mode + "_words"] for mode in _MODES):
            raise ValueError("normal-scalar-live-accounting-mismatch")
        points.append((point["operation"], scalar, residual, combined))
    if not points:
        raise ValueError("missing-normal-scalar-live-points")
    if any(max(point[3][i] for point in points) != raw[mode + "_peak_words_per_thread"]
           for i, mode in enumerate(_MODES)):
        raise ValueError("normal-scalar-peak-accounting-mismatch")
    return dict(available=True, normal_sha256=identity, width=_integer(width, 1), graph_gap=graph_gap,
                coverage=dict(coverage), points=points)


def _scenario(arm, caps, wave_limit):
    """Scalarize eligible groups, then put excess scalar words in VGPR lanes."""
    wave = _integer(caps["wave_size"], 1)
    scalar_per_wave = caps.get("sgpr_words_per_wave")
    scalar_pool = caps.get("sgpr_words_per_cu")
    scalar_granule = caps.get("sgpr_allocation_words_per_wave")
    if scalar_per_wave is None:
        if scalar_pool is not None or scalar_granule is not None:
            raise ValueError("incomplete-sgpr-residency-capacity")
    else:
        _integer(scalar_per_wave, 1)
        if scalar_pool is not None or scalar_granule is not None:
            _integer(scalar_pool, 1)
            _integer(scalar_granule, 1)

    points = arm["points"]
    vector_peak = tuple(max(p[2][i] for p in points) for i in range(2))
    combined_peak = tuple(max(p[3][i] for p in points) for i in range(2))
    peak = max(p[1] for p in points)
    result = dict(normal_sha256=arm["normal_sha256"], width=arm["width"], coverage=arm["coverage"],
                  graph_gap=arm["graph_gap"], live_points=len(points), scalar_eligible_peak_words_per_wave=peak,
                  scalar_peak_operations=[op for op, scalar, _, _ in points if scalar == peak][:8],
                  residual_vector_peak_words_per_lane=dict(zip(_MODES, vector_peak, strict=True)),
                  all_vector_peak_words_per_lane=dict(zip(_MODES, combined_peak, strict=True)),
                  overflow_lane_storage=None, resident_cta_limit=None)
    if scalar_per_wave is None:
        return result | dict(reason="missing-sgpr-capacity")

    # Lanes in one VGPR hold distinct spilled scalar words. Compute the
    # concurrent vector peak at each point before taking its maximum.
    def lane_storage(scalar):
        return round_up(max(0, scalar - scalar_per_wave), wave) // wave

    overflow = max(0, peak - scalar_per_wave)
    effective = tuple(
        max(residual[i] + lane_storage(scalar) for _, scalar, residual, _ in points)
        for i in range(2)
    )
    result["overflow_lane_storage"] = dict(scalar_words_per_wave=overflow, reserved_vgprs_per_lane=lane_storage(peak),
                                           vector_peak_words_per_lane=dict(zip(_MODES, effective, strict=True)))
    if scalar_pool is None:
        return result | dict(reason="missing-sgpr-residency-pool")
    width = arm["width"]
    scalar_alloc = width * round_up(min(peak, scalar_per_wave), scalar_granule)
    scalar_limit = scalar_pool // scalar_alloc if scalar_alloc else wave_limit
    vgpr_pool = _integer(caps["register_words_per_cu"], 1)
    vgpr_granule = _integer(caps["register_allocation_words_per_wave"], 1)
    vgpr_per_lane = _integer(caps["vgpr_words_per_lane"], 1)
    residents = {}
    for mode, words in zip(_MODES, effective, strict=True):
        # A hypothetical vector overflow has no spill plan or traffic price.
        vector_alloc = width * round_up(words * wave, vgpr_granule)
        residents[mode] = (min(wave_limit, scalar_limit, vgpr_pool // vector_alloc if vector_alloc else wave_limit)
                           if words <= vgpr_per_lane else None)
    return result | dict(resident_cta_limit=residents, reason=None)


def compare(reference, candidate, caps, resident_limits):
    """Pair allocation sensitivities for two bound layouts without pricing traffic."""
    result = dict(policy="normal-scalar-pressure-v1", decision_authority=False,
                  register_allocation_known=False, lane_issue_count_known=False, lane_exchange_quote_available=False)
    if not all(arm and arm.get("available") is True for arm in (reference, candidate)):
        return result | dict(available=False, reason="incomplete-normal-scalar-pair",
                             reference=(reference or {}).get("reason"), candidate=(candidate or {}).get("reason"))
    a, b = (_scenario(arm, caps, _integer(limit, 1)) for arm, limit in
            zip((reference, candidate), resident_limits, strict=True))
    old, new = a["overflow_lane_storage"], b["overflow_lane_storage"]
    difference = (None if old is None or new is None else
                  new["scalar_words_per_wave"] * b["width"] - old["scalar_words_per_wave"] * a["width"])
    return result | dict(available=True, reference=a, candidate=b,
                         candidate_minus_reference_scalar_overflow_words_per_cta=difference)


def lowered_registers(note, opcodes, *, explicit_scratch_opcodes):
    """Classify a code object's register facts and static instruction inventory."""
    fields = {key: _integer(note[key]) if key in note else None for key in _NOTE}
    lanes = {key: _integer(opcodes.get(key, 0)) for key in _LANE}
    scalar_spill = fields["sgpr_spill_count"]
    private = fields["private_segment_fixed_size"]
    vector_spill = fields["vgpr_spill_count"]
    scratch = _integer(explicit_scratch_opcodes)
    return dict(**fields, lane_opcodes=lanes, explicit_scratch_opcodes=scratch,
                spill_free_metadata=(scalar_spill, vector_spill, private) == (0, 0, 0),
                scalar_lane_spill_supported=bool(
                    scalar_spill and lanes["v_writelane_b32"] and lanes["v_readlane_b32"]
                    and vector_spill == 0 and private == 0 and scratch == 0),
                counts_are_static=True)


def assembly_registers(assembly):
    note = {}
    for field in _NOTE:
        values = re.findall(r"(?m)^\s*\." + field + r":\s*(\d+)\s*$", assembly)
        if len(values) == 1 and str(int(values[0])) == values[0]:
            note[field] = int(values[0])
    opcodes = Counter(re.findall(r"(?m)^\s*(v_(?:writelane|readlane|readfirstlane)_b32|"
                                 r"scratch_\w+)(?:_e(?:32|64))?\s", assembly))
    return lowered_registers(note, opcodes, explicit_scratch_opcodes=sum(
        n for name, n in opcodes.items() if name.startswith("scratch_")))


def compare_lane_service(reference, candidate, prices):
    """Pair separate issued-lane work envelopes for an externally proved visit domain.

    Inputs contain lower and upper per-CTA *issued* counts from the same
    normalized visit domain. Static ISA counts cannot populate these rows.
    Costs are standalone lane service only, without estimates for scratch,
    dependent readiness, or overlap with the existing whole-kernel quote.
    """
    if (reference.get("verified") is not True or candidate.get("verified") is not True
            or not reference.get("visit_domain") or reference["visit_domain"] != candidate.get("visit_domain")
            or not all(arm.get("normal_sha256") and arm.get("binding") and
                       arm.get("basis") == "proved-visit-lane-issues" for arm in (reference, candidate))):
        return dict(available=False, reason="missing-proved-lane-issue-visits", decision_authority=False)
    modes = ("v_writelane_b32", "v_readlane_b32")
    if not prices or any(name not in prices for name in modes):
        return dict(available=False, reason="missing-independent-lane-service-price", decision_authority=False)
    quotes = []
    for arm in (reference, candidate):
        bounds = [0.0, 0.0]
        for name in modes:
            low, high = arm["issued_per_cta"][name]
            price_low, price_high = prices[name]
            if (_integer(low) > _integer(high) or
                    not all(type(v) in (int, float) and isfinite(v) for v in (price_low, price_high))
                    or not 0 < price_low <= price_high):
                raise ValueError("invalid-independent-lane-service-bounds")
            bounds[0] += low * price_low
            bounds[1] += high * price_high
        quotes.append(bounds)
    a, b = quotes
    return dict(available=True, decision_authority=False, reference_ns=a, candidate_ns=b,
                saving_ns=[a[0] - b[1], a[1] - b[0]])

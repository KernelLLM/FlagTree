"""Early layout estimate with one default trip count for unresolved loops."""

from collections import defaultdict
from functools import lru_cache
import json
from math import prod
from pathlib import Path


UNKNOWN_LOOP_TRIPS = 10
MINIMUM_SPEEDUP = 1.05
PROFILE_NAME = "scoped-issue.json"


def region_weights(scope):
    counts = defaultdict(int)
    factors = {}
    for op in scope["structured_control"]:
        parent = op["region"]
        kind = op["kind"]
        ordinal = counts[parent]
        counts[parent] += 1
        stem = f"{parent}/{kind}.{ordinal}"
        if kind in ("scf.for", "scf.while"):
            factors[f"{stem}/0.0"] = op.get("exact_trips", UNKNOWN_LOOP_TRIPS)
        elif kind == "scf.if":
            known = op.get("exact_condition")
            factors[f"{stem}/0.0"] = .5 if known is None else int(known)
            factors[f"{stem}/1.0"] = .5 if known is None else int(not known)
    return factors


def wave_capacity(warps, grid, cus, resources):
    # Launch density and shared storage give a nominal issue opportunity.
    # Use one CTA if the early allocation is missing.
    ctas = max(1, grid // min(grid, cus))
    device_lds = resources.get("lds_current", {})
    if device_lds.get("available"):
        shared = device_lds["allocated_bytes"]
        if shared:
            ctas = min(ctas, 65536 // shared)
    else:
        ctas = 1
    return min(4, max(1, ctas) * warps)


def instruction_counts(matrix):
    dots = matrix.get("dots", ())
    if not matrix.get("complete") or not dots:
        return {}
    return {(d["control_region"], i): d["services_per_cta"] for i, d in enumerate(dots)}


def group_packets(closure, quotes):
    stages = defaultdict(lambda: defaultdict(list))
    for packet in closure["operations"]:
        if not packet["available"]:
            raise ValueError("unsupported LDS packet geometry")
        width = packet["vector_bits"] // 8
        side = "read" if packet["read"] else "write"
        bank = packet.get("logical_bank_rounds")
        interval = quotes.get((side, width, bank), quotes.get((side, width, 1)))
        if interval is None:
            raise ValueError("missing LDS packet price")
        region = packet["frequency"]["control_region"]
        identity = packet.get("dependency_group", (packet["operation"], side))
        stages[region][identity].append((packet, side, interval))
    return stages


def lds_region(stages, ready, anchors, ctas):
    total = 0.
    for group in stages.values():
        key = {"read": None, "write": None}
        for packet, side, _ in group:
            key[side] = [packet["vector_bits"] // 8, packet.get("logical_bank_rounds"),
                         packet["vector_groups"]]
        measured = []
        if len(group) == 2 and all(key.values()):
            packet = group[0][0]
            key.update(mode=packet.get("dependency_mode"), waves=packet["physical_waves"])
            measured = [a for a in anchors if a["key"] == key]
        if measured:
            nearest = min(measured, key=lambda a: abs(a["ctas"] - ctas))
            total += nearest["issue_ns"]
        else:
            total += sum(p["vector_groups"] * p["physical_waves"] * ns / ready
                         for p, _, ns in group)
    return total


def score(row, profile):
    closure = row.get("transport_closure")
    physical = row.get("projected", {}).get("physical")
    if not closure or not closure.get("available") or not physical:
        raise ValueError("missing early work projection")
    scope = closure["scoped_work"]
    matrix = instruction_counts(scope["matrix"])
    if not matrix:
        raise ValueError("unpriced matrix projection")
    resources = row["resource_contract"].get("resources", {})
    grid = prod(row["launch_grid"])
    cus = profile["compute_units"]
    ctas = grid / min(grid, cus)
    ready = wave_capacity(row["width"], grid, cus, resources)
    trips = region_weights(scope)
    packets = group_packets(closure, profile["lds"])
    work = physical["per_control_region_invocation"]
    matrix_by_region = defaultdict(float)
    dots_by_region = defaultdict(int)
    for (region, _), count in matrix.items():
        matrix_by_region[region] += count * profile["single_wave_mmac_ns"] / ready
        dots_by_region[region] += 1
    components = {}
    for region in sorted(work.keys() | packets.keys() | matrix_by_region.keys()):
        w = work.get(region, {})
        factor = prod(value for key, value in trips.items() if region == key or region.startswith(key + "/"))
        lds = lds_region(packets.get(region, {}), ready, profile["paired_lds"], ctas)
        valu = w.get("valu_ns_cu", 0.)
        matrix_time = matrix_by_region[region]
        sync = w.get("cta_barriers", 0.) * profile["barrier_ns"]
        shuffle = w.get("shuffle_wave_words", 0.) * profile["shuffle_wave_word_ns"]
        global_time = w.get("global_wave_packets", 0.) * profile["global_packet_ns"]
        components[region] = dict(trips=factor, lds_ns=lds, matrix_ns=matrix_time,
                                  dots=dots_by_region[region],
                                  reduction=any(w.get(key, 0) > 0 for key in (
                                      "reduce_register_combine_wave_groups",
                                      "reduce_intra_wave_combine_wave_groups",
                                      "reduce_cross_wave_combine_wave_groups",
                                  )),
                                  score_ns=max(valu + lds + matrix_time + sync + shuffle, global_time) * factor)
    return dict(score_ns=sum(v["score_ns"] for v in components.values()), ready=ready,
                matrix_instructions=sum(matrix.values()),
                cross_wave_reductions=sum(r.get("cross_wave_reduce_invocations", 0) for r in work.values()),
                regions=components)


def pick(reference, candidates, profile):
    baseline = score(reference, profile)
    results = []
    for candidate in candidates:
        key = (candidate["width"], candidate["trial"])
        try:
            work = score(candidate, profile)
            if (prod(reference["launch_grid"]) <= profile["compute_units"]
                    and work["ready"] < baseline["ready"]
                    and work["matrix_instructions"] >= baseline["matrix_instructions"]):
                results.append(dict(key=key, rejected="single-CTA matrix issue supply loss"))
                continue
            avoids_work = (work["matrix_instructions"] < baseline["matrix_instructions"]
                           or work["cross_wave_reductions"] < baseline["cross_wave_reductions"])
            if not avoids_work:
                # A single-dot iteration may hide operand LDS service behind
                # the preceding dot. Its issue savings alone cannot establish
                # a shorter steady state. A region with multiple dots and
                # a collective has additional intra-iteration wait points.
                # Compare local LDS service there at the same issue width.
                same_width = candidate["width"] == reference["width"]
                lds_savings_between_dots = any(
                    region["dots"] > 1 and region["reduction"] and region["trips"] > 0
                    and work["regions"].get(name, region)["lds_ns"] < region["lds_ns"]
                    for name, region in baseline["regions"].items()
                )
                if not same_width or not lds_savings_between_dots:
                    results.append(dict(key=key, rejected="no avoided matrix work, cross-wave reduction, or multi-dot LDS work"))
                    continue
            results.append(dict(key=key, **work))
        except (ValueError, KeyError) as error:
            results.append(dict(key=key, rejected=str(error)))
    faster = [r for r in results if 0 < r.get("score_ns", 0) < baseline["score_ns"] / MINIMUM_SPEEDUP]
    winner = min(faster, key=lambda r:(r["score_ns"], r["key"])) if faster else None
    return winner, dict(baseline=baseline, scores=results, unknown_loop_trips=UNKNOWN_LOOP_TRIPS)


def read_profile(path):
    data = json.loads(Path(path).read_bytes())
    data["lds"] = {(r["direction"], r["lane_bytes"], r["bank_rounds"]): r["issue_ns"] for r in data["lds"]}
    return data


@lru_cache(maxsize=1)
def bundled_profile():
    return read_profile(Path(__file__).with_name("layout_prices") / PROFILE_NAME)


def project(native, ordinary, projected, options, grid):
    closure = json.loads(native.project_layout_transport_closure(
        ordinary, options.arch, options.num_stages, options.matrix_instr_nonkdim,
        options.kpack, options.mmac_layout_force, options.layout_execution_context))
    physical = json.loads(native.projected_structural_service(
        projected, options.layout_execution_context, options.layout_analytic_resource_fallback_profile, grid))
    return dict(width=ordinary.get_int_attr("ttg.num-warps"), launch_grid=grid,
                transport_closure=closure.get("shared_transport"),
                resource_contract={"resources": closure.get("resources", {})},
                projected={"physical": physical.get("physical_wave_work")})


def try_frozen_pool(baseline, rows, options, grid, native, load):
    if options.arch != "gfx936" or not baseline.get("input_sha256"):
        return None, None
    try:
        seed = load(baseline, False)
        text = seed.str_nodebug()
        if not 1 <= text.count("tt.dot ") <= 4 or "scf.for " not in text:
            return None, None
        reference = project(native, seed, load(baseline, True), options, grid)
        reference["trial"] = baseline["trial"]
        alternatives, index = [], {}
        for row in rows:
            if row is baseline or not row.get("input_sha256"):
                continue
            if row.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
                continue
            key = row["num_warps"], row["trial"]
            if key == (baseline["num_warps"], baseline["trial"]):
                continue
            try:
                projected = project(native, load(row, False), load(row, True), options, grid)
            except (ValueError, RuntimeError, KeyError):
                continue
            alternatives.append(dict(projected, trial=key[1]))
            index[key] = row
        chosen, evidence = pick(reference, alternatives, bundled_profile())
        return (index[chosen["key"]] if chosen else None), evidence
    except (ValueError, RuntimeError, KeyError, OSError) as error:
        return None, {"rejected": str(error), "unknown_loop_trips": UNKNOWN_LOOP_TRIPS}

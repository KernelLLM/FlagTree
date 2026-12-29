"""Price per-visit work on the independently verified logical control tree."""

from collections import defaultdict
from functools import lru_cache
import json
from math import prod

from ...core.resources import price_path
from ...calibration.physical_tariffs import matrix_tariffs

from .shared_loop_cost import _tree_bounds, compare_visit_prices
from ...analysis.source_visits import (observe_source_visits, pair_visit_mappings, priced_transport_visits,
                                   project_complete_visits, project_visit_costs)
from pathlib import Path

from ...core.cost import valid_cost


SOURCE = "scoped-estimate-shared-visits"
MINIMUM_SPEEDUP = 1.05
PROFILE_NAME = "scoped-issue.json"
_SCOPED_SERVICE_REPLACEMENTS = {"unresolved branch multiplicity", "multi-block control multiplicity unresolved",
                                "matrix issue is outside this projection", "swizzled LDS conversion geometry unresolved"}


def region_weights(scope):
    """Exact absolute weights for callers with fixed control only."""
    counts = defaultdict(int)
    factors = {}
    for op in scope["structured_control"]:
        parent = op["region"]
        kind = op["kind"]
        ordinal = counts[parent]
        counts[parent] += 1
        stem = f"{parent}/{kind}.{ordinal}"
        if kind == "scf.for":
            count = op.get("exact_trips")
            if type(count) is not int or count < 0:
                raise ValueError("unknown loop has no absolute visit quote")
            factors[f"{stem}/0.0"] = count
        elif kind == "scf.if":
            taken = op.get("exact_condition")
            if type(taken) is not bool:
                raise ValueError("unknown branch has no absolute visit quote")
            factors[f"{stem}/0.0"], factors[f"{stem}/1.0"] = int(taken), int(not taken)
        else:
            raise ValueError("unsupported structured control has no absolute visit quote")
    return factors


def wave_capacity(warps, grid, cus, resources):
    # Launch density and shared storage give a nominal issue opportunity.
    # Use one CTA if the allocation is missing.
    ctas = max(1, grid // min(grid, cus))
    from ...core.physical import allocation_for_resources
    device_lds = allocation_for_resources(resources)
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
        group = packet.get("dependency_group")
        identity = (packet["operation"], side) if group is None else group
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


def score(row, profile, *, normal=None, residency="capacity"):
    closure = row.get("transport_closure")
    physical = row.get("projected", {}).get("physical")
    if not closure or not closure.get("available") or not physical:
        raise ValueError("missing early work projection")
    scope = closure["scoped_work"]
    matrix = instruction_counts(scope["matrix"])
    if not matrix:
        raise ValueError("unpriced matrix projection")
    unresolved = set(physical.get("unresolved", ()))
    unpriced = unresolved - _SCOPED_SERVICE_REPLACEMENTS
    if unpriced:
        raise ValueError("unpriced-early-physical-service:" + "|".join(sorted(unpriced)))
    resources = row["resource_contract"].get("resources", {})
    grid = prod(row["launch_grid"])
    cus = profile["compute_units"]
    ctas = grid / min(grid, cus)
    ready = wave_capacity(row["width"], grid, cus, resources)
    early_ready = ready
    if normal and normal.get("width") == row["width"]:
        resident = normal.get("issue_residency", {}).get(residency, normal.get("resident_cta_limit"))
        if type(resident) is int and resident > 0:
            ready = min(early_ready, resident * row["width"])
    if row.get("physical_input_sha256") and any(
            route.get("available") is not True or route.get("route") not in {"register-only-or-identity", "lds"}
            for route in closure["conversion_routes"]):
        raise ValueError("unpriced-normal-conversion-route")
    packets = group_packets(closure, profile["lds"])
    work = physical["per_control_region_invocation"]
    matrix_by_region = defaultdict(float)
    dots_by_region = defaultdict(int)
    counts_by_region = defaultdict(int)
    for (region, _), count in matrix.items():
        counts_by_region[region] += count
        if not row.get("physical_input_sha256"):
            matrix_by_region[region] += count * profile["single_wave_mmac_ns"] / ready
        dots_by_region[region] += 1
    if row.get("physical_input_sha256"):
        # No scalar fallback for an uncalibrated instruction. Bind each
        # service and its residency to this exact Normal input.
        from .matrix_supply import matrix_cost, matrix_geometry
        tariffs = matrix_tariffs({"matrix_ns": profile["single_wave_mmac_ns"]})
        geometry = matrix_geometry(scope["matrix"]["dots"], row["width"], tariffs)
        if (not normal or normal.get("normal_sha256") != row["physical_input_sha256"] or
                normal.get("matrix_geometry") != geometry):
            raise ValueError("unbound-normal-matrix-service")
        by_region = defaultdict(list)
        for item in geometry:
            by_region[item["region"]].append((item["template"], item["depth"], item["chains"], item["shape"][0]))
        for region, dots in by_region.items():
            matrix_by_region[region] = max(matrix_cost(dots, tariffs, row["width"], normal["partitions"],
                normal["balanced_ctas_per_cu"], normal["issue_residency"][residency], 0))
    components = {}
    for region in sorted(work.keys() | packets.keys() | matrix_by_region.keys()):
        w = work.get(region, {})
        lds = lds_region(packets.get(region, {}), ready, profile["paired_lds"], ctas)
        valu = w.get("valu_ns_cu", 0.)
        matrix_time = matrix_by_region[region]
        sync = w.get("cta_barriers", 0.) * profile["barrier_ns"]
        shuffle = w.get("shuffle_wave_words", 0.) * profile["shuffle_wave_word_ns"]
        global_time = w.get("global_wave_packets", 0.) * profile["global_packet_ns"]
        components[region] = dict(lds_ns=lds, matrix_ns=matrix_time,
                                  matrix_instructions=counts_by_region[region],
                                  cross_wave_reductions=w.get("cross_wave_reduce_invocations", 0),
                                  dots=dots_by_region[region],
                                  reduction=any(w.get(key, 0) > 0 for key in (
                                      "reduce_register_combine_wave_groups",
                                      "reduce_intra_wave_combine_wave_groups",
                                      "reduce_cross_wave_combine_wave_groups",
                                  )),
                                  per_visit_ns=max(valu + lds + matrix_time + sync + shuffle, global_time))
    return dict(ready=ready, early_ready=early_ready, regions=components,
                replaced_structural_unknowns=sorted(unresolved))


def _ordinary_cases(normal):
    """Keep every finite same-source serial quote for feasible CTA supply."""
    breakdown = normal.get("path_cost_breakdown", {})
    if not breakdown.get("available"):
        return ()
    scenarios = {}
    endpoints = {"nominal/serial-ready", "masked-empty/serial-ready",
                 "nominal/operand-ready", "masked-empty/operand-ready"}
    for quote in breakdown["quote_groups"]:
        whole = quote["paths"].get("whole")
        if not whole or not whole.get("total_ns"):
            continue
        totals = whole["total_ns"]
        reference, candidate = totals["reference"][0], totals["candidate"][1]
        if not (valid_cost(reference) and valid_cost(candidate)):
            continue
        for scenario in quote["scenarios"]:
            supply, _, endpoint = scenario.partition("/")
            if supply.startswith("slots-") and endpoint in endpoints:
                scenarios[f"ordinary/{scenario}"] = reference, candidate
    return tuple((name, reference, candidate) for name, (reference, candidate) in sorted(scenarios.items()))


def _unpriced_matrix_supply(reference, candidate, ordinary):
    """Detect a known increase in exposed matrix service with unpriced pressure."""
    if ordinary or candidate.get("first_block") != "projected-visit-price":
        return False
    old = reference.get("matrix_issue_per_partition") or {}
    new = candidate.get("matrix_issue_per_partition") or {}
    if not old or old.keys() != new.keys() or any(old[axis].keys() != new[axis].keys() for axis in old):
        return False
    changes = [new[axis][kind] - count for axis, kinds in old.items() for kind, count in kinds.items()]
    old_pressure = reference["register_pressure"]["overflow_words_per_lane"]
    new_pressure = candidate["register_pressure"]["overflow_words_per_lane"]
    return (min(changes) >= 0 and max(changes) > 0 and
            any(before < after for before, after in zip(old_pressure, new_pressure, strict=True)))


def _mapped_work(work, mapping):
    regions = work["regions"]
    return project_complete_visits(mapping, {key: (quote["per_visit_ns"],) * 2 for key, quote in regions.items()})


def _work_savings(tree, maps, first, second, fields, *, divisors=(1, 1)):
    arms = []
    for mapping, score, divisor in zip(maps, (first, second), divisors, strict=True):
        regions = {key: (sum(info[field] for field in fields) / divisor,) * 2
                   for key, info in score["regions"].items()}
        arms.append(project_visit_costs(mapping, regions))
    left, right = arms
    difference = {key: (left.get(key, (0., 0.))[0] - right.get(key, (0., 0.))[0],) * 2
                  for key in left.keys() | right.keys()}
    return _tree_bounds(tree, difference)[0]


def _ordered_early_lds_savings(tree, maps, first, second):
    observed = []
    for mapping, arm in zip(maps, (first, second), strict=True):
        regions = arm["regions"]
        qualified = {key: (row["lds_ns"],) * 2 for key, row in regions.items()
                     if row["dots"] > 1 and row["reduction"]}
        observed.append(project_visit_costs(mapping, qualified))
    before, after = observed
    common = before.keys() & after.keys()
    savings = {key: (before[key][0] - after[key][0],) * 2 for key in common}
    return _tree_bounds(tree, savings)[0].witness > 0


def pick(reference, candidates, profile, *, describe_prices=False, ordinary=None, minimum=MINIMUM_SPEEDUP):
    from ...core.cost import WaveCost, WaveCostComparison, compare_costs

    normal = ordinary or {}
    normal_reference = normal.get("reference") or {}
    normal_rows = {(row["num_warps"], row["trial"]): row for row in normal.get("candidates", ())}
    baseline = score(reference, profile, normal=normal_reference)
    results, prices, rejection, qualifying = [], {}, {}, []
    for candidate in candidates:
        key = candidate["width"], candidate["trial"]
        try:
            normal_candidate = normal_rows.get(key) or {}
            work = score(candidate, profile, normal=normal_candidate)
            endpoints = _ordinary_cases(normal_candidate)
            supply = normal_candidate.get("matrix_supply")
            if candidate.get("physical_input_sha256") and candidate["width"] < reference["width"]:
                work["matrix_supply"] = supply
                if not supply or not supply.get("compensated"):
                    rejection[key] = (supply or {}).get("reason", "missing-common-matrix-supply")
                    prices[key] = WaveCostComparison(False, False, rejection[key])
                    results.append(dict(key=key, **work, rejected=rejection[key]))
                    continue
            if _unpriced_matrix_supply(normal_reference, normal_candidate, endpoints):
                rejection[key] = "unpriced-normal-matrix-supply-and-pressure"
                prices[key] = WaveCostComparison(False, False, rejection[key])
                results.append(dict(key=key, **work, rejected=rejection[key]))
                continue
            maps = reference.get("visit_mapping"), candidate.get("visit_mapping")
            if reference.get("controls") and candidate.get("controls"):
                from ..exchange.sync import correlate_price_controls
                pair_visit_mappings(*maps)
                refined = correlate_price_controls(reference["controls"], candidate["controls"], maps)
                if refined is not None:
                    maps = tuple(dict(new, nonempty_regions=old["nonempty_regions"],
                                      shared_controls=old.get("shared_controls", []))
                                 for new, old in zip(refined[0], maps, strict=True))
                    work["matched_normal_controls"] = True
            left, right = (_mapped_work(arm, mapping) for arm, mapping in zip((baseline, work), maps, strict=True))
            paired = pair_visit_mappings(*maps) | {"operations": []}
            tree = paired["region_tree"]
            primary = "normal/shared-visits" if candidate.get("physical_input_sha256") else "early/shared-visits"
            estimates = {primary: (left, right)}
            if supply and supply.get("compensated"):
                # Vary joint supply, not prices. Preserve all entry, loop,
                # exit and sibling charges on each signed visit comparison.
                seen = set()
                for name in ("capacity", "packed", "unpacked"):
                    pair = (normal_reference["issue_residency"][name], normal_candidate["issue_residency"][name])
                    if pair not in seen and name != "capacity":
                        estimates["normal/" + name] = tuple(
                            _mapped_work(score(row, profile, normal=normal_arm, residency=name), mapping)
                            for row, normal_arm, mapping in zip((reference, candidate),
                                (normal_reference, normal_candidate), maps, strict=True))
                    seen.add(pair)
            price, supported = compare_visit_prices(paired, estimates, minimum)
            work.update(primary_scenario=primary, control_sha256=paired["control_sha256"], shared_visit_comparison=supported,
                        additional_physical_scenarios_ns=endpoints,
                        transport_module_sha256=candidate.get("transport_module_sha256"),
                        **({"physical_input_sha256": candidate["physical_input_sha256"]}
                           if candidate.get("physical_input_sha256") else {}),
                        shared_controls=[mapping.get("shared_controls", []) for mapping in maps])
            if (prod(reference["launch_grid"]) <= profile["compute_units"] and work["ready"] < baseline["ready"]
                    and _work_savings(tree, maps, baseline, work, ("matrix_instructions",),
                                      divisors=(baseline["ready"], work["ready"])).high <= 0):
                rejection[key] = "single-CTA matrix issue supply loss"
            elif (not any(_work_savings(tree, maps, baseline, work, (field,)).witness > 0
                          for field in ("matrix_instructions", "cross_wave_reductions"))
                  and not (candidate["width"] == reference["width"]
                           and _ordered_early_lds_savings(tree, maps, baseline, work))):
                price = WaveCostComparison(False, False,
                    "no avoided matrix work, cross-wave reduction, or multi-dot LDS work",
                    price.scenario_speedups, price.minimum_speedup)
            if endpoints:
                normal_price = compare_costs(WaveCost(PROFILE_NAME, tuple((n, before) for n, before, _ in endpoints)),
                                             WaveCost(PROFILE_NAME, tuple((n, after) for n, _, after in endpoints)),
                                             minimum_speedup=minimum)
                numbers = (*price.scenario_speedups, *normal_price.scenario_speedups)
                if price.qualifies:
                    price = WaveCostComparison(normal_price.qualifies, normal_price.qualifies, normal_price.reason,
                                               numbers, min(value for _, value in numbers) if numbers else None)
            prices[key] = price
            results.append(dict(key=key, **work, rejected=rejection.get(key) or price.reason))
            if price.qualifies and key not in rejection:
                mode = supported["scenarios"][primary]["gain_scope"]
                qualifying.append((mode != "fixed", -price.minimum_speedup, key, results[-1]))
        except (ValueError, KeyError, RuntimeError, TypeError, OverflowError) as error:
            prices[key] = WaveCostComparison(False, False, str(error))
            results.append(dict(key=key, rejected=str(error)))
    winner = min(qualifying, key=lambda item: item[:3], default=None)
    evidence = dict(baseline=baseline, scores=results, visit_policy="verified-source-visits",
                    transport_module_sha256=reference.get("transport_module_sha256"))
    chosen = winner[3] if winner else None
    return (chosen, evidence, prices, rejection) if describe_prices else (chosen, evidence)


def read_profile(path):
    data = json.loads(Path(path).read_bytes())
    data["lds"] = {(r["direction"], r["lane_bytes"], r["bank_rounds"]): r["issue_ns"] for r in data["lds"]}
    return data


@lru_cache(maxsize=1)
def bundled_profile():
    return read_profile(price_path(PROFILE_NAME))


def try_frozen_pool(baseline, rows, options, grid, native, load, *, ordinary=None, source=None, lineage=None):
    if options.arch != "gfx936" or not baseline.get("input_sha256"):
        return None, None
    if source is None or not lineage or lineage.get("layout_only") is not True:
        return None, None
    try:
        seed = load(baseline, False)
        text = seed.str_nodebug()
        structured = "scf.for " in text or "scf.if " in text
        if "tt.dot " not in text:
            from .local_difference import local_pool, memory_gap
            if not structured and "scf.while " not in text and not memory_gap(baseline.get("failure")):
                return None, None
            return local_pool(baseline, rows, options, grid, native, load, seed, source, lineage,
                              bundled_profile, SOURCE)
        if not structured:
            return None, None
        digest = lineage["source_sha256"]
        context = options.layout_execution_context
        visits = observe_source_visits(source, native, context, source_sha256=digest)

        def arm(row, unscored):
            stage = "normal" if row.get("physical_input_sha256") else "early"
            projected = priced_transport_visits(native, unscored, options, grid, visits,
                  arm_id=f"{stage}-W{row['num_warps']}/t{row['trial']}", row=row) | {"trial": row["trial"]}

            if stage == "normal":
                from .default_source_cost import matrix_controls
                projected["controls"] = matrix_controls(unscored, native, context, projected["visit_mapping"])
            return projected

        reference = arm(baseline, seed)
        alternatives, index, rejected_projection = [], {}, []
        for row in rows:
            if row is baseline or not row.get("input_sha256"):
                continue
            if row.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
                continue
            key = row["num_warps"], row["trial"]
            if key == (baseline["num_warps"], baseline["trial"]):
                continue
            try:
                projected = arm(row, load(row, False))
            except (ValueError, RuntimeError, KeyError, OSError, TypeError) as error:
                rejected_projection.append(dict(key=key, rejected=str(error)))
                continue
            alternatives.append(projected)
            index[key] = row
        from ...core.evidence import comparison_evidence

        chosen, evidence, prices, rejections = pick(reference, alternatives, bundled_profile(), describe_prices=True,
                                                    ordinary=ordinary,
                                                    minimum=1.0 if baseline.get("physical_input_sha256") else MINIMUM_SPEEDUP)
        evidence["unpriced_transport_projections"] = rejected_projection
        if reference.get("physical_input_sha256"):
            evidence["reference_physical_input_sha256"] = reference["physical_input_sha256"]
        by_key = {detail["key"]: detail for detail in evidence["scores"]}
        evidence["admission"] = [
            comparison_evidence(index[key], SOURCE, price, rejection=rejections.get(key),
                                symbolic_visit_prices=(by_key[key].get("shared_visit_comparison", {}).get("scenarios", {})
                                                        .get(by_key[key].get("primary_scenario"), {})
                                                        .get("gain_scope") == "all-active-visits"),
                                **({"physical_input_sha256": index[key]["physical_input_sha256"]}
                                   if index[key].get("physical_input_sha256") else {}))
            for key, price in prices.items()
        ]
        return (index[chosen["key"]] if chosen else None), evidence
    except (ValueError, RuntimeError, KeyError, OSError, AttributeError, TypeError) as error:
        return None, {"rejected": str(error), "visit_policy": "verified-source-visits"}

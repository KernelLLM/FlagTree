"""Static MMAC demand and supply on one pair of frozen Normal layouts.

The native ownership proof identifies duplicate output, A and B wave bits.
It does not prove which instructions survive lowering. Keep unpredicated
template work, unique work and hardware observations strictly separate.
"""
from math import ceil, fsum

from .. import scalar_pressure
from ...scheduling.issue_supply import round_up


def matrix_geometry(dots, width, tariffs=None):
    """Keep the logical contraction and per-wave K dependence of every dot."""
    from ..exchange.transport_estimate import _matrix_work

    result = []
    for dot in dots:
        services = (dot["service"],) if tariffs is None else tariffs
        shape, logical, template, depth = _matrix_work(dot, services)
        if dot["warps_per_cta"] != width:
            raise ValueError("normal-matrix-width-disagrees-with-launch")
        wave = dot["services_per_wave"]
        result.append(dict(region=dot["control_region"], shape=shape, logical=logical, template=template,
                           logical_waves=logical // wave, physical_waves=width, per_wave=wave,
                           chains=dot["independent_accumulators_per_wave"], depth=depth,
                           replica_execution_proved=(dot.get("replicated_wave_work") or {}).get(
                               "replica_execution_proved", False)))
    return result


def paired_matrix_regions(reference, candidate, mappings):
    """Pair logical contractions and visits, leaving physical tiling per arm."""
    if any(mappings[0].get(key) != mappings[1].get(key)
           for key in ("source_sha256", "context_sha256", "source_tree")):
        raise ValueError("different-matrix-source-visit-contract")
    visits = [_mapped_dots(arm, mapping, shared_matrix_regions=True) for arm, mapping in zip(
        (reference, candidate), mappings, strict=True)]
    if [row[:3] for row in visits[0]] != [row[:3] for row in visits[1]]:
        raise ValueError("different-logical-matrix-tiles-or-visits")
    pairs = {}
    for left, right in zip(reference["matrix_geometry"], candidate["matrix_geometry"], strict=True):
        regions = left["region"], right["region"]
        pairs.setdefault(regions, []).append((left, right))
    if any(len({regions[side] for regions in pairs}) != len(pairs) for side in (0, 1)):
        raise ValueError("different-normal-matrix-region-partition")
    return pairs


def issue_rounds(ctas, resident, waves, partitions):
    """Partition rounds on a busiest CU, including its incomplete last group."""
    if any(type(n) is not int or n <= 0 for n in (ctas, resident, waves, partitions)):
        raise ValueError("invalid-normal-matrix-supply")
    full, tail = divmod(ctas, resident)
    return full * ceil(resident * waves / partitions) + ceil(tail * waves / partitions)


def matrix_cost(dots, tariffs, width, partitions, ctas, resident, endpoint):
    """Amortized per-CTA issue and serial chain bounds. Never sum the bounds."""
    rounds = issue_rounds(ctas, resident, width, partitions)
    issue = fsum((count / width) * tariffs[kind][int(endpoint or chains == 1)]
                 for count, _, chains, kind in dots) * rounds / ctas
    ready = fsum(depth * tariffs[kind][2] for _, depth, _, kind in dots)
    return issue, ready


def register_limits(arm, caps):
    """Sensitivity only. An encoded live peak is not an allocated VGPR count."""
    pressure = arm["register_pressure"]
    limits = {"capacity": arm["resident_cta_limit"]}
    for name, peak in zip(("packed", "unpacked"), pressure["peak_words_per_lane"], strict=True):
        # Above the lane limit, extra pressure belongs to the separate spill
        # scenarios. Do not charge it again as unavailable registers.
        words = min(pressure["vgprs_per_lane"], peak)
        allocation = arm["width"] * round_up(words * caps["wave_size"],
                                             caps["register_allocation_words_per_wave"])
        limit = caps["register_words_per_cu"] // allocation if allocation else limits["capacity"]
        limits[name] = min(limit, limits["capacity"])
    return limits


def compare_scalar_supply(reference, candidate, profile):
    """Describe simultaneous SGPR and VGPR sensitivities beside matrix supply."""
    try:
        arms = reference.get("arm", {}), candidate.get("arm", {})
        observations = reference.get("scalar_pressure"), candidate.get("scalar_pressure")
        caps = dict(profile.get("caps", {}))
        if all(arm.get("register_pressure") for arm in arms):
            old, new = (arm["register_pressure"]["vgprs_per_lane"] for arm in arms)
            if old != new:
                raise ValueError("unpaired-vector-lane-capacity")
            caps.setdefault("vgpr_words_per_lane", old)
        result = scalar_pressure.compare(*observations, caps, [arm.get("resident_cta_limit", 1) for arm in arms])
        if not result["available"]:
            return result
        a, b = (result[role]["resident_cta_limit"] for role in ("reference", "candidate"))
        if a is not None and b is not None:
            grid = reference["arm"]["grid_ctas"]
            if grid != candidate["arm"]["grid_ctas"]:
                raise ValueError("unpaired-scalar-supply-grid")
            units = caps["compute_units"]
            groups = sorted({grid // min(units, grid), ceil(grid / units)})
            supply = {}
            for mode in a:
                if a[mode] is None or b[mode] is None:
                    supply[mode] = None
                    continue
                waves = [arm["register_pressure"]["active_matrix_waves"] for arm in arms]
                supply[mode] = [(count, slots, min(slots, a[mode]) * waves[0], min(slots, b[mode]) * waves[1])
                                for count in groups for slots in range(1, min(count, max(a[mode], b[mode])) + 1)]
            result["ready_wave_sensitivity"] = supply
        return result
    except (KeyError, TypeError, ValueError, ArithmeticError) as error:
        return dict(available=False, decision_authority=False, reason=str(error))


def _mapped_dots(arm, mapping, *, shared_matrix_regions=False):
    private = mapping.get("private_attachments")
    if not mapping.get("proved") or (private and not shared_matrix_regions):
        raise ValueError("unpaired-matrix-visits")
    shared = set()
    if private:
        todo = [mapping["source_tree"]]
        while todo:
            node = todo.pop()
            if node["kind"] in {"root", "sequence"}:
                shared.add(node["region_id"])
            todo.extend(node["children"])
    result = []
    for dot in arm["matrix_geometry"]:
        visits = tuple((v["token"], v["multiplier"]) for v in mapping["region_map"][dot["region"]])
        if not visits:
            raise ValueError("missing-matrix-visit")
        if private and any(token not in shared for token, _ in visits):
            raise ValueError("unpaired-matrix-visits")
        result.append((visits, dot["shape"], dot["logical"], dot["depth"], dot["logical_waves"]))
    return result


def compare_supply(reference, candidate, maps, profile):
    """Replace a width veto only for a proved reduction in redundant waves.

    Compare equal logical tiles at every common scheduler budget. Retain
    pressure, dependency and non-matrix regressions as independent risks.
    """
    arms = reference, candidate
    if candidate["width"] >= reference["width"] or not all(a.get("matrix_geometry") for a in arms):
        return None
    result = dict(policy="normal-matrix-demand-and-supply-v1", compensated=False,
                  hardware_spill_count_known=False, basis="unpredicated-normal-template")
    try:
        left, right = (_mapped_dots(arm, mapping) for arm, mapping in zip(arms, maps, strict=True))
        if left != right:
            return result | dict(reason="different-logical-tiles-or-visits")
        dots = tuple(zip(reference["matrix_geometry"], candidate["matrix_geometry"], strict=True))
        if any(a["per_wave"] != b["per_wave"] or a["template"] <= b["template"] for a, b in dots):
            return result | dict(reason="no-uniform-replica-reduction")
        old, new = (arm["register_pressure"] for arm in arms)
        if (new["maximum_accumulator_elements"] > old["maximum_accumulator_elements"] or
                any(y > x for x, y in zip(old["maximum_operand_elements"],
                                           new["maximum_operand_elements"], strict=True))):
            return result | dict(reason="larger-matrix-live-fragment")
        # Preserve a per-lane feasibility check independently of aggregate
        # resident pressure. An incomplete packed spill plan cannot be free.
        if any(any(p["overflow_words_per_lane"]) and (not p["spill_price_available"] or
               p["spill_work"].get("packed_unaccounted_pressure_words") != 0) for p in (old, new)):
            return result | dict(reason="uncovered-packed-live-pressure")
        peaks = [[arm["width"] * p for p in arm["register_pressure"]["peak_words_per_lane"]] for arm in arms]
        result.update(encoded_wave_words_per_cta=peaks)
        if any(y > x for x, y in zip(*peaks, strict=True)):
            return result | dict(reason="increased-aggregate-register-demand")
        if any(not arm["synchronous_local_only"] for arm in arms):
            return result | dict(reason="unpriced-cross-region-dependency")
        count = reference["balanced_ctas_per_cu"]
        if candidate["balanced_ctas_per_cu"] != count or reference["grid_ctas"] != candidate["grid_ctas"]:
            return result | dict(reason="unpaired-matrix-grid")
        limits = [register_limits(arm, profile["caps"]) for arm in arms]
        grid = reference["grid_ctas"]
        units = profile["caps"].get("compute_units")
        if units is not None and (units <= 0 or ceil(grid / units) != count):
            return result | dict(reason="inconsistent-matrix-grid")
        # Hardware profiles carry the CU count. Never infer authority over a
        # smaller grid group from a busiest-CU-only diagnostic.
        groups = {count} if units is None else {grid // min(grid, units), count}
        result.update(resident_scenarios=limits, ctas_per_cu=count, rounds={},
                      group_rounds={}, grid_ctas=grid, compute_units=units, partitions=profile["partitions"])
        # With one remaining CTA the logical-only lower estimate can tie.
        # Do not infer a speedup from a tie or use a larger assumed grid.
        reduced = False
        for group in sorted(groups):
            schedules = result["group_rounds"][str(group)] = {}
            for mode in limits[0]:
                ceilings = [entry[mode] for entry in limits]
                schedule = schedules[mode] = []
                for slots in range(1, min(group, max(ceilings)) + 1):
                    before, after = (issue_rounds(group, min(cap, slots), arm["width"], profile["partitions"])
                                     for cap, arm in zip(ceilings, arms, strict=True))
                    schedule.append((before, after))
                    if after > before:
                        return result | dict(reason="increased-matrix-issue-rounds")
                    reduced |= group == count and after < before
        result["rounds"] = result["group_rounds"][str(count)]
        if not reduced:
            return result | dict(reason="no-exposed-matrix-issue-saving")
        return result | dict(compensated=True, reason="same-logical-tiles-fewer-replica-rounds")
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        return result | dict(reason=str(error))

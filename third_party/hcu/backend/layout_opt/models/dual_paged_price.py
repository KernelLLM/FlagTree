"""Independent physical prices for a joint ordinary TTGIR paged transfer."""

import json
from statistics import median

from .memory.dual_paged_geometry import describe, digest
from ..calibration.dual_paged_price_data import INDEPENDENT_PRICE


POLICY = "ordinary_dual_paged_transfer_backing_cache_robust_v2"
SCENARIOS = {f"{profile}:{regime}" for profile in INDEPENDENT_PRICE["profiles"] for regime in INDEPENDENT_PRICE["regimes"]}
PRICE_SHA256 = digest(INDEPENDENT_PRICE)
THRESHOLD = 1.02


def resolve_extent(specification, grid):
    if isinstance(specification, list):
        axis, factor = specification
        return grid[axis]*factor
    return specification


def match_context(execution_context, *, options=None, layout_storage_context=None):
    try:
        binding = json.loads(execution_context)
        if binding["schema"] != "hcu-layout-execution-context-v1" or binding["origin"] != "jit.bound_args+grid":
            return None
        grid = binding["grid"]
        arguments = binding["arguments"]
        views = None if layout_storage_context is None else json.loads(layout_storage_context)
        for name, contract in INDEPENDENT_PRICE["contracts"].items():
            low, high = contract["grid_anchors"]
            if (not low <= grid[0] <= high or any(grid[axis] != extent for axis,extent in contract["fixed_grid_axes"].items())
                    or len(arguments) != len(contract["arguments"])):
                continue
            if options is not None and any(getattr(options, field) != value for field,value in contract["options"].items()):
                continue
            expected_views = []
            for index, (point, row) in enumerate(zip(contract["arguments"], arguments, strict=True)):
                if row["index"] != index or row["kind"] != point["kind"]:
                    break
                if point["kind"] == "integer":
                    if any(row[field] != point[field] for field in ("value", "bits", "unsigned")):
                        break
                    continue
                tensor = row["tensor"]
                shape = [resolve_extent(extent, grid) for extent in point["shape"]]
                if tensor["shape"] != shape or any(tensor[field] != point[field] for field in ("strides", "element_bytes")):
                    break
                expected_views.append(dict(index=index,group=point["same_storage_group"],offset_bytes=point["offset_bytes"],
                                           allocation_bytes=resolve_extent(point["storage_bytes"],grid)))
            else:
                if views is None or views == expected_views:
                    return name, grid[0], contract
    except (KeyError, IndexError, ValueError, TypeError):
        return None


def accepts_context(execution_context, options=None):
    """Cheap prerequisite for inspecting ordinary candidate TTGIR."""
    return match_context(execution_context, options=options) is not None


def price_region(entry, grid, anchors):
    low_anchor, high_anchor = anchors
    fraction = (grid-low_anchor)/(high_anchor-low_anchor)
    return {state: median(a+(b-a)*fraction for a,b in zip(low, high, strict=True))
            for state, (low, high) in entry["training_ns"].items()}


def quote_candidates(normal_by_candidate, default, execution_context, *, layout_storage_context="",
                     options=None, native=None, stage=None):
    """Observe full backing/cache contracts. Warm-only matches remain diagnostics."""
    if native is None or stage is None:
        from triton._C.libtriton import hcu
        from ..core.profiles import STAGE
        native = hcu if native is None else native
        stage = STAGE if stage is None else stage
    report = dict(model=dict(policy=POLICY, threshold=THRESHOLD, profiles=sorted(SCENARIOS)),
                  current=default, decision="retain-existing-choice", candidates=[])
    match = match_context(execution_context, options=options, layout_storage_context=layout_storage_context)
    if match is None:
        report["reason"] = "missing or unmatched relative storage views or launch binding"
        return report
    name, grid, contract = match
    report["model"].update(training_grids=contract["grid_anchors"], backing=name)
    entries = INDEPENDENT_PRICE["additional"][name]
    incomplete = INDEPENDENT_PRICE["prices"]
    for identity, module in normal_by_candidate:
        point = dict(identity=identity)
        report["candidates"].append(point)
        try:
            key = digest(describe(module, execution_context, native, stage))
        except (KeyError, ValueError, IndexError, TypeError, RuntimeError) as error:
            point["reason"] = str(error)
            continue
        point["key"] = key
        if key not in entries:
            if key in incomplete:
                point["observational_warm_ns"] = price_region(incomplete[key], grid, contract["grid_anchors"])
                point["reason"] = "independent physical match lacks this storage and cache regime"
            else:
                point["reason"] = "unpriced physical owner or dependency graph"
            continue
        price = entries[key]
        point.update(ns=price_region(price, grid, contract["grid_anchors"]), independent_plan_sha256=price["source_plan_sha256"])
    return report


def choose_dual_paged_price(normal_by_candidate, default, execution_context, *, layout_storage_context="",
                          options=None, native=None, stage=None):
    """Return a candidate only when a matched independent price beats the existing choice."""
    report = quote_candidates(normal_by_candidate, default, execution_context,
                              layout_storage_context=layout_storage_context, options=options,
                              native=native, stage=stage)
    if "reason" in report:
        return None, report
    entries = INDEPENDENT_PRICE["additional"][report["model"]["backing"]]
    priced = {point["identity"]: point for point in report["candidates"] if "ns" in point}
    if default not in priced:
        report["reason"] = "existing choice has no exact independent price"
        return None, report
    baseline = priced[default]
    report["baseline_ns"] = baseline["ns"]
    selected = None
    selected_gain = THRESHOLD
    for identity, point in priced.items():
        matched_states = baseline["ns"].keys() & point["ns"].keys()
        ratios = {state: baseline["ns"][state]/point["ns"][state] for state in sorted(matched_states)}
        point["conditioned_speedups"] = ratios
        point["worst_speedup"] = min(ratios.values(), default=None)
        price = entries[point["key"]]
        if matched_states != SCENARIOS or price["source_plan_sha256"] != baseline["independent_plan_sha256"]:
            point["decision"] = "joint profiles or cache regimes missing"
            continue
        if (price.get("validated_reference_key") != baseline["key"] or not price["independent_robust_gain"]):
            point["decision"] = "independent cross-regime comparison did not pass"
            continue
        if identity != default and point["worst_speedup"] > selected_gain:
            selected, selected_gain = identity, point["worst_speedup"]
    if selected is None:
        report["reason"] = "no matched independent comparison passed the existing choice"
    else:
        report.update(decision="independent-price", selected=selected, worst_speedup=selected_gain)
    return selected, report

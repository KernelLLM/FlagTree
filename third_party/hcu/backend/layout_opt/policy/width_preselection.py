"""Narrow Wave search only when ordinary layouts have a clear cross-width winner."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from math import isfinite
from time import perf_counter

from ..core.identity import fixed_program_identity, load_candidate
from ..config.analytic import price_inventory_mode
from ..core.profiles import UNIFIED_V2, unified_profile_set
from ..core.cost import MINIMUM_SPEEDUP
from .eligibility import audit_widths
from ..scheduling.evaluator import FrozenSeedProjection, UnifiedEvaluator, score_frozen_branch


def nominal_time(row, evaluator):
    primary = evaluator.profiles[0][1] if evaluator.profiles else None
    scenario = next((s for s in row["scenarios"] if s["profile_sha256"] == primary), None)
    if scenario is None:
        return None
    value = scenario["predicted_ns"]
    return value if value is not None and isfinite(value) and value > 0 else None


def choose_width(rows, widths, evaluator):
    """Use the same nominal time the production ranking uses."""
    timing = {}
    for row in rows:
        value = nominal_time(row, evaluator)
        if value is not None:
            timing[row["num_warps"]] = [value]
    receipt = dict(state="missing-comparable-t0", threshold=MINIMUM_SPEEDUP, predicted_ns=timing)
    if len(widths) < 2 or set(timing) != set(widths):
        return receipt
    best, second = sorted(widths, key=lambda width: (timing[width][0], width))[:2]
    gap = timing[second][0] / timing[best][0]
    state = "single-width" if gap >= MINIMUM_SPEEDUP else "below-margin"
    return receipt | dict(state=state, best=best, second=second, speedup=gap)


def preselect_widths(root, width_heads, options, backend, parse_module):
    from triton._C.libtriton import hcu
    from triton.runtime._layout_model_context import parse_context

    started = perf_counter()
    grid = parse_context(options.layout_execution_context)["grid"]
    primary, *compares = unified_profile_set(options.layout_analytic_profile, options.layout_analytic_comparison_profiles)
    options = replace(options, layout_analytic_profile=primary, layout_analytic_comparison_profiles=tuple(compares))
    root.mkdir()
    _, fixed_sha = fixed_program_identity((root.parent / "fixed.ttir").read_text(), options, grid)
    evaluator = UnifiedEvaluator(hcu, options, grid)
    # V2 always keeps every width until Normal TTGIR. Its physical reader
    # refuses prefix scores, so a speculative early schedule cannot prune
    # or seed anything. Preserve the verified projection for every width.
    defer = (getattr(evaluator, "policy", None) == UNIFIED_V2
             and getattr(options, "layout_analytic_deployment", None) == "unified"
             and len(width_heads) >= 2 and not price_inventory_mode())

    def score(width):
        head = width_heads[width]
        opts = replace(options, num_warps=width, layout_num_warps=())
        trace = root / f"warps-{width}"
        load = lambda path: parse_module(path, isolated=True)
        report = score_frozen_branch(
            hcu, load, [head], trace, opts, grid, fixed_sha,
            backend._layout_address_options(opts), defer_calendar=True)
        trial, = report["trials"]
        row = dict(num_warps=width, trial=0, input_sha256=trial.get("scored_input_sha256"),
                   materialized_input_sha256=trial["materialized_input_sha256"], scenarios=[])
        if row["input_sha256"] and not defer:
            row["scenarios"] = evaluator.evaluate(
                lambda: load_candidate(root, row, load, scored=True), row["input_sha256"])
        return row, FrozenSeedProjection(head[1], fixed_sha, trial, trace)

    default_width = options.num_warps
    default_row, default_projection = score(default_width)
    scored = {default_width: (default_row, default_projection)}
    alternates = [width for width in width_heads if width != default_width]
    paired = getattr(evaluator, "policy", None)
    if alternates and (paired or nominal_time(default_row, evaluator) is not None):
        with ThreadPoolExecutor(max_workers=min(3, len(alternates))) as workers:
            scored.update(zip(alternates, workers.map(score, alternates), strict=True))
    rows = [scored[width][0] for width in width_heads if width in scored]
    if defer:
        receipt = dict(state="deferred-to-normal", policy=paired, width_pool=list(width_heads),
                       counterfactual_calendar=False, elapsed_seconds=perf_counter() - started)
        return receipt, (), {width: projection for width, (_, projection) in scored.items()}
    receipt = choose_width(rows, width_heads, evaluator)
    if paired:
        receipt = audit_widths(receipt, rows, width_heads, policy=paired)
    skipped = [width for width in alternates if width not in scored]
    if skipped:
        receipt["skipped_alternate_widths"] = skipped
    if getattr(evaluator, "capacity_reuses", None):
        receipt["empty_capacity_schedule_reuse"] = sorted(evaluator.capacity_reuses)
    receipt["elapsed_seconds"] = perf_counter() - started
    return receipt, rows, {width: projection for width, (_, projection) in scored.items()}

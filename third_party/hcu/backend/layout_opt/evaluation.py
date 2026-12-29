"""Evaluate the frozen search pool before any backend attempt or metadata commit."""

from .context import SearchContext
from .core.cost import DEFAULT_ADMISSION, SECONDARY_ADMISSION
from .core.identity import candidate_key
from .core.physical import normal_policy
from .core.profiles import UNIFIED_POLICIES, UNIFIED_V2


def evaluate_pool(run: SearchContext, *, rank_only, secondary, defer_calendar, calendar_executor,
                  frozen_seed_scores, frozen_matrix_axes):
    from triton._C.libtriton import ir, hcu, passes
    from .scheduling.evaluator import (
        reprice_verified_event_winners, score_resource_fallback, score_search_pool,
    )
    from .policy.portfolio import collect_costs

    report, options, grid = run.report, run.options, run.grid
    root, parse_module, fixed_sha = run.root, run.parse_module, run.fixed_sha
    physical = (run.physical if (run.frozen_normal is not None and run.frozen_normal_identity is not None
                                 and normal_policy(options)) else None)
    if secondary is not None:
        report["wave_secondary"] = secondary
    report.update(score_search_pool(
        report["branches"], root, parse_module, options, grid, hcu, fixed_sha,
        deployment_only=defer_calendar,
        calendar_executor=calendar_executor,
        parse_calendar_module=lambda path: parse_module(path, isolated=True),
        frozen_seed_scores=frozen_seed_scores, physical=physical,
        admission=SECONDARY_ADMISSION if secondary is not None else DEFAULT_ADMISSION))

    if physical is not None:
        hcu = physical.analysis(hcu)
    elif run.frozen_normal is not None and run.frozen_normal_identity is not None:
        def stage_parallel_normal(row, normal):
            warps, trial = candidate_key(row)
            replay = root / f"event-normal-w{warps}-t{trial}.ttgir"
            replay.write_text(str(normal))
            return lambda: parse_module(replay, isolated=True)

        report.update(reprice_verified_event_winners(
            report, hcu, options, grid, lambda row: run.load_cost_input(row, True),
            run.describe_verified_event, run.load_verified_event,
            calendar_executor=calendar_executor,
            stage_parallel_normal=stage_parallel_normal))

    from .policy import decision
    if physical is not None:
        decision.begin(report)
    pool = collect_costs(
        report, options, grid, run.source, fixed_sha, hcu, ir, passes, run.backend_cls, run.metadata,
        run.branch_options, physical.read if physical else run.load_cost_input,
        physical.normal if physical else run.frozen_normal, frozen_matrix_axes,
        rank_only=rank_only, score_resources=score_resource_fallback,
        measure_physical=physical.measure if physical else None)

    policy = report.get("layout_opt_policy")
    if policy in UNIFIED_POLICIES:
        from .policy.collection import collect_registered
        pool = collect_registered(run, pool, hcu)
        if physical is not None:
            physical.verify()
        elif policy == UNIFIED_V2 and not rank_only and secondary is None:
            from .scheduling.ordinary_reference import reprice_ordinary_reference_pool

            pool = reprice_ordinary_reference_pool(run, pool, hcu)
        return decision.resolve(report, pool)
    return pool

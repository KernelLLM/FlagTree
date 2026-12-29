"""Ordered width fallback, then guarded same-width refinements."""

from dataclasses import replace

from .dispatch import FILTERED_ALL, WaveProposal
from ..core.identity import candidate_key


def refine_width_queue(cost_pool, report, options, grid, hcu, load_verified_event, measure_local, reviewed, *,
                       locality, frozen_normal, frozen_normal_identity, backend_cls, secondary,
                       frozen_local_reductions, frozen_conversion_axes, duplicate_normal=None,
                       measure_private_normal=None):
    if (frozen_normal is None or frozen_normal_identity is None or getattr(backend_cls, "instrumentation", None)):
        return (), None
    from . import decision
    from .width_cost import refine

    staged = {}

    def finish(pool):
        final = decision.finish(report, pool)
        if decision.active(report) and not final["admitted"]:
            from .supplement import collect
            offers = collect(report, final, staged)
            if offers:
                final = decision.resolve(report, final, supplements=offers)
        if not final["admitted"]:
            return (), None
        # Submit exactly the proved Normal layout to the existing risk
        # and sealing path. No suffix may inherit a weak comparison.
        report["unified_cost"] = final
        queue = reviewed(final)
        if staged:
            queue = [replace(WaveProposal.priced(row), post_layout=staged[candidate_key(row)][1])
                     if row.get("post_layout_binding") else row for row in queue]
        return decision.seal(report, queue), None if queue else FILTERED_ALL

    if (not getattr(options, "layout_analytic_width_cost", False)
            or not options.layout_analytic_resource_fallback_profile):
        # Already bound signed service evidence is independent of the
        # optional width model. Do not enable extra pricing to review it.
        return finish(cost_pool) if decision.active(report) and not cost_pool["admitted"] else ((), None)

    def approve(pool):
        if pool is not report.get("unified_cost"):
            return decision.resolve(report, pool)
        return pool

    refined = approve(refine(cost_pool, report, options, grid, hcu, load_verified_event, measure_local))
    conversion = (secondary is None and frozen_conversion_axes
                  and getattr(options, "layout_analytic_matrix_conversion", False))
    suffixes = {}
    if conversion and not refined["admitted"]:
        from ..models.matrix.conversion import refine_joint
        refined = refine_joint(refined, report, frozen_conversion_axes, options, grid, hcu,
                               load_verified_event, measure_local, duplicate=duplicate_normal,
                               measure_private=measure_private_normal, suffixes=suffixes, staged=staged)
        refined = approve(refined)
    if locality and not refined["admitted"]:
        from .lane_locality import refine as refine_local
        refined = approve(refine_local(refined, report, options, grid, hcu, load_verified_event, measure_local))
    if locality and not refined["admitted"] and (report.get("width_cost") or {}).get("reference"):
        from ..models.exchange.register_reduction import refine as refine_register
        refined = approve(refine_register(refined, report, options, grid, hcu, load_verified_event, measure_local))
    if not refined["admitted"]:
        return finish(refined)
    report["unified_cost"] = refined
    queue = reviewed(refined)
    if (queue and secondary is None and frozen_local_reductions
            and getattr(options, "layout_analytic_local_reduction", False)):
        from ..models.exchange.local_reduction import refine as refine_reduction
        priced = refine_reduction(refined, queue, report, frozen_local_reductions, options, grid, hcu,
                                  load_verified_event, measure_local)
        if priced is not refined:
            report["unified_cost"] = refined = approve(priced)
            queue = reviewed(refined)
    if queue and conversion:
        from ..models.matrix.conversion import refine as refine_cast
        priced = refine_cast(refined, queue, report, frozen_conversion_axes, options, grid, hcu,
                             load_verified_event, measure_local)
        if priced is not refined:
            report["unified_cost"] = refined = approve(priced)
            queue = reviewed(refined)
    if suffixes:
        queue = [replace(WaveProposal.priced(row), post_layout=suffixes[candidate_key(row)])
                 if candidate_key(row) in suffixes else row for row in queue]
    return decision.seal(report, queue), None if queue else FILTERED_ALL

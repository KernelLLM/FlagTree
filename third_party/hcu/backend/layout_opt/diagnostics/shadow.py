"""Opt-in static observations after Wave has finished selecting a layout."""

from ..core.identity import candidate_key
from ..scheduling.evaluator import score_resource_fallback


def observe(report, source, options, grid, native, fixed_sha, load, load_normal, measure_lds):
    """Fill gaps left by lazy dispatch, without extending any live admission list."""
    baseline = report.get("unified_baseline")
    result = dict(schema="hcu-wave-shadow-v1", used_for_selection=False, models={}, errors={})
    if baseline is None:
        return result | {"unavailable": "no-compiler-default"}
    rows = report["unified_rows"]
    lineage = report.get("frozen_logical_lineage")
    keys = {candidate_key(r) for r in rows} - {candidate_key(baseline)}
    models = result["models"]

    def collect(name, callback):
        try:
            evidence = callback()
            if evidence is not None:
                models[name] = evidence
        except (ValueError, KeyError, TypeError, RuntimeError, ArithmeticError, OSError, AttributeError) as error:
            result["errors"][name] = str(error)

    # The ordinary resource fallback only sees uncovered arms. Replay the
    # whole cohort on a common reference if a width or layout was skipped.
    evaluated = {candidate_key(r) for r in report.get("resource_fallback", {}).get("scores", ())}
    if options.layout_analytic_resource_fallback_profile and keys - evaluated:
        collect("resource_fallback", lambda: score_resource_fallback(
            report, options, grid, native, fixed_sha, lambda r: load(r, False), lambda r: load(r, True),
            candidate_keys=keys, source=source, lineage=lineage))

    if not keys or "tt.dot" not in source.str_nodebug() or load_normal is None:
        return result
    from ..models.control.default_source_cost import compare_frozen_pool
    from ..models.matrix.cost import try_frozen_pool as matrix_cost
    from ..models.control.scoped_estimate import try_frozen_pool as scoped_cost

    def incomplete(name, field):
        return bool(keys - {candidate_key(r) for r in report.get(name, {}).get(field, ())})

    if incomplete("default_source_cost", "candidates"):
        collect("default_source_cost", lambda: compare_frozen_pool(
            source, baseline, rows, options, grid, native, load_normal, measure_lds, lineage))
    if incomplete("matrix_region_cost", "candidates"):
        collect("matrix_region_cost", lambda: matrix_cost(
            baseline, rows, options, grid, native, load, load_normal, measure_lds))
    if incomplete("scoped_estimate", "admission"):
        normal = models.get("default_source_cost", report.get("default_source_cost"))
        collect("scoped_estimate", lambda: scoped_cost(
            baseline, rows, options, grid, native, load, ordinary=normal, source=source, lineage=lineage)[1])
    return result

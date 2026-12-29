"""Collect registered facts, paired calibrated quotes and local guards once per pool."""

from ..core.identity import candidate_key, digest
from ..core.profiles import STAGE
from ..models.calibrated import collect_prices
from ..models.control_visit_pairs import collect_visit_pairs
from ..models.execution_sources import collect_sources
from ..models.memory_obligations import collect_memory_obligations
from .guards import collect_guards
from .integration import integrate
from .portfolio import uncovered_rows


def _receipts(contributions, rows):
    return {name: [term.report(rows[term.key]) for term in terms] for name, terms in contributions.items()}


def _collect_visits(run, rows, baseline, native):
    """Pair only arms derived from a checked, layout-only common source."""
    origin = run.report.get("frozen_logical_lineage") or {}
    if (origin.get("layout_only") is not True or
            origin.get("policy") != "verified-ordinary-wave-layout-variants-v1" or
            origin.get("fixed_program_sha256") != run.fixed_sha or
            origin.get("context_sha256") != digest(run.options.layout_execution_context)):
        return [], dict(status="unavailable", reason="unverified common source or launch")
    return collect_visit_pairs(run.source, rows, baseline, run.options, run.grid, native,
                               lambda row: (run.physical.read(row) if "physical_input_sha256" in row else run.load_cost_input(row, True)),
                               source_sha256=origin.get("source_sha256"))


def collect_registered(run, pool, native):
    """Bind every observation to a member before allowing the policy to consume it."""
    report, options, grid = run.report, run.options, run.grid
    baseline, rows = report["unified_baseline"], report["unified_rows"]
    if not baseline or not pool["reference"]:
        report["registered_evidence"] = dict(status="no-frozen-reference")
        return pool
    by_key = {candidate_key(row): row for row in rows}

    physical = getattr(run, "physical", None)
    active = physical is not None and physical.active
    load = physical.read if active else run.load_cost_input
    read_normal = physical.normal if active else run.frozen_normal

    def normal(warps, trial):
        if run.frozen_normal is None:
            raise ValueError("normal pool unavailable")
        private = dict(run.metadata)
        module = read_normal(warps, trial, private, compiler_default=trial == 0)
        return module, private

    def ordinary(row):
        return load(row, False), run.branch_options[row["num_warps"]]

    # Dynamic receipts can remain useful for diagnostics even when aggregate
    # execution failed, or another route has already priced the candidate.
    execution, facts = collect_sources(rows, baseline, report, options, grid, native, run.root,
                                      normal, ordinary, load_scored=lambda row: load(row, True))
    execution["control_visit_pairs"], facts["control_visit_pairs"] = _collect_visits(run, rows, baseline, native)
    # No IR probes or address sweeps on the production path.
    execution["memory_obligations"], facts["memory_obligations"] = collect_memory_obligations(
        rows, baseline, report, options, grid)
    calibrated, prices = collect_prices(rows, baseline, options, grid, native, STAGE, normal)
    pending = uncovered_rows(report, pool)
    guards = {}
    if len(pending) > 1 and options.layout_analytic_r17_special_prices:
        guards = collect_guards(
            pending, options.num_warps, grid, options.layout_analytic_resource_fallback_profile,
            options.layout_analytic_r17_special_prices, lambda w, t: ordinary(by_key[w, t]), reference_trial=0)

    from .decision import active
    updated, outcome = integrate(pool, rows, execution, calibrated, guards, central=active(report))
    report["registered_evidence"] = dict(
        schema="hcu-registered-layout-evidence-v1", status="evaluated", reference=pool["reference"],
        candidate_count=len(rows), previous_admitted_sha256=pool["admitted_sha256"], execution=facts, prices=prices,
        contributions=_receipts({**execution, **calibrated}, by_key), guards=guards,
        target_timings_used=False, legacy_nominations_used=False, **outcome)
    report["unified_cost"] = updated
    return updated

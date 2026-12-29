"""Dispatch supplemental estimates only for the eligible part of the frozen pool."""

from ..core.cost import MINIMUM_SPEEDUP
from ..core.identity import candidate_key
from ..core.profiles import UNIFIED_V2
from ..registry import EXCHANGES, SUPPLEMENTS, nonlocal_conversion
from .admission import (
    add_default_source_evidence, freeze_unified_costs, may_refine_loop_exchange,
    may_refine_matrix_replica_transport, may_refine_shared_exchange, same_resource_bound_cutoff,
)


def uncovered_rows(report, pool):
    remaining = {tuple(key) for key in pool["uncovered"]}
    return [row for row in report["unified_rows"]
            if row is report["unified_baseline"] or candidate_key(row) in remaining]


def _missing_exchange_keys(report, resource, pool):
    """Find same-width Normal pairs without a resource transport comparison."""
    baseline = report["unified_baseline"]
    lineage = report.get("frozen_logical_lineage") or {}
    fixed = report.get("fixed_program_sha256")
    if (report.get("layout_opt_policy") != UNIFIED_V2 or not baseline or not fixed
            or lineage.get("layout_only") is not True or lineage.get("fixed_program_sha256") != fixed
            or resource.get("evidence", {}).get("reason") != "missing-compared-default"):
        return set()
    scores = {candidate_key(item): item for item in resource["scores"]}
    rows = {candidate_key(row): row for row in report["unified_rows"]}

    def allocation(key):
        row, score = rows[key], scores.get(key, {})
        capacity = score.get("normal_lds_capacity") or {}
        size = capacity.get("allocated_bytes")
        if (score.get("failure") == "incomplete-normal-transport-closure"
                and capacity.get("available") is True and type(size) is int and size >= 0
                and row.get("physical_input_sha256")
                and row["physical_input_sha256"] == capacity.get("normal_sha256") == score.get("physical_input_sha256")
                and row.get("normal_ttgir_sha256")
                and row["normal_ttgir_sha256"] == capacity.get("normal_with_abi_sha256")
                and not row.get("ordinary_event_identity_conflict")
                and score.get("materialized_input_sha256") == row["materialized_input_sha256"]):
            return size
        return None

    reference_bytes = allocation(candidate_key(baseline))
    if reference_bytes is None:
        return set()
    return {key for item in pool["decisions"] if (key := candidate_key(item))[0] == baseline["num_warps"]
            and item["source"] == "unified-event-calendar" and item.get("rejection") == "missing-reference-cost"
            and not any(item.get(field) for field in ("blocked", "admitted", "comparable"))
            and (size := allocation(key)) is not None and size <= reference_bytes}


def collect_costs(report, options, grid, source, fixed_sha, hcu, ir, passes, backend_cls, metadata,
                  branch_options, load_cost_input, frozen_normal, frozen_matrix_axes, *, rank_only, score_resources, measure_physical=None):
    """Preserve event precedence and refresh uncovered membership after each contribution."""
    baseline = report["unified_baseline"]
    resource = None
    additional_evidence = []
    matrix_evidence = ()
    collective_admission, replica_admission, axis_admission = [], (), ()
    cost_pool = freeze_unified_costs(report)

    def contribute(name, evidence):
        nonlocal cost_pool
        if evidence is not None:
            report[name] = evidence
            additional_evidence.append(evidence.get("admission", ()))
            cost_pool = freeze_unified_costs(report, resource, additional_evidence,
                                             matrix_evidence=matrix_evidence)

    def failures(row):
        return {row.get("failure") or ""} | {
            case.get("failure") or "" for case in row["scenarios"]
        }

    if options.layout_analytic_resource_fallback_profile and cost_pool["uncovered"]:
        from ..models.matrix.cost import measure_normal_shared_bytes, try_frozen_pool as estimate_matrix

        def load_matrix_normal(row):
            if frozen_normal is None:
                return None
            return frozen_normal(row["num_warps"], row["trial"], dict(metadata),
                                 compiler_default=row["trial"] == 0)

        def measure_matrix_lds(normal):
            if measure_physical is not None:
                return measure_physical(normal)
            if getattr(backend_cls, "instrumentation", None):
                return None
            return measure_normal_shared_bytes(normal, options.arch, ir, hcu, passes)

        rows = uncovered_rows(report, cost_pool)
        matrix = (estimate_matrix(baseline, rows, options, grid, hcu, load_cost_input, load_matrix_normal,
                                  measure_matrix_lds)
                  if not rank_only else None)
        if not rank_only and frozen_normal is not None and report.get("frozen_logical_lineage"):
            from ..models.control.default_source_cost import compare_frozen_pool as compare_source_cost

            source_cost = compare_source_cost(source, baseline, rows, options, grid, hcu, load_matrix_normal,
                                              measure_matrix_lds, report["frozen_logical_lineage"])
            if source_cost is not None:
                report["default_source_cost"] = source_cost
        if matrix is not None:
            report["matrix_region_cost"] = matrix
            matrix_evidence = tuple(matrix["admission"])
        resource = score_resources(
            report, options, grid, hcu, fixed_sha,
            lambda row: load_cost_input(row, False), lambda row: load_cost_input(row, True),
            candidate_keys={tuple(key) for key in cost_pool["uncovered"]}, source=source,
            lineage=report.get("frozen_logical_lineage"))
        report["resource_fallback"] = resource
        cost_pool = freeze_unified_costs(report, resource, matrix_evidence=matrix_evidence)
        for name, covers in SUPPLEMENTS:
            rows = uncovered_rows(report, cost_pool)
            if len(rows) <= 1:
                break
            reference_scope = any(covers(reason) for reason in failures(baseline))
            scoped_rows = [row for row in rows if row is baseline or reference_scope or
                           any(covers(reason) for reason in failures(row))]
            if len(scoped_rows) <= 1:
                continue
            if name == "transport_estimate":
                from ..models.exchange.transport_estimate import try_frozen_transport_pool as estimate
            else:
                from ..analysis.dynamic_work import try_frozen_pool as estimate
            scope = (dict(source=source, lineage=report.get("frozen_logical_lineage"))
                     if name == "transport_estimate" else {})
            _, evidence = estimate(baseline, scoped_rows, options, grid, hcu, load_cost_input, **scope)
            contribute(name, evidence)

        rows = uncovered_rows(report, cost_pool)
        if len(rows) > 1:
            from ..models.control.scoped_estimate import try_frozen_pool as estimate_scoped

            _, evidence = estimate_scoped(baseline, rows, options, grid, hcu, load_cost_input,
                                        ordinary=report.get("default_source_cost"), source=source,
                                        lineage=report.get("frozen_logical_lineage"))
            contribute("scoped_estimate", evidence)

        if options.layout_analytic_r17_special_prices:
            for name, loop_exchange in EXCHANGES:
                eligible = (may_refine_loop_exchange if loop_exchange else
                            lambda item: may_refine_shared_exchange(item, baseline["num_warps"]))
                exchange_keys = {candidate_key(item) for item in cost_pool["decisions"] if eligible(item)}
                if not exchange_keys:
                    continue
                from .collective_fallback import choose as compare_shared_exchange

                exchange_rows = [row for row in report["unified_rows"]
                                 if row is baseline or candidate_key(row) in exchange_keys]
                by_exchange_key = {candidate_key(row): row for row in exchange_rows}

                def load_exchange(warps, trial):
                    return load_cost_input(by_exchange_key[warps, trial], False), branch_options[warps]

                _, evidence = compare_shared_exchange(
                    exchange_rows, options.num_warps, grid, options.layout_analytic_resource_fallback_profile,
                    load_exchange, loop_exchange=loop_exchange, collect_admission=True,
                    minimum_speedup=report.get('unified_minimum_speedup', MINIMUM_SPEEDUP))
                report[name] = evidence
                collective_admission.extend(evidence.get("admission", ()))
            if collective_admission:
                cost_pool = freeze_unified_costs(report, resource, additional_evidence,
                                                matrix_evidence=matrix_evidence,
                                                collective_evidence=collective_admission)
            open_keys = _missing_exchange_keys(report, resource, cost_pool)
            if open_keys:
                from .collective_fallback import choose as compare_shared_exchange

                exchange_rows = [row for row in report["unified_rows"]
                                 if row is baseline or candidate_key(row) in open_keys]
                exchange_by_key = {candidate_key(row): row for row in exchange_rows}

                def load_open_exchange(warps, trial):
                    return load_cost_input(exchange_by_key[warps, trial], False), branch_options[warps]

                _, evidence = compare_shared_exchange(
                    exchange_rows, options.num_warps, grid, options.layout_analytic_resource_fallback_profile,
                    load_open_exchange, collect_admission=True, missing_normal_transport=True,
                    minimum_speedup=report.get("unified_minimum_speedup", MINIMUM_SPEEDUP))
                report["normal_collective_exchange_difference"] = evidence
                if evidence.get("admission"):
                    additional_evidence.append(evidence["admission"])
                    cost_pool = freeze_unified_costs(report, resource, additional_evidence,
                                                    matrix_evidence=matrix_evidence,
                                                    collective_evidence=collective_admission)

        if (matrix is not None and frozen_normal is not None
                and any(nonlocal_conversion(reason) for reason in failures(baseline))):
            replica_keys = {candidate_key(item) for item in cost_pool["decisions"]
                            if may_refine_matrix_replica_transport(item)}
            if replica_keys:
                from ..models.exchange.transport_estimate import try_matrix_replica_transport

                rows = [row for row in report["unified_rows"]
                        if row is baseline or candidate_key(row) in replica_keys]
                evidence = try_matrix_replica_transport(
                    baseline, rows, options, grid, hcu, load_cost_input, load_matrix_normal, measure_matrix_lds)
                report["matrix_replica_transport"] = evidence
                replica_admission = evidence["admission"]
                if replica_admission:
                    cost_pool = freeze_unified_costs(
                        report, resource, additional_evidence, matrix_evidence=matrix_evidence,
                        collective_evidence=collective_admission, replica_transport_evidence=replica_admission)

        if frozen_matrix_axes and frozen_normal is not None and baseline is not None:
            protected = {candidate_key(item) for item in report["unified_event_evidence"]
                         if item["comparable"] or item["blocked"]}
            axis_rows = [row for row in report["unified_rows"] if candidate_key(row) in frozen_matrix_axes
                         and candidate_key(row) not in protected and row["num_warps"] == baseline["num_warps"]]
            if axis_rows:
                from ..models.matrix.axis_cost import compare_pool

                evidence = compare_pool(baseline, axis_rows, options, grid, hcu,
                                        load_matrix_normal, measure_matrix_lds)
                report["matrix_axis_cost"] = evidence
                axis_admission = evidence["admission"]
                if axis_admission:
                    cost_pool = freeze_unified_costs(
                        report, resource, additional_evidence, matrix_evidence=matrix_evidence,
                        collective_evidence=collective_admission, replica_transport_evidence=replica_admission,
                        axis_evidence=axis_admission)

    if (baseline is not None and options.layout_analytic_r17_special_prices
            and options.layout_analytic_resource_fallback_profile):
        by_candidate = {candidate_key(row): row for row in report["unified_rows"]}
        sector_rows = [by_candidate[candidate_key(item)] for item in report["unified_event_evidence"]
                       if same_resource_bound_cutoff(baseline, by_candidate[candidate_key(item)], item)]
        if sector_rows:
            from .sector_search import choose as compare_sector, validate_prices
            eligible = {candidate_key(row) for row in sector_rows}
            # Same-width true seeds provide geometry witnesses. Their
            # event decisions remain independent of this reconsideration.
            seed_keys = {candidate_key(baseline)} | {(warps, 0) for warps, _ in eligible}
            sector_keys = eligible | (seed_keys & by_candidate.keys())

            def load_sector_cutoff(warps, trial):
                key = warps, trial
                if key not in sector_keys:
                    raise ValueError("sector review requested a non-frozen candidate")
                return load_cost_input(by_candidate[key], False), branch_options[warps]

            _, evidence = compare_sector(
                [by_candidate[key] for key in sorted(sector_keys)], options.num_warps, grid,
                options.layout_analytic_resource_fallback_profile,
                validate_prices(options.layout_analytic_r17_special_prices), load_sector_cutoff,
                require_buffer_mapping=True, issue_supply="single-wave",
                collect_admission=True, admission_keys=eligible)
            report["sector_after_event_cutoff"] = evidence
            if evidence["admission"]:
                cost_pool = freeze_unified_costs(
                    report, resource, additional_evidence, matrix_evidence=matrix_evidence,
                    collective_evidence=collective_admission, replica_transport_evidence=replica_admission,
                    axis_evidence=axis_admission, sector_evidence=evidence["admission"])

    if report.get("default_source_cost") is not None:
        cost_pool = add_default_source_evidence(cost_pool, report["default_source_cost"],
                                                  report["unified_event_evidence"], resource)
    report["unified_cost"] = cost_pool
    return cost_pool

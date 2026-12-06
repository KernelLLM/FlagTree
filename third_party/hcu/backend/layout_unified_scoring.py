"""One event-calendar objective for live search and frozen TTGIR replay."""

import hashlib
import json
import math
import os
from pathlib import Path

from .layout_analytic import (
    STAGE, absolute_score, digest, model_version_for, unified_profile_set,
)
from .layout_wave_supply import freeze_native_supply


UNIFIED_SCORE_PROJECTION_VERSION = "tle-select-encodings-before-rlc-v1"
MINIMUM_SPEEDUP = 1.10
CROSS_W_REVIEW_MARGIN = 0.02
UNVALIDATED_SCAN_SERVICES = "decomposed-scan-services-unvalidated"
DEFAULT_TASK_BUDGET = 1_000_000
MAX_UNIFIED_TASK_BUDGET = 1_500_000
TASK_BUDGET_ENV = "FLAGTREE_EARLY_ANALYTIC_UNIFIED_TASK_BUDGET"


def unified_task_budget(value=None):
    if value is None:
        value = os.environ.get(TASK_BUDGET_ENV, str(DEFAULT_TASK_BUDGET))
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not DEFAULT_TASK_BUDGET <= value <= MAX_UNIFIED_TASK_BUDGET:
        raise ValueError(f"unified task budget must be between {DEFAULT_TASK_BUDGET} and {MAX_UNIFIED_TASK_BUDGET}")
    return value


def exceeded_task_budget(report):
    failure = report.get("failure") or ""
    return ((failure.startswith("whole-kernel ") and failure.endswith(" task budget exceeded"))
            or failure == "distinct CTA graphs exceed whole-kernel semantic service task budget")


def same_scored_layout(native, projection, deployed):
    return (projection.str_nodebug() == deployed.str_nodebug()
            or native.same_scored_layout(projection, deployed))


def load_candidate(root, row, parse_module, *, scored):
    materialized = row["materialized_input_sha256"]
    fingerprint = row["input_sha256"] if scored else materialized
    stem = "scored-candidate" if fingerprint != materialized else "candidate"
    module = parse_module(Path(root) / f"warps-{row['num_warps']}" / f"{stem}-{row['trial']}.ttgir")
    if digest(module.str_nodebug()) != fingerprint:
        raise ValueError("unified replay TTGIR differs from frozen representation")
    return module


class UnifiedEvaluator:
    """Apply the same immutable profile table to every verified projection."""

    def __init__(self, native, options, grid):
        self.native = native
        self.context = options.layout_execution_context
        self.context_sha = digest(self.context)
        self.grid = grid
        self.assumptions = options.layout_analytic_allow_assumptions
        self.task_budget = unified_task_budget(getattr(options, "layout_analytic_unified_task_budget", None))
        payloads = unified_profile_set(options.layout_analytic_profile,
                                       options.layout_analytic_comparison_profiles)
        self.profiles = [(payload, digest(payload), model_version_for(payload)) for payload in payloads]
        profile = json.loads(payloads[0])
        hardware = profile.get("hardware_profile", {})
        cus = hardware.get("resources", {}).get("compute_units", {}).get("value", 0)
        self.partitions = profile.get("compute_partitioning", {}).get("count", 0)
        self.partition_saturated_single_cta = (hardware.get("target") == "gfx936" and
                                               options.arch == "gfx936" and hardware.get("wave_size") == 64 and
                                               self.partitions > 0 and 0 < math.prod(grid) <= cus)
        self.cache = {}

    def evaluate(self, module_loader, fingerprint, nominal=None, *, limits=()):
        module = None
        results = []
        for index, (payload, sha, version) in enumerate(self.profiles):
            limit = limits[index] if limits else 0.
            key = (fingerprint, sha)
            if key not in self.cache:
                native_nominal = nominal if index == 0 else None
                retry_task_limit = (native_nominal is not None and self.task_budget > DEFAULT_TASK_BUDGET
                                    and exceeded_task_budget(native_nominal))
                if native_nominal is not None and not retry_task_limit:
                    # The native search uses the default cap. Successful schedules are
                    # identical under a larger cap, which only lifts graph limits.
                    raw, applied_budget = native_nominal, DEFAULT_TASK_BUDGET
                else:
                    if module is None:
                        module = module_loader()
                    if digest(module.str_nodebug()) != fingerprint:
                        raise ValueError("unified scorer input identity mismatch")
                    applied_budget = self.task_budget
                    raw = json.loads(self.native.score_early_layout(
                        module, self.context, STAGE, payload, self.grid, self.assumptions,
                        task_budget=applied_budget, calendar_limit_ns=limit))
                result = dict(profile_sha256=sha, predicted_ns=None, task_budget=applied_budget,
                              failure=raw.get("failure"),
                              failure_event=raw.get("failure_event"),
                              deployment_ineligible_reason=raw.get("deployment_ineligible_reason"),
                              deployment_ineligible_reasons=raw.get("deployment_ineligible_reasons", []))
                if retry_task_limit:
                    result["original_task_limit_failure"] = native_nominal["failure"]
                if raw.get("score_available"):
                    if raw.get("input_sha256") != fingerprint:
                        raise ValueError("unified score identity mismatch")
                    result.update(predicted_ns=absolute_score(raw, sha, self.context_sha, version),
                                  service_tasks=raw.get("service_task_count"),
                                  critical_path_ns=raw.get("critical_path_lower_bound_ns"),
                                  resource_demand_ns=raw.get("resource_demand_lower_bound_ns"),
                                  coverage=raw.get("semantic_coverage"),
                                  shared_buffer_read=raw.get("shared_buffer_read"))
                if "calendar_demand_pruned" in raw:
                    # A cutoff-dependent failure is not an exact score.
                    result["calendar_demand_pruned"] = raw["calendar_demand_pruned"]
                    results.append(result)
                    continue
                self.cache[key] = result
            results.append(self.cache[key])
        return results


def collect_pool_price_keys(rows, load_module, evaluator):
    """Collect diagnostic prices after ranking, on the same verified projections."""
    cache = {}
    inventory = []
    for row in rows:
        fingerprint = row["input_sha256"]
        if fingerprint and fingerprint not in cache:
            module = load_module(row)
            if digest(module.str_nodebug()) != fingerprint:
                raise ValueError("price inventory input identity mismatch")
            scenarios = []
            for payload, sha, _ in evaluator.profiles:
                raw = json.loads(evaluator.native.score_early_layout(
                    module, evaluator.context, STAGE, payload, evaluator.grid,
                    evaluator.assumptions, task_budget=evaluator.task_budget, collect_price_keys=True))
                keys = raw.get("price_key_inventory")
                if keys is None or raw.get("score_available"):
                    raise ValueError("native price inventory receipt missing or contains a score")
                if (raw.get("profile_payload_sha256", sha) != sha
                        or raw.get("input_sha256", fingerprint) != fingerprint
                        or (keys["complete"] and raw.get("input_sha256") != fingerprint)):
                    raise ValueError("native price inventory identity mismatch")
                scenarios.append(dict(profile_sha256=sha, **keys))
            cache[fingerprint] = scenarios
        scenarios = cache.get(fingerprint)
        if scenarios is None:
            scenarios = [dict(profile_sha256=sha, complete=False, lookups=[], proof_failures=[
                {"reason": row.get("failure") or "scoring projection unavailable"}])
                for _, sha, _ in evaluator.profiles]
        inventory.append({key: row[key] for key in (
            "num_warps", "trial", "input_sha256", "materialized_input_sha256")} | {"scenarios": scenarios})
    return inventory


def uses_unvalidated_scan_services(score):
    return (score.get("deployment_ineligible_reason") == UNVALIDATED_SCAN_SERVICES
            or UNVALIDATED_SCAN_SERVICES in score.get("deployment_ineligible_reasons", ()))


def independent_service_speedup(reference, alternative):
    """Advantage supported by at least one priced critical or saturated service."""
    speedups = []
    for name in ("critical_path_ns", "resource_demand_ns"):
        before, after = reference.get(name), alternative.get(name)
        if before is not None and after is not None and before > 0:
            speedups.append(before / after if after > 0 else float("inf"))
    return max(speedups, default=1.0)


def calendar_service_conflict(reference, alternative):
    """Whether both independent bounds become worse in this scenario."""
    for name in ("critical_path_ns", "resource_demand_ns"):
        before, after = reference.get(name), alternative.get(name)
        if (before is None or after is None or not math.isfinite(before)
                or not math.isfinite(after) or not 0 < before < after
                or math.isclose(before, after, rel_tol=1e-9)):
            return False
    return True


def freeze_pool(rows, initial_warps, evaluator):
    """Freeze calendar order and admissible layouts before any backend lowering."""
    baseline = next((r for r in rows if (r["num_warps"], r["trial"]) == (initial_warps, 0)), None)
    scored = [row for row in rows if row["scenarios"] and all(
        case["predicted_ns"] is not None for case in row["scenarios"])]
    ranking = sorted(scored, key=lambda row: (
        row["scenarios"][0]["predicted_ns"], row is not baseline,
        row["materialized_input_sha256"], row["num_warps"], row["trial"]))
    qualified = []
    admission = []
    reason = "compiler-default-missing-comparable-score"
    if any(row is baseline for row in ranking):
        reason = "compiler-default-best-or-tied" if ranking[0] is baseline else "candidate-advantage-uncertain"
        for candidate in ranking:
            if candidate is baseline:
                break
            if (candidate["num_warps"] == initial_warps and
                    candidate["materialized_input_sha256"] == baseline["materialized_input_sha256"]):
                continue
            comparisons = list(zip(baseline["scenarios"], candidate["scenarios"], strict=True))
            if not all(before["predicted_ns"] > after["predicted_ns"] for before, after in comparisons):
                continue
            ratios = [before["predicted_ns"] / after["predicted_ns"] if after["predicted_ns"] else None
                      for before, after in comparisons]
            # When each CTA already has its own CU and the seed can address every
            # issue partition, extra waves cannot create launch parallelism.
            # Require an independently modeled service benefit to support calendar
            # gains attributed to changing the intra-CTA ready/queue order.
            check_services = (evaluator.partition_saturated_single_cta and
                              initial_warps >= evaluator.partitions and
                              candidate["num_warps"] > initial_warps)
            support = ([independent_service_speedup(before, after) for before, after in comparisons]
                       if check_services else [])
            denied = None
            # A complete calendar can still depend on a scan decomposition
            # whose services were priced but never validated for comparisons.
            if any(uses_unvalidated_scan_services(score) for pair in comparisons for score in pair):
                denied = UNVALIDATED_SCAN_SERVICES
            elif any(value is not None and value <= MINIMUM_SPEEDUP for value in ratios):
                denied = "candidate-advantage-below-minimum"
            elif any(calendar_service_conflict(before, after) for before, after in comparisons):
                denied = "calendar-advantage-conflicts-with-service-bounds"
            elif any(value <= MINIMUM_SPEEDUP for value in support):
                denied = "single-cta-service-advantage-below-minimum"
            if denied is not None:
                if reason != UNVALIDATED_SCAN_SERVICES and (
                        denied == UNVALIDATED_SCAN_SERVICES or reason not in {
                            "single-cta-service-advantage-below-minimum",
                            "calendar-advantage-conflicts-with-service-bounds"}):
                    reason = denied
            else:
                qualified.append(candidate)
            admission.append(dict(num_warps=candidate["num_warps"], trial=candidate["trial"],
                                  calendar_speedups=ratios, supported_service_speedups=[
                                      value if value != float("inf") else None for value in support],
                                  rejection=denied))
    order = [{k: row[k] for k in ("num_warps", "trial", "input_sha256", "materialized_input_sha256")}
             | {"predicted_ns": row["scenarios"][0]["predicted_ns"]} for row in ranking]
    return dict(unified_model="ttgir-event-calendar-v1", unified_rows=rows,
                unified_profiles=[sha for _, sha, _ in evaluator.profiles],
                unified_baseline=baseline, unified_proposal=qualified[0] if qualified else None,
                unified_admitted=qualified, unified_admission=admission,
                unified_decision="candidate-faster-in-all-model-scenarios" if qualified else reason,
                unified_minimum_speedup=MINIMUM_SPEEDUP,
                frozen_ranking=order,
                frozen_ranking_sha256=digest(json.dumps(order, sort_keys=True, allow_nan=False)))


def cross_w_review_pool(admitted):
    """Keep the event winner and admitted near ties at a different warp count."""
    if not admitted:
        return []
    first = admitted[0]
    limit = first["scenarios"][0]["predicted_ns"] * (1 + CROSS_W_REVIEW_MARGIN)
    challengers = [row for row in admitted[1:]
                   if row["num_warps"] != first["num_warps"]
                   and row["scenarios"][0]["predicted_ns"] <= limit]
    return [first, *challengers] if challengers else []


def score_resource_fallback(event_report, options, grid, native, fixed_sha, load_ordinary, load_projected,
                            *, review=()):
    """Replay the same materialized candidates with the R17 global work model."""
    payload = options.layout_analytic_resource_fallback_profile
    profile_sha = digest(payload)
    context_sha = digest(options.layout_execution_context)
    policy = "unified-resource-traffic-tie-issue"
    result = dict(policy=policy, profile_sha256=profile_sha, attempted=False, proposal=None,
                  decision="unified-comparison-available", scores=[], admitted=[],
                  minimum_speedup=MINIMUM_SPEEDUP)
    baseline = review[0] if review else event_report["unified_baseline"]
    if baseline is None:
        result["decision"] = "resource-missing-compiler-seed"
        return result
    ranking = event_report["frozen_ranking"]
    seed_id = (baseline["num_warps"], baseline["trial"])
    event_ids = {(row["num_warps"], row["trial"]) for row in ranking}
    if not review and seed_id in event_ids and any(
            row["materialized_input_sha256"] != baseline["materialized_input_sha256"] for row in ranking):
        return result

    result.update(attempted=True, trigger=("cross-w-near-tie" if review else
                                          "unscored-event-default" if seed_id not in event_ids else
                                          "no-distinct-event-comparison"))
    if review:
        result["minimum_speedup"] = 1 + CROSS_W_REVIEW_MARGIN
    profiles = json.loads(payload)
    scores = {}
    footprints = {}
    branches = []
    rows = review or event_report["unified_rows"]
    for row in rows:
        key = (row["num_warps"], row["trial"])
        fingerprint = row["materialized_input_sha256"]
        if row.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
            continue
        if fingerprint not in scores:
            try:
                module = load_ordinary(row)
                replay = json.loads(native.run_early_layout_search(
                    module, options.layout_execution_context, payload, grid, fixed_sha,
                    trials=1, candidates=1, beam_width=1, allow_profile_assumptions=True,
                    structural_beam_only=True))
                seed, = replay["trials"]
                if (replay["fixed_program_sha256"] != fixed_sha or replay["backend_lowering_calls"] != 0
                        or seed["trial"] != 0 or not seed["ir_legal"]
                        or seed["structural_input_sha256"] != fingerprint):
                    raise ValueError("resource replay changed frozen candidate identity")
                score = seed["structural_score"]
                if score.get("available"):
                    if (score.get("input_sha256") != fingerprint
                            or score.get("profile_payload_sha256") != profile_sha
                            or score.get("execution_context_sha256") != context_sha
                            or score.get("deployment_eligible") is not False):
                        raise ValueError("resource score differs from the frozen input or model")
                    footprints[fingerprint] = json.loads(native.early_wave_supply_resources(module))
                scores[fingerprint] = score
            except (ValueError, RuntimeError, KeyError) as error:
                scores[fingerprint] = dict(available=False, failure=str(error))
        score = scores[fingerprint]
        result["scores"].append(dict(num_warps=key[0], trial=key[1], materialized_input_sha256=fingerprint,
                                     service_demand_ns=score.get("service_demand_ns") if score["available"] else None,
                                     eight_trip_demand_ns=score.get("eight_trip_demand_ns") if score["available"] else None,
                                     failure=score.get("failure")))
        branches.append(dict(num_warps=key[0], report=dict(trials=[
            dict(trial=key[1], ir_legal=True, structural_score=score)])))
    result["seed_replays"] = len(scores)
    identities = {(row["num_warps"], row["trial"]): row["materialized_input_sha256"]
                  for row in result["scores"]}
    event_rows = {(row["num_warps"], row["trial"]): row for row in rows}
    projected_evidence = {}
    ordinary_conversion_sites = {}
    result["exchange_projections_inspected"] = 0

    def inspect(warps, trial):
        return footprints[identities[(warps, trial)]]

    def inspect_exchange(warps, trial):
        row = event_rows[warps, trial]
        fingerprint = row["input_sha256"]
        if fingerprint is None:
            raise ValueError("missing frozen collective exchange projection")
        if fingerprint not in projected_evidence:
            module = load_projected(row)
            if not module.verify() or module.get_int_attr("ttg.num-warps") != warps:
                raise ValueError("invalid frozen collective exchange projection")
            work = json.loads(native.projected_structural_service(
                module, options.layout_execution_context, payload, grid))
            resources = json.loads(native.early_wave_supply_resources(module))
            plan = json.loads(native.analyze_current_layout_collective_facts(
                module, options.layout_execution_context))
            facts = json.loads(native.early_collective_supply_facts(module))
            domains = [tuple(site[key] for key in ("operation", "axis", "axis_elements", "axis_groups"))
                       for site in facts["collective_sites"] if site["operation"] in ("tt.reduce", "tt.scan")]
            if (digest(module.str_nodebug()) != fingerprint or resources.get("input_sha256") != fingerprint
                    or work.get("profile_payload_sha256") != profile_sha
                    or work.get("execution_context_sha256") != context_sha):
                raise ValueError("collective exchange evidence differs from the frozen projection or model")
            projected_evidence[fingerprint] = dict(input_sha256=fingerprint, plan=plan, work=work,
                resources=dict(resources, num_warps=warps), collective_domains=domains,
                conversion_sites=facts["conversion_sites"])
            result["exchange_projections_inspected"] += 1
        return dict(projected_evidence[fingerprint],
                    load_ordinary_conversion_sites=lambda: inspect_ordinary_conversions(row))

    def inspect_ordinary_conversions(row):
        fingerprint = row["materialized_input_sha256"]
        if fingerprint not in ordinary_conversion_sites:
            module = load_ordinary(row)
            if digest(module.str_nodebug()) != fingerprint:
                raise ValueError("conversion evidence differs from the frozen materialization")
            ordinary_conversion_sites[fingerprint] = json.loads(
                native.early_collective_supply_facts(module))["conversion_sites"]
        return ordinary_conversion_sites[fingerprint]

    picks, evidence = freeze_native_supply(
        branches, seed_id[0], grid, profiles, inspect,
        shared_traffic=True, admit_physical_ties=True,
        minimum_nominal_speedup=1 + CROSS_W_REVIEW_MARGIN if review else MINIMUM_SPEEDUP,
        retain_admission=True, inspect_exchange=inspect_exchange, reference_trial=seed_id[1])
    choice = "traffic-tie-issue"
    proposal = picks[choice]
    result.update(proposal=proposal, admitted=evidence[choice].get("admitted", []),
                  evidence=evidence[choice],
                  decision="resource-candidate-qualified" if proposal else evidence[choice].get(
                      "reason", "resource-no-qualified-advantage"))
    return result


def review_cross_w(event_report, options, grid, native, fixed_sha, load_ordinary, load_projected):
    """Revisit only event-admitted near ties, using the event winner as reference."""
    admitted = event_report["unified_admitted"]
    rows = cross_w_review_pool(admitted)
    if not rows or not options.layout_analytic_resource_fallback_profile:
        return None, None
    reference = rows[0]
    by_key = {(row["num_warps"], row["trial"]): row for row in rows}
    evidence = dict(margin=CROSS_W_REVIEW_MARGIN, reference=reference["materialized_input_sha256"],
                    candidates=[(r["num_warps"], r["trial"], r["materialized_input_sha256"]) for r in rows],
                    decision="event-order-retained")
    try:
        resource = score_resource_fallback(event_report, options, grid, native, fixed_sha,
                                           load_ordinary, load_projected, review=rows)
        evidence["resource"] = resource
        for candidate in resource["admitted"]:
            row = by_key[candidate["num_warps"], candidate["trial"]]
            projection = candidate.get("candidate_projection_sha256")
            if (projection is not None and (projection != row["input_sha256"] or
                    candidate.get("baseline_projection_sha256") != reference["input_sha256"])):
                continue
            evidence["decision"] = "cross-w-resource"
            return row, evidence

        from .layout_r17_mechanisms import choose, compare_read_windows

        if options.layout_analytic_read_window_review_profiles:
            selected, detail = compare_read_windows(rows, options.layout_analytic_read_window_review_profiles,
                                                    options, grid, native, load_projected)
            evidence["buffer_read_window"] = detail
            if selected is not None:
                evidence["decision"] = "cross-w-buffer-read-window"
                return selected, evidence

        if options.layout_analytic_r17_special_prices:
            def load(warps, trial):
                from dataclasses import replace
                return load_ordinary(by_key[warps, trial]), replace(options, num_warps=warps)

            selected, detail = choose(rows, reference["num_warps"], grid,
                                      options.layout_analytic_resource_fallback_profile,
                                      options.layout_analytic_r17_special_prices, load,
                                      reference_trial=reference["trial"])
            evidence["mechanisms"] = detail
            if selected is not None:
                evidence["decision"] = "cross-w-" + detail["decision"]
                return selected, evidence
    except (ValueError, RuntimeError, KeyError) as error:
        evidence["failure"] = str(error)
    return None, evidence


def score_frozen_branch(native, parse_module, candidates, trace, options, grid, fixed_sha, address_options,
                        *, defer_calendar=False):
    """Project the sealed physical candidates one at a time with the unified native ABI."""
    trace.mkdir()
    projection = dict(address_options)
    if defer_calendar:
        projection["unified_projection_only"] = True
    if options.layout_analytic_thread_locality:
        projection["project_thread_locality"] = True
    trials = []
    for index, (path, expected_sha) in enumerate(candidates):
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected_sha:
            raise ValueError("frozen raw TTGIR does not match its manifest")
        raw_path = trace / f"candidate-{index}.ttgir"
        raw_path.write_bytes(contents)
        module = parse_module(raw_path)
        if not module.verify() or module.get_int_attr("ttg.num-warps") != options.num_warps:
            raise ValueError("frozen raw TTGIR has an invalid width or module")
        canonical_sha = digest(module.str_nodebug())
        work = trace / f"projection-{index}"
        work.mkdir()
        result = json.loads(native.run_early_layout_search(
            module, options.layout_execution_context, options.layout_analytic_profile, grid, fixed_sha,
            trials=1, candidates=1, beam_width=1, allow_profile_assumptions=options.layout_analytic_allow_assumptions,
            trace_path=str(work), unified_analytic_search=True, project_layouts=True,
            hoist_loop_offsets=options.layout_analytic_hoist_loop_offsets, **projection))
        trial, = result["trials"]
        if (result["fixed_program_sha256"] != fixed_sha or result["backend_lowering_calls"]
                or result["ir_committed"] is not False or result["scoring_projection"] != UNIFIED_SCORE_PROJECTION_VERSION
                or trial["trial"] != 0 or trial.get("materialized_input_sha256") != canonical_sha):
            raise ValueError("frozen candidate failed the unified native projection contract")
        projected_sha = trial.get("scored_input_sha256")
        if projected_sha and projected_sha != canonical_sha:
            (work / "scored-candidate-0.ttgir").replace(trace / f"scored-candidate-{index}.ttgir")
        trials.append(trial | {"trial": index})
    return dict(fixed_program_sha256=fixed_sha, scoring_projection=UNIFIED_SCORE_PROJECTION_VERSION,
                backend_lowering_calls=0, ir_committed=False, trials=trials, trials_consumed=len(trials))


def score_search_pool(branches, root, parse_module, options, grid, native, fixed_sha,
                      *, deployment_only=False):
    evaluator = UnifiedEvaluator(native, options, grid)
    rows = []
    pending = []
    for branch in branches:
        report = branch.get("report", {})
        if report.get("trials"):
            if (report.get("fixed_program_sha256") != fixed_sha
                    or report.get("backend_lowering_calls") != 0 or report.get("ir_committed") is not False):
                raise ValueError("invalid unified native search contract")
            if (options.layout_analytic_project_layouts and
                    report.get("scoring_projection") != UNIFIED_SCORE_PROJECTION_VERSION):
                raise ValueError("unified native scoring projection revision mismatch")
        for candidate in report.get("trials", []):
            if not candidate["ir_legal"]:
                continue
            if candidate["backend_compilable"] is not None:
                raise ValueError("unified scoring received backend feedback")
            row = dict(num_warps=branch["num_warps"], trial=candidate["trial"],
                       input_sha256=candidate.get("scored_input_sha256"),
                       materialized_input_sha256=candidate["materialized_input_sha256"],
                       failure=candidate.get("reason"), scenarios=[])
            if row["input_sha256"]:
                pending.append((row, None if candidate.get("event_score_deferred") else candidate["score"]))
            rows.append(row)

    def evaluate(row, nominal, **arguments):
        row["scenarios"] = evaluator.evaluate(
            lambda: load_candidate(root, row, parse_module, scored=True), row["input_sha256"], nominal,
            **arguments)
        if nominal is None and row["scenarios"]:
            row["failure"] = row["scenarios"][0]["failure"]

    if deployment_only:
        # An event winner always needs a scored compiler default in each
        # scenario. The other comparison policies consume the projected pool
        # independently, so they can still run when event ranking is skipped.
        default = next(((row, nominal) for row, nominal in pending
                        if (row["num_warps"], row["trial"]) == (options.num_warps, 0)), None)
        if default is not None:
            evaluate(*default)
        comparable = (default is not None and bool(default[0]["scenarios"]) and
                      all(case["predicted_ns"] is not None for case in default[0]["scenarios"]))
        if comparable:
            baseline = default[0]
            limits = tuple(math.nextafter(case["predicted_ns"] / MINIMUM_SPEEDUP, math.inf)
                           for case in baseline["scenarios"])
            has_distinct_score = False
            for row, nominal in pending:
                if row is baseline:
                    continue
                # Keep one exact distinct comparison when available, because
                # the resource fallback depends on whether one exists.
                if has_distinct_score:
                    evaluate(row, nominal, limits=limits)
                else:
                    evaluate(row, nominal)
                    has_distinct_score = (
                        row["materialized_input_sha256"] != baseline["materialized_input_sha256"]
                        and all(case["predicted_ns"] is not None for case in row["scenarios"]))
    else:
        comparable = True
        for row, nominal in pending:
            evaluate(row, nominal)
    report = freeze_pool(rows, options.num_warps, evaluator)
    if not comparable:
        report["event_calendar_candidates_skipped"] = len(pending) - int(default is not None)
    report["unified_task_budget"] = evaluator.task_budget
    if options.layout_analytic_project_layouts:
        report["unified_scoring_projection"] = UNIFIED_SCORE_PROJECTION_VERSION
    if os.environ.get("FLAGTREE_EARLY_ANALYTIC_COLLECT_PRICE_KEYS") == "1":
        report["unified_price_keys"] = collect_pool_price_keys(
            rows, lambda row: load_candidate(root, row, parse_module, scored=True), evaluator)
    return report


def replay_frozen_pool(candidates, parse_module, options, grid, native, *, collect_price_keys=False):
    """Rescore a frozen list of (warp, trial, materialized SHA, projected SHA).

    parse_module(row) supplies the archived scoring projection from the same
    program, grid, and options. The projection fingerprint is verified before
    any native score is requested.
    """
    evaluator = UnifiedEvaluator(native, options, grid)
    rows = []
    identities = set()
    for candidate in candidates:
        row = {key: candidate[key] for key in (
            "num_warps", "trial", "materialized_input_sha256", "input_sha256")}
        identity = (row["num_warps"], row["trial"])
        if identity in identities:
            raise ValueError("duplicate frozen candidate identity")
        identities.add(identity)
        module = parse_module(candidate)
        if (digest(module.str_nodebug()) != row["input_sha256"]
                or module.get_int_attr("ttg.num-warps") != row["num_warps"]):
            raise ValueError("frozen scored layout identity mismatch")
        row.update(failure=None, scenarios=evaluator.evaluate(lambda: module, row["input_sha256"]))
        rows.append(row)
    report = freeze_pool(rows, options.num_warps, evaluator)
    report["unified_task_budget"] = evaluator.task_budget
    if collect_price_keys:
        report["unified_price_keys"] = collect_pool_price_keys(rows, parse_module, evaluator)
    return report

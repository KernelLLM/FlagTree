"""One event-calendar objective for live search and frozen TTGIR replay."""

from dataclasses import dataclass
import hashlib
from collections import Counter
import json
import math
from pathlib import Path
from time import perf_counter

from ..config.analytic import PRICE_BINDING_BUDGET, price_inventory_mode
from ..core.identity import (
    candidate_key, digest, event_input_identity, load_candidate, ordinary_event_identity, same_scored_layout,
)
from ..core.profiles import (
    STAGE, UNIFIED_V2, UNVALIDATED_SCAN_SERVICES, absolute_score, deployment_limits as _deployment_limits,
    event_profile_inputs, model_version, uses_unvalidated_scan_services,
)
from ..core.pricing import ServiceCatalog
from ..core.receipts import service_receipt
from ..core.schedule_reuse import (may_share_schedule, repeat_exhausted_search, reuse_schedule,
                                    same_exhausted_search)
from .phase_basis import verified_phase_basis
from . import capacity_reuse, request_queue
from ..policy.window_evidence import window_comparison
from ..policy.eligibility import active_policy, applicable_cost, pair_status
from ..models.pointwise_completion import completion_pair
from ..models.memory import paired_service as changed_memory_service, visit_service
from ..models.partition_placement import (
    balanced_valu, placement_bounds, placement_comparison, placement_scope, serialized_cu_calendar,
    uncertain_placement,
)
from ..core.budget import (
    DEFAULT_TASK_BUDGET, MAX_UNIFIED_TASK_BUDGET, TASK_BUDGET_ENV, unified_task_budget, exceeded_task_budget,
)
from ..core.evidence import (
    bind_visible_budget as _bind_visible_budget, comparison_evidence, resource_evidence,
)
from ..policy.admission import (
    UNIFIED_COST_POLICY, same_resource_bound_cutoff, cost_order, deployment_order, may_refine_shared_exchange,
    may_refine_loop_exchange, may_refine_matrix_replica_transport, _order_register_ties, freeze_unified_costs,
    add_default_source_evidence,
)
from ..policy.admission import MATRIX_AXIS_POLICY
from .row_overlap import add_row_stage_issue_constraints, row_overlap_stages
from ..core.cost import (
    DEFAULT_ADMISSION, MINIMUM_SPEEDUP, RESOURCE_ADMISSION_SOURCE, RESOURCE_NOMINAL_MARGIN, WaveAdmission, WaveCost,
    can_refine_resource_shared_exchange, can_refine_unpriced_resource_work, compare_costs, resource_capacity_losses,
    resource_gate_outcome, resource_price_missing, valid_cost,
)
from .issue_supply import freeze_native_supply


UNIFIED_SCORE_PROJECTION_VERSION = "tle-select-encodings-before-rlc-v1"
THROUGHPUT_ADVANTAGE_UNSUPPORTED = "valu-throughput-bound-advantage-below-minimum"


class UnifiedEvaluator:
    """Apply the same immutable profile table to every verified projection."""

    def __init__(self, native, options, grid):
        self.native = native
        self.context = options.layout_execution_context
        self.context_sha = digest(self.context)
        self.grid = grid
        self.assumptions = options.layout_analytic_allow_assumptions
        self.task_budget = unified_task_budget(getattr(options, "layout_analytic_unified_task_budget", None))
        prepared = event_profile_inputs(options.layout_analytic_profile,
                                        options.layout_analytic_comparison_profiles)
        parsed = [json.loads(event.evaluator_json) for event in prepared]
        profile = parsed[0]
        self.profiles = [(p.payload, digest(p.payload), model_version(data))
                         for p, data in zip(prepared, parsed, strict=True)]
        self.policy = active_policy(parsed, self.assumptions)
        self.completion_rates = {
            sha: {k: data.get("hardware_profile", {}).get("parameters", {}).get(k, {}).get("value")
                  for k in ("global_bandwidth", "global_batch_interval")}
            for (_, sha, _), data in zip(self.profiles, parsed) if self.policy
        }
        self.catalogs = ({sha: ServiceCatalog(data) for (_, sha, _), data in zip(self.profiles, parsed)}
                         if self.policy else {})
        hardware = profile.get("hardware_profile", {})
        cus = hardware.get("resources", {}).get("compute_units", {}).get("value", 0)
        self.compute_units = cus
        self.partitions = profile.get("compute_partitioning", {}).get("count", 0)
        self.has_partition_issue_bounds = (
            hardware.get("target") == options.arch == "gfx936" and
            hardware.get("wave_size") == 64 and self.partitions > 0)
        self.partition_saturated_single_cta = (
            self.has_partition_issue_bounds and 0 < math.prod(grid) <= cus)
        self.capacity_aliases = capacity_reuse.aliases(self.profiles) if self.policy else {}
        self.capacity_reuses = set()
        self.completion_requests = {}
        self.cache = {}
        self.row_overlap_cache = {}
        self.placement_upper_cache = {}
        self.changed_service_cache = {}
        self.changed_rate_cache = {}
        self.changed_trace_cache = {}
        self.sibling_traces = {}
        self.empty_trace_reuses = set()
        self.phase_bases = ({sha: verified_phase_basis(event.phase_hashes)
                             for event, (_, sha, _) in zip(prepared, self.profiles, strict=True)}
                            if self.policy and len(self.profiles) > 1 else {})

    def evaluate(self, module_loader, fingerprint, nominal=None, *, limits=()):
        module = None
        results = []
        # Local to one input, grid, execution context, assumptions and evaluator.
        # Never reuse a clipped schedule or a result from another scenario set.
        unused_phase = {}
        empty_lds = {}
        def requests(result, *, raw=None, prior=None):
            if (getattr(self, "policy", None) != UNIFIED_V2 or not request_queue.required(result)
                    or not hasattr(self, "completion_requests")):
                return
            by_profile = self.completion_requests.setdefault(fingerprint, {})
            evidence = (request_queue.observe(raw) if raw is not None else
                        by_profile.get(prior["profile_sha256"], {}).get("demand"))
            if evidence:
                by_profile[result["profile_sha256"]] = request_queue.seal(result, evidence)

        aliases = getattr(self, "capacity_aliases", {})
        exhausted = {}
        for index, (payload, sha, version) in enumerate(self.profiles):
            limit = limits[index] if limits else 0.
            key = (fingerprint, sha)
            if key not in self.cache:
                basis = getattr(self, "phase_bases", {}).get(sha)
                scope = (basis, version, self.task_budget, limit)
                if basis and scope in unused_phase:
                    result = reuse_schedule(unused_phase[scope], sha, basis)
                    requests(result, prior=unused_phase[scope])
                    self.cache[key] = result
                    results.append(result)
                    continue
                if basis and scope in exhausted:
                    result = repeat_exhausted_search(exhausted[scope], sha)
                    self.cache[key] = result
                    results.append(result)
                    continue
                if sha in aliases and (aliases[sha], limit) in empty_lds:
                    source, empty, share = empty_lds[aliases[sha], limit]
                    result = capacity_reuse.transfer(source, sha, empty)
                    requests(result, prior=source)
                    self.capacity_reuses.add((fingerprint, aliases[sha], sha))
                    if basis and share:
                        unused_phase[scope] = result
                    self.cache[key] = result
                    results.append(result)
                    continue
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
                if self.policy:
                    result["service_receipt"] = service_receipt(
                        raw, self.catalogs[sha], profile_sha=sha, context_sha=self.context_sha, input_sha=fingerprint)
                if self.partition_saturated_single_cta:
                    if stages := row_overlap_stages(raw):
                        result["row_overlap_stages"] = stages
                if retry_task_limit:
                    result["original_task_limit_failure"] = native_nominal["failure"]
                if raw.get("score_available"):
                    if raw.get("input_sha256") != fingerprint:
                        raise ValueError("unified score identity mismatch")
                    result.update(predicted_ns=absolute_score(raw, sha, self.context_sha, version),
                                  service_tasks=raw.get("service_task_count"),
                                  critical_path_ns=raw.get("critical_path_lower_bound_ns"),
                                  resource_demand_ns=raw.get("resource_demand_lower_bound_ns"),
                                  valu_partition_demand_ns=valu_partition_demand(raw),
                                  coverage=raw.get("semantic_coverage"),
                                  shared_buffer_read=raw.get("shared_buffer_read"))
                    requests(result, raw=raw)
                    if self.policy and self.has_partition_issue_bounds:
                        result["partition_placement"] = placement_scope(
                            raw.get("num_warps"), raw.get("grid_ctas"), self.compute_units, self.partitions,
                            result["valu_partition_demand_ns"])
                        if quote := balanced_valu(raw, result):
                            result["partition_placement"]["balanced_valu"] = quote
                        if self.policy == UNIFIED_V2 and (bounds := placement_bounds(raw, result)):
                            result["partition_placement"]["bounds"] = bounds
                if "calendar_demand_pruned" in raw:
                    # A cutoff-dependent failure is not an exact score.
                    result["calendar_demand_pruned"] = raw["calendar_demand_pruned"]
                    results.append(result)
                    continue
                if (sha in aliases.values() and applied_budget == self.task_budget
                        and native_nominal is None and not limit):
                    empty = capacity_reuse.empty_accounting(raw, result)
                    if empty:
                        empty_lds[sha, limit] = result, empty, may_share_schedule(raw, result)
                if basis and applied_budget == self.task_budget and may_share_schedule(raw, result):
                    # A native nominal from the generator used no calendar cutoff.
                    if native_nominal is None or not limit:
                        unused_phase[scope] = result
                elif (basis and native_nominal is None and applied_budget == self.task_budget
                      and same_exhausted_search(raw, result, fingerprint, self.context_sha)):
                    exhausted[scope] = result
                self.cache[key] = result
            results.append(self.cache[key])
        return results


    def placement_upper_endpoint(self, row, scenario, load_module):
        """Trace only when the unchanged admission rule can use a tighter bound."""
        fingerprint = event_input_identity(row)
        sha = scenario["profile_sha256"]
        reuse = scenario.get("schedule_reuse") or {}
        evaluated_sha = reuse.get("evaluated_profile_sha256", sha)
        budget = scenario["task_budget"]
        key = fingerprint, evaluated_sha, budget
        if key not in self.placement_upper_cache:
            upper = None
            try:
                module = load_module(row)
                if digest(module.str_nodebug()) != fingerprint:
                    raise ValueError("partition placement input identity mismatch")
                payload, _, version = next(p for p in self.profiles if p[1] == evaluated_sha)
                raw = json.loads(self.native.score_early_layout(
                    module, self.context, STAGE, payload, self.grid, self.assumptions,
                    task_budget=budget, include_trace=True))
                prior_receipt = dict(scenario["service_receipt"], profile_sha256=evaluated_sha)
                if (raw.get("input_sha256") == fingerprint and raw.get("score_available") is True
                        and not raw.get("failure") and "calendar_demand_pruned" not in raw
                        and raw.get("service_task_count") == scenario["service_tasks"]
                        and raw.get("semantic_coverage") == scenario["coverage"]
                        and raw.get("num_warps") == row["num_warps"]
                        and raw.get("grid_ctas") == math.prod(self.grid)
                        and raw.get("omitted_pure_work") == [] and not _deployment_limits(raw)
                        and math.isclose(absolute_score(raw, evaluated_sha, self.context_sha, version),
                                         scenario["predicted_ns"], rel_tol=1e-9)
                        and math.isclose(raw["critical_path_lower_bound_ns"], scenario["critical_path_ns"], rel_tol=1e-9)
                        and service_receipt(raw, self.catalogs[evaluated_sha], profile_sha=evaluated_sha,
                                            context_sha=self.context_sha, input_sha=fingerprint) == prior_receipt
                        and placement_bounds(raw, scenario) == scenario["partition_placement"]["bounds"]):
                    upper = serialized_cu_calendar(raw, scenario)
            except (KeyError, OSError, RuntimeError, TypeError, ValueError):
                # Missing or incompatible trace: retain the aggregate P2 bound.
                pass
            self.placement_upper_cache[key] = upper
        return self.placement_upper_cache[key]


    def changed_service_endpoint(self, row, scenario, load_module, *, upper):
        """Trace a triggered Normal arm and reconcile it with its frozen score."""
        fingerprint = event_input_identity(row)
        sha = scenario["profile_sha256"]
        reuse = scenario.get("schedule_reuse") or {}
        evaluated_sha = reuse.get("evaluated_profile_sha256", sha)
        budget = scenario["task_budget"]
        abi = row.get("normal_ttgir_sha256")
        key = fingerprint, abi, sha, evaluated_sha, budget, upper
        if key in self.changed_service_cache:
            return self.changed_service_cache[key]
        if not abi or fingerprint != row.get("physical_input_sha256"):
            return dict(reason="unmatched-changed-service-input")
        # A reused phase can only inherit a trace if the complete frozen
        # schedule agrees after removing the verified phase alias. The trace
        # receipt itself stays tied to the actual evaluated price profile.
        from copy import deepcopy
        trace_key = fingerprint, abi, evaluated_sha, budget, upper, row["num_warps"]
        canonical = dict(scenario, profile_sha256=evaluated_sha,
                         service_receipt=dict(scenario.get("service_receipt") or {},
                                              profile_sha256=evaluated_sha))
        canonical.pop("schedule_reuse", None)
        scope = canonical, row.get("ordinary_event_binding")
        traces = getattr(self, "changed_trace_cache", {})
        if trace_key in traces:
            frozen, observed = traces[trace_key]
            if frozen == scope:
                result = deepcopy(observed)
                self.changed_service_cache[key] = result
                return result
        grid = math.prod(self.grid)
        if grid <= 0:
            return dict(reason="unproved-resident-contention")
        try:
            from .calendar_trace import reconcile
            from .ordinary_service import bind_normal_visits
            from .service_coverage import observe_traced

            payload, _, version = next(p for p in self.profiles if p[1] == evaluated_sha)
            tables = getattr(self, "changed_rate_cache", {})
            if evaluated_sha not in tables:
                profile = json.loads(payload)
                hardware = profile["hardware_profile"]
                tariff = hardware["parameters"]["global_batch_interval"]["value"]
                rates = visit_service.prices(payload, self.grid, tariff)
                rates.update({name: (hardware["resources"].get(name) or {}).get("value") for name in (
                    "max_ctas_per_cu", "max_waves_per_cu", "shared_bytes_per_cu")})
                rates["buffer_concurrency"] = profile.get("buffer_concurrency")
                tables[evaluated_sha] = hardware, rates
            hardware, rates = tables[evaluated_sha]
            module = load_module(row)
            if digest(module.str_nodebug()) != fingerprint:
                raise ValueError("unmatched-changed-service-input")
            probe = getattr(self.native, "normal_lds_capacity", None)
            allocation = None
            if grid > self.compute_units:
                from ..models.memory.resident_bounds import preflight
                if callable(probe):
                    try:
                        allocation = probe(module, row)
                    except (KeyError, OSError, RuntimeError, TypeError, ValueError):
                        pass
                info = preflight(dict(num_warps=row["num_warps"], input_sha256=fingerprint,
                                      ordinary_event_binding=row.get("ordinary_event_binding"),
                                      normal_lds_capacity=allocation), rates)
                if info:
                    result = dict(reason=info["reason"], residency=info)
                    self.changed_service_cache[key] = result
                    return result
            # One immutable trace per side, scoped to adjacent calls. A
            # sibling runs all the ordinary binding and coverage checks again.
            siblings = getattr(self, "sibling_traces", {})
            previous = siblings.pop(upper, None)
            raw = capacity_reuse.consume(previous, trace_key, scenario, row.get("ordinary_event_binding"))
            if raw is not None:
                self.empty_trace_reuses.add((fingerprint, evaluated_sha))
            else:
                text = self.native.score_early_layout(
                    module, self.context, STAGE, payload, self.grid, self.assumptions,
                    task_budget=budget, include_trace=True)
                raw = json.loads(text)
                if not reuse and type(text) is str and len(text) <= (16 << 20):
                    for new, old in getattr(self, "capacity_aliases", {}).items():
                        if old == sha and (fingerprint, old, new) in self.capacity_reuses:
                            empty = capacity_reuse.empty_accounting(raw, scenario)
                            if empty:
                                sibling_key = fingerprint, abi, new, budget, upper, row["num_warps"]
                                sibling = capacity_reuse.transfer(scenario, new, empty)
                                siblings[upper] = (sibling_key, sibling, deepcopy(row.get("ordinary_event_binding")),
                                                   text, empty)
                            break
            binding = reconcile(raw, scenario, row, self.catalogs[evaluated_sha], profile_sha=evaluated_sha,
                                context_sha=self.context_sha, grid=grid, wave_size=hardware.get("wave_size"),
                                version=version)
            raw["calendar_trace_binding"] = binding
            raw["ordinary_event_binding"] = row.get("ordinary_event_binding")
            if grid <= self.compute_units and callable(probe) and any(
                    "read" in x and "write" in x for x in (raw.get("layout_exchange") or {}).get("operations", ())):
                try:
                    allocation = probe(module, row)
                except (KeyError, OSError, RuntimeError, TypeError, ValueError):
                    pass
            raw["normal_lds_capacity"] = allocation
            result = observe_traced(raw, rates, upper=upper)
            trace_scope = scope
            scope = result.get("ordinary_local_scope") or {}
            if scope.get("serial_cut"):
                try:
                    bind_normal_visits(scope, raw, module, self.native, self.context)
                except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                    result["ordinary_local_scope_failure"] = str(error)[:240] or type(error).__name__
            if not reuse:
                traces[trace_key] = deepcopy(trace_scope), deepcopy(result)
        except (KeyError, IndexError, OSError, OverflowError, RuntimeError, TypeError, ValueError, StopIteration) as error:
            # The unchanged qualification guard consumes no unbound trace.
            result = dict(reason="incomplete-changed-service-trace", detail=str(error)[:240] or type(error).__name__)
        self.changed_service_cache[key] = result
        return result

    def row_issue_endpoint(self, row, scenario, load_module):
        """Reprice the frozen calendar only when nominal evidence can admit this row."""
        fingerprint = event_input_identity(row)
        sha = scenario["profile_sha256"]
        key = (fingerprint, sha, scenario["task_budget"])
        if key not in self.row_overlap_cache:
            payload, _, version = next(profile for profile in self.profiles if profile[1] == sha)
            module = load_module(row)
            if digest(module.str_nodebug()) != fingerprint:
                raise ValueError("row overlap input identity mismatch")
            report = json.loads(self.native.score_early_layout(
                module, self.context, STAGE, payload, self.grid, self.assumptions,
                task_budget=scenario["task_budget"], include_trace=True))
            self.row_overlap_cache[key] = self._row_issue_endpoint(report, scenario, version)
        return self.row_overlap_cache[key]

    def _row_issue_endpoint(self, report, scenario, version):
        graph, native_schedule = report.get("service_graph"), report.get("schedule")
        if not report.get("score_available") or not graph or not native_schedule:
            return None
        nominal = absolute_score(report, scenario["profile_sha256"], self.context_sha, version)
        stages = scenario["row_overlap_stages"]
        if (not valid_cost(nominal) or not math.isclose(nominal, scenario["predicted_ns"], rel_tol=1e-9)
                or row_overlap_stages(report) != stages):
            return None

        def schedule():
            return json.loads(self.native.schedule_early_services(json.dumps(graph, separators=(",", ":"))))

        plain = schedule()
        if (not plain.get("available") or plain.get("scheduler") != native_schedule.get("scheduler")
                or not math.isclose(plain["makespan_ns"], native_schedule["makespan_ns"], rel_tol=1e-9)):
            return None
        if not add_row_stage_issue_constraints(graph, stages):
            return None
        endpoint = schedule()
        if not endpoint.get("available") or not valid_cost(endpoint.get("makespan_ns")):
            return None
        # Preserve the original estimate even if a different deterministic
        # ordering improves the calendar or a separate CTA floor dominates.
        return max(nominal, endpoint["makespan_ns"])


def _attach_pool_prices(report, name, rows, load_module, evaluator):
    from ..diagnostics.pricing import attach_inventory

    inventory = collect_pool_price_keys(rows, load_module, evaluator)
    attach_inventory(report, name, inventory, evaluator.profiles)


def collect_pool_price_keys(rows, load_module, evaluator):
    """Collect diagnostic prices after ranking, on the same verified projections."""
    cache = {}
    inventory = []
    local = price_inventory_mode() == "local"
    trace_options = {"price_binding_budget": PRICE_BINDING_BUDGET} if local else {}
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
                    evaluator.assumptions, task_budget=evaluator.task_budget, collect_price_keys=True, **trace_options))
                keys = raw.get("price_key_inventory")
                if keys is None or raw.get("score_available"):
                    raise ValueError("native price inventory receipt missing or contains a score")
                if (raw.get("profile_payload_sha256", sha) != sha
                        or raw.get("input_sha256", fingerprint) != fingerprint
                        or (keys["complete"] and raw.get("input_sha256") != fingerprint)):
                    raise ValueError("native price inventory identity mismatch")
                if local and "instances" not in keys:
                    raise ValueError("missing native price bindings")
                scenarios.append(dict(profile_sha256=sha, **keys))
            cache[fingerprint] = scenarios
        scenarios = cache.get(fingerprint)
        if scenarios is None:
            scenarios = [dict(profile_sha256=sha, complete=False, lookups=[], proof_failures=[
                {"reason": row.get("failure") or "scoring projection unavailable"}])
                for _, sha, _ in evaluator.profiles]
            if local:
                for scenario in scenarios:
                    scenario["instances"] = []
        inventory.append({key: row[key] for key in (
            "num_warps", "trial", "input_sha256", "materialized_input_sha256")} | {"scenarios": scenarios})
    return inventory


def new_address_basis_with_valu_growth(reference, alternative):
    """Detect speedups that trade increased VALU work for an unproved memory price."""
    from ..core.profiles import BUFFER_COMPOSITION_LIMIT

    additional = _deployment_limits(alternative) - _deployment_limits(reference)
    before, after = (s.get("valu_partition_demand_ns") for s in (reference, alternative))
    return BUFFER_COMPOSITION_LIMIT in additional and valid_cost(before) and valid_cost(after) and after > before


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


def valu_partition_demand(report):
    """Return the capacity bound of the busiest modeled VALU partition."""
    return max((item["demand_lower_bound_ns"] for item in report.get("resource_demands", ())
                if item["resource"].startswith("cu") and ":partition" in item["resource"]
                and item["resource"].endswith(":valu")), default=None)


def throughput_bound_speedup(reference, alternative, minimum_speedup=MINIMUM_SPEEDUP):
    """Corroborate calendar gains when partition issue can limit throughput."""
    reference_path, reference_demand = (reference.get(k) for k in ("critical_path_ns", "resource_demand_ns"))
    alternative_path, alternative_demand = (alternative.get(k) for k in ("critical_path_ns", "resource_demand_ns"))
    reference_valu = reference.get("valu_partition_demand_ns")
    bounds = (reference_path, reference_demand, reference_valu, alternative_path, alternative_demand)
    if any(value is None or not math.isfinite(value) or value <= 0 for value in bounds):
        return None
    # A VALU bound within the admission margin of the total service bound can
    # limit the proposed gain. A distant VALU bound permits latency-hiding gains
    # even when the global bandwidth bound stays unchanged.
    if reference_path > reference_demand or reference_valu * minimum_speedup < reference_demand:
        return None
    # Reducing one service can expose a different resource or dependency as the bottleneck.
    return reference_demand / max(alternative_path, alternative_demand)


def event_cost(row):
    return WaveCost("event-calendar", tuple(
        (case.get("profile_sha256", str(index)), case["predicted_ns"])
        for index, case in enumerate(row["scenarios"])))


def event_evidence(baseline, candidate, evaluator, load_module=None, *, admission=DEFAULT_ADMISSION):
    pair = completion_pair(baseline, candidate, evaluator)
    reference, alternative = pair or (event_cost(baseline), event_cost(candidate))
    policy = getattr(evaluator, "policy", None)
    diagnostics = {}
    conditional = window_comparison(baseline, candidate, evaluator, diagnostics=diagnostics,
                                    admission=admission) if policy else None
    placement = None
    if not conditional and policy:
        endpoint = getattr(evaluator, "placement_upper_endpoint", None)
        placement = placement_comparison(
            baseline, candidate, evaluator, admission, diagnostics=diagnostics,
            upper_endpoint=(lambda row, scenario: endpoint(row, scenario, load_module))
            if endpoint is not None and load_module is not None else None)
    if conditional:
        reference, alternative, _ = conditional
    elif placement:
        reference, alternative, _ = placement
    elif policy:
        reference = applicable_cost(reference, baseline)
        alternative = applicable_cost(alternative, candidate)
    comparisons = (tuple(zip(baseline["scenarios"], candidate["scenarios"], strict=True))
                   if reference.has_matching_scenarios(alternative) else ())
    static_scan_missing = any(uses_unvalidated_scan_services(score) for pair in comparisons for score in pair)
    check_throughput = evaluator.has_partition_issue_bounds and baseline["num_warps"] >= evaluator.partitions
    check_services = (evaluator.partition_saturated_single_cta and baseline["num_warps"] >= evaluator.partitions
                      and candidate["num_warps"] > baseline["num_warps"])
    service = [independent_service_speedup(before, after) for before, after in comparisons] if check_services else []
    # Throughput corroborates an event advantage on its own pricing basis.
    # Its max(resource, chain) proxy is not an independent resource veto when
    # both calendar and resource totals depend on an unproved admission window.
    throughput = [throughput_bound_speedup(before, after, admission.minimum_speedup)
                  if not policy or (valid_cost(reference.scenarios_ns[i][1])
                                    and valid_cost(alternative.scenarios_ns[i][1])) else None
                  for i, (before, after) in enumerate(comparisons)] if check_throughput else []
    price = admission.compare(reference, alternative)
    bounded = any("calendar_demand_pruned" in after for _, after in comparisons)
    # The calendar resource service and its VALU check use the very same
    # partition assignment. They cannot independently veto a missing placement.
    supported = [(not policy or not (uncertain_placement(before) or uncertain_placement(after)))
                 for before, after in comparisons]
    address_basis_valu_growth = [ok and new_address_basis_with_valu_growth(before, after)
                                 for ok, (before, after) in zip(supported, comparisons)]
    rejection = candidate.get("ordinary_event_identity_conflict")
    if rejection is not None:
        return comparison_evidence(candidate, "unified-event-calendar", price, rejection=rejection)
    if static_scan_missing:
        rejection = UNVALIDATED_SCAN_SERVICES
    elif bounded or admission.rejects_quote(reference, alternative, price):
        rejection = "candidate-advantage-below-minimum"
    elif any(address_basis_valu_growth):
        rejection = "unproved-address-basis-advantage-with-increased-valu-demand"
    elif any(ok and calendar_service_conflict(before, after)
             for ok, (before, after) in zip(supported, comparisons)):
        rejection = "calendar-advantage-conflicts-with-service-bounds"
    elif any(map(admission.rejects_speedup, throughput)):
        rejection = THROUGHPUT_ADVANTAGE_UNSUPPORTED
    elif price.comparable and any(map(admission.rejects_speedup, service)):
        rejection = "single-cta-service-advantage-below-minimum"
    nominal_speedups = [speedup for _, speedup in price.scenario_speedups]
    overlap = []
    # This scenario qualifies a claimed advantage of the event price.
    # Missing nominal event prices retain the independent evidence chain.
    if (rejection is None and price.qualifies and evaluator.partition_saturated_single_cta
            and baseline["num_warps"] < evaluator.partitions
            and candidate["num_warps"] > baseline["num_warps"]):
        for (name, _), (before, after) in zip(reference.scenarios_ns, comparisons):
            if not after.get("row_overlap_stages") or before.get("row_overlap_stages"):
                continue
            endpoint = (evaluator.row_issue_endpoint(candidate, after, load_module)
                        if load_module is not None else None)
            overlap.append((f"{name}:cta-row-issue-no-overlap", before["predicted_ns"], endpoint))
        if overlap:
            reference = WaveCost(reference.basis, reference.scenarios_ns + tuple(
                (name, value) for name, value, _ in overlap))
            alternative = WaveCost(alternative.basis, alternative.scenarios_ns + tuple(
                (name, value) for name, _, value in overlap))
            price = admission.compare(reference, alternative)
            if not price.comparable:
                rejection = "cta-row-issue-overlap-evidence-missing"
            elif not price.qualifies:
                rejection = "cta-row-issue-overlap-advantage-below-minimum"
    evidence = comparison_evidence(
        candidate, "unified-event-calendar", price, rejection=rejection,
        calendar_speedups=nominal_speedups,
        supported_service_speedups=[value if math.isfinite(value) else None for value in service],
        throughput_bound_speedups=throughput, address_basis_with_valu_growth=address_basis_valu_growth)
    if pair and not conditional and not placement:
        evidence["completion_quote"] = dict(model=pair[0].basis, reference_ns=pair[0].primary_ns,
                                            candidate_ns=pair[1].primary_ns)
    evidence.update(diagnostics)
    if policy:
        evidence["event_applicability"] = pair_status(baseline, candidate)
    if conditional:
        evidence.update(window_comparison=conditional[2], comparison_kind="conditional-calendar",
                        whole_kernel_time=False)
    elif placement:
        evidence.update(comparison_kind="conditional-calendar", whole_kernel_time=False)
    if "ordinary_event_binding" in candidate:
        evidence["ordinary_event_binding"] = candidate["ordinary_event_binding"]
    if overlap:
        evidence["cta_row_issue_overlap"] = [
            dict(scenario=name, reference_ns=before, candidate_ns=after) for name, before, after in overlap]
    return evidence


def freeze_pool(rows, initial_warps, evaluator, load_module=None, *, known_evidence=(),
                policy=DEFAULT_ADMISSION):
    """Freeze event evidence for every candidate before any backend lowering."""
    baseline = next((r for r in rows if candidate_key(r) == (initial_warps, 0)), None)
    scored = [row for row in rows if row["scenarios"] and all(
        valid_cost(case["predicted_ns"]) for case in row["scenarios"])]
    ranking = sorted(scored, key=lambda row: (
        row["scenarios"][0]["predicted_ns"], row is not baseline,
        row["materialized_input_sha256"], *candidate_key(row)))
    known = {candidate_key(item): item for item in known_evidence}
    assessments = []
    if baseline is not None:
        for row in rows:
            if (row is not baseline and (row["num_warps"] != initial_warps
                                         or row["materialized_input_sha256"] != baseline["materialized_input_sha256"])):
                cached = known.get(candidate_key(row))
                assessments.append(cached if cached is not None else event_evidence(
                    baseline, row, evaluator, load_module, admission=policy))
    by_key = {candidate_key(row): row for row in rows}
    qualified = [by_key[candidate_key(item)]
                 for item in sorted((item for item in assessments if item["admitted"]), key=cost_order)]
    # Retain the original diagnostic fields. They are not the deployment queue.
    admission = [item for item in assessments if item["admitted"] or item["blocked"]]
    reason = "compiler-default-missing-comparable-score"
    if baseline in ranking:
        reason = "compiler-default-best-or-tied"
        if ranking[0] is not baseline:
            detail = next((item for item in assessments if candidate_key(item) == candidate_key(ranking[0])), None)
            reason = (detail or {}).get("rejection") or "candidate-advantage-uncertain"
    order = [dict(num_warps=row["num_warps"], trial=row["trial"], input_sha256=event_input_identity(row),
                  materialized_input_sha256=row["materialized_input_sha256"],
                  predicted_ns=row["scenarios"][0]["predicted_ns"]) for row in ranking]
    return dict(unified_model="ttgir-event-calendar-v1", unified_rows=rows,
                completion_rates=getattr(evaluator, "completion_rates", {}),
                completion_requests=getattr(evaluator, "completion_requests", {}),
                unified_profiles=[sha for _, sha, _ in evaluator.profiles],
                unified_baseline=baseline, unified_proposal=qualified[0] if qualified else None,
                unified_admitted=qualified, unified_admission=admission, unified_event_evidence=assessments,
                unified_decision="candidate-faster-in-all-model-scenarios" if qualified else reason,
                unified_minimum_speedup=policy.minimum_speedup,
                frozen_ranking=order,
                frozen_ranking_sha256=digest(json.dumps(order, sort_keys=True, allow_nan=False)))



def price_encoding_pair(reference, candidate, desc, options, grid, native, measure, *, kind, proof, identities):
    """Return the lowest modeled ratio plus the underlying scenario prices.

    Only for structurally verified normal modules. This does not check semantic
    equivalence or apply admission thresholds. Missing evidence raises an error.
    identities contains ordinary_event_identity for reference and candidate.
    Proof fields, in order, are
      exchange   conversion count, projected operand count
      row        width, trips, moves, stores, minimum reads, edits
      gather     rows, columns, elements per thread, column gathers, vectors
      operand    K, N, vector, rows/phase, phases, descriptors, writers,
                 write bytes, stores, write rounds before/after, readers,
                 read bytes, loads, read rounds before/after.
    """
    from ..models.exchange import exchange_cost as layout_exchange_cost
    from ..models.memory import gather_cost as layout_gather_cost
    from ..models.memory import operand_cost as layout_operand_cost
    from ..models.memory import row_cost as layout_row_cost

    from ..policy.nonmatrix_width import _count, _positive, _require
    from ..models.exchange.transport_estimate import physical_profile

    models = dict(exchange=layout_exchange_cost, row=layout_row_cost,
                  gather=layout_gather_cost, operand=layout_operand_cost)
    _require(kind in models and grid and all(_count(n) for n in grid), "unknown price or launch")
    pair = reference, candidate
    _require(options.arch == "gfx936" and options.num_ctas == 1 and all(
        m.verify() and m.get_int_attr("ttg.num-warps") == options.num_warps and
        m.get_int_attr("ttg.num-ctas") == 1 for m in pair), "incompatible workgroups")
    keys = [ordinary_event_identity(m, desc) for m in pair]
    _require(keys == list(identities) and keys[0] != keys[1], "unbound layout pair")
    profile = physical_profile(options)
    if kind in ("exchange", "row"):
        _require(math.prod(grid) <= profile["caps"]["compute_units"], "outside one CTA layer")
    result = models[kind].price(pair, desc, options, grid, native, measure, profile, list(proof))
    _require(keys == [ordinary_event_identity(m, desc) for m in pair], "changed during pricing")
    _positive(result["minimum"])
    return dict(kind=kind, identities=keys, **result)


def reprice_verified_event_winners(report, native, options, grid, load_projected, describe_verified, load_verified,
                                   *, calendar_executor=None, stage_parallel_normal=None):
    """Bind previously qualified explicit arms to the real ordinary price if needed."""
    policy = WaveAdmission(report.get("unified_minimum_speedup", MINIMUM_SPEEDUP))
    baseline = report["unified_baseline"]
    eligible = [row for row in report["unified_admitted"] if row["trial"] != 0]
    if not baseline or not eligible:
        return {}
    reference = describe_verified(baseline)
    if reference is None or reference["normal_sha256"] != baseline["input_sha256"]:
        return {}
    start = perf_counter()
    counts = dict(considered=0, same_hash=0, ordinary_loads=0, same_layout=0, repriced=0,
                  unavailable=0, identity_conflicts=0, ordinary_rejected=0)
    evaluator = None
    replacements, resolved, diagnostics, pending = {}, {}, {}, []

    def conflict(row, message):
        counts["identity_conflicts"] += 1
        replacements[candidate_key(row)] = (dict(row, ordinary_event_identity_conflict=message), None)
        diagnostics[candidate_key(row)] = dict(num_warps=row["num_warps"], trial=row["trial"],
                                               admitted=False, rejection=message)

    def unavailable(row, message):
        counts["unavailable"] += 1
        diagnostics[candidate_key(row)] = dict(num_warps=row["num_warps"], trial=row["trial"],
                                               admitted=False, rejection=message)

    for row in eligible:
        counts["considered"] += 1
        identity = describe_verified(row)
        if identity is None:
            unavailable(row, "ordinary-event-preview-unavailable")
            continue
        if identity["normal_sha256"] == row["input_sha256"]:
            counts["same_hash"] += 1
            continue
        try:
            counts["ordinary_loads"] += 1
            verified = load_verified(row)
        except ValueError:
            conflict(row, "ordinary-event-preview-invalid")
            continue
        except (OSError, RuntimeError):
            unavailable(row, "ordinary-event-preview-unavailable")
            continue
        if verified is None:
            unavailable(row, "ordinary-event-preview-unavailable")
            continue
        normal, abi = verified
        actual = ordinary_event_identity(normal, abi)
        if identity != actual:
            conflict(row, "ordinary-event-preview-identity-mismatch")
            continue
        try:
            projected = load_projected(row)
        except ValueError:
            conflict(row, "ordinary-event-early-projection-identity-mismatch")
            continue
        except (OSError, RuntimeError):
            unavailable(row, "ordinary-event-early-projection-unavailable")
            continue
        try:
            if same_scored_layout(native, projected, normal):
                counts["same_layout"] += 1
                continue
        except RuntimeError:
            unavailable(row, "ordinary-event-layout-comparison-unavailable")
            continue
        binding = dict(**identity, reference=reference, materialized_input_sha256=row["materialized_input_sha256"],
                       early_input_sha256=row["input_sha256"])
        pending.append((row, normal, binding))

    def evaluate_ordinary(row, normal, binding, evaluator):
        scenarios = evaluator.evaluate(lambda: normal, binding["normal_sha256"])
        repriced = dict(row, ordinary_event_binding=binding, scenarios=scenarios)
        return repriced, event_evidence(baseline, repriced, evaluator, lambda _: normal, admission=policy)

    def evaluate_isolated(row, binding, load):
        try:
            normal = load()
            if not normal.verify() or digest(normal.str_nodebug()) != binding["normal_sha256"]:
                return None
        except (OSError, RuntimeError, ValueError):
            # The verified original is still available if the detached replay
            # could not be created. Do not downgrade its identity.
            return None
        return evaluate_ordinary(row, normal, binding, UnifiedEvaluator(native, options, grid))

    futures = {}
    if (calendar_executor is not None and stage_parallel_normal is not None and len(pending) >= 2
            and len({binding["normal_sha256"] for _, _, binding in pending}) == len(pending)):
        for row, normal, binding in pending:
            try:
                load = stage_parallel_normal(row, normal)
                futures[candidate_key(row)] = calendar_executor.submit(evaluate_isolated, row, binding, load)
            except (OSError, RuntimeError, ValueError):
                # A worker or its replay file may be unavailable. The row
                # can still run through the original, verified module.
                continue

    detached = 0
    for row, normal, binding in pending:
        key = candidate_key(row)
        try:
            future = futures.get(key)
            if future is not None:
                detached += 1
                counts["repriced"] += 1
                result = future.result()
            else:
                result = None
            if result is None:
                if evaluator is None:
                    evaluator = UnifiedEvaluator(native, options, grid)
                if future is None:
                    counts["repriced"] += 1
                result = evaluate_ordinary(row, normal, binding, evaluator)
            repriced, check = result
        except ValueError:
            conflict(row, "ordinary-event-score-identity-mismatch")
            continue
        except RuntimeError:
            unavailable(row, "ordinary-event-score-unavailable")
            continue
        # A proved rejection belongs to the actual executable arm. Keep the
        # old projection only if the ordinary comparison could not decide.
        adopted = check["admitted"] or check["blocked"]
        diagnostics[key] = dict(num_warps=row["num_warps"], trial=row["trial"], binding=binding,
                                early_scenarios=row["scenarios"], ordinary_scenarios=repriced["scenarios"],
                                adopted_for_event=adopted, admitted=check["admitted"], rejection=check["rejection"])
        if adopted:
            replacements[key] = repriced, normal
            resolved[key] = check
            counts["ordinary_rejected"] += int(check["blocked"])
    result = dict(ordinary_event_reprice_counts=counts)
    if diagnostics:
        result["ordinary_event_repricing"] = [diagnostics[candidate_key(row)] for row in eligible
                                               if candidate_key(row) in diagnostics]
    if detached:
        result["ordinary_event_parallel_projections"] = detached
    if not replacements:
        result["ordinary_event_reprice_seconds"] = perf_counter() - start
        return result
    if evaluator is None:
        evaluator = UnifiedEvaluator(native, options, grid)
    for key, (row, normal) in replacements.items():
        if normal is None:
            resolved[key] = event_evidence(baseline, row, evaluator, admission=policy)
    evidence = [resolved.get(candidate_key(item), item) for item in report["unified_event_evidence"]]
    rows = [replacements[candidate_key(row)][0] if candidate_key(row) in replacements else row
            for row in report["unified_rows"]]
    result.update(freeze_pool(rows, options.num_warps, evaluator, known_evidence=evidence, policy=policy))
    if price_inventory_mode():
        repriced_rows = [dict(row, input_sha256=event_input_identity(row)) for row, normal in replacements.values()
                         if normal is not None]
        try:
            _attach_pool_prices(result, "ordinary_event", repriced_rows,
                                lambda row: replacements[candidate_key(row)][1], evaluator)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            result["ordinary_event_price_keys_failure"] = str(error)
    result["ordinary_event_reprice_seconds"] = perf_counter() - start
    return result


def score_resource_fallback(event_report, options, grid, native, fixed_sha, load_ordinary, load_projected,
                            *, candidate_keys, source=None, lineage=None):
    """Price the frozen candidates with the R17 global work model."""
    from ..analysis.source_visits import normal_transport_closure
    from ..core.identity import physical_input_identity
    from ..core.physical import normal_lds_capacity
    from ..models.control.default_source_cost import _normal_service
    from .issue_supply import normal_supply_resources
    from ..policy.sector_search import bind_normal_fact

    payload = options.layout_analytic_resource_fallback_profile
    profile_sha = digest(payload)
    context_sha = digest(options.layout_execution_context)
    policy = RESOURCE_ADMISSION_SOURCE
    minimum = event_report.get("unified_minimum_speedup", MINIMUM_SPEEDUP)
    result = dict(policy=policy, profile_sha256=profile_sha, attempted=False, proposal=None,
                  decision="unified-comparison-available", scores=[], admitted=[],
                  minimum_speedup=minimum)
    baseline = event_report["unified_baseline"]
    if baseline is None:
        result["decision"] = "resource-missing-compiler-seed"
        return result
    if not candidate_keys:
        return result
    seed_id = candidate_key(baseline)
    result.update(attempted=True, trigger="candidate-event-comparison-unavailable")
    profiles = json.loads(payload)
    scores = {}
    footprints = {}
    branches = []
    rows = [row for row in event_report["unified_rows"] if row is baseline or candidate_key(row) in candidate_keys]
    normal_mode = "physical_input_sha256" in baseline
    descriptor_bound = normal_mode and (callable(getattr(native, "normal_lds_capacity", None))
                                        or any("normal_ttgir_sha256" in row for row in rows))
    normal_scores = 0
    observations = {}
    inventories = {}

    def normal_observation(row, module, fingerprint):
        context = options.layout_execution_context
        work = _normal_service(native, module, context, payload, grid)
        bind_normal_fact(module, fingerprint, work, context=context, profile=payload)
        closure = normal_transport_closure(native, module, row, context)
        resources = normal_supply_resources(native, module, row, closure)
        matrix = closure["scoped_work"]["matrix"]
        # The generic resource envelope still excludes typed matrix, local
        # transfers and scan services from admission. Their native evidence
        # belongs to the dedicated price paths.
        operations = closure["operations"]
        routes = closure["conversion_routes"]
        physical = work["physical_wave_work"]
        collective_gap = any(reason in ("gather physical packets unresolved", "scan physical work unresolved")
                             for reason in physical.get("unresolved", ()))
        if routes or operations or collective_gap:
            inventory = inventories[row["normal_ttgir_sha256"]] = dict(work=work, closure=closure)
            if collective_gap:
                inventory["text"] = module.str_nodebug()
        if (work.get("normal_scan_services") or operations or not physical.get("complete")
                or any(route.get("available") is not True or
                       route.get("route") not in ("register-only-or-identity", "warp-shuffle")
                       for route in routes)):
            work["assumptions"]["normal-transport-needs-typed-service"] = 1
        work["input_sha256"] = fingerprint
        scalar_stores = []
        if work.get("aggregate_execution_available") is False:
            from ..analysis.sector_geometry import scalar_store_geometry
            scalar_stores = scalar_store_geometry(module, work, row["num_warps"])
        # Preserve the direction of the charged requests before CTA totals
        # combine reads and writes. No extra IR walk or new service price.
        requests = (work.get("projected_memory_request_bounds") or {}).get("operations") or ()
        stores = [op for op in requests if op.get("kind") == "store"]
        observations[row["normal_ttgir_sha256"]] = dict(
            scalar_store_geometry=scalar_stores,
            store_requests=stores if any(s.get("data_dependent_address") for s in stores) else [],
            matrix_ownership=dict(available=matrix.get("available"), complete=matrix.get("complete"),
                                  dots=matrix.get("dots", [])),
            explicit_lds_phases=sum(packet.get("transport_kind") == "explicit-local" for packet in operations),
            unavailable_lds_phases=sum(packet.get("available") is not True for packet in operations),
            conversions_by_route=dict(Counter(route.get("route") or "unavailable" for route in routes)),
            unresolved_physical_service=physical.get("unresolved", []),
            pressure_source=resources.get("pressure_source"))
        return work, resources

    def load_normal(row, loader, fingerprint):
        if not fingerprint:
            raise ValueError("missing frozen Normal resource TTGIR")
        module = loader(row)
        if (digest(module.str_nodebug()) != fingerprint or not module.verify()
                or module.get_int_attr("ttg.num-warps") != row["num_warps"]):
            raise ValueError("resource input differs from frozen Normal TTGIR")
        return module

    for row in rows:
        key = candidate_key(row)
        fingerprint = physical_input_identity(row) if not normal_mode or "physical_input_sha256" in row else None
        if row.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
            continue
        cache_key = row.get("normal_ttgir_sha256") if descriptor_bound else fingerprint
        if cache_key not in scores:
            capacity = None
            try:
                if normal_mode:
                    module = load_normal(row, load_ordinary, fingerprint)
                    context = options.layout_execution_context
                    normal_scores += 1
                    capacity = normal_lds_capacity(native, module, row) if descriptor_bound else None
                    if descriptor_bound:
                        score, resources = normal_observation(row, module, fingerprint)
                    else:
                        # Compatibility for low-level replays without a frozen descriptor ABI.
                        score = json.loads(native.projected_structural_service(module, context, payload, grid))
                        bind_normal_fact(module, fingerprint, score, context=context, profile=payload)
                        score["input_sha256"] = fingerprint
                else:
                    module = load_ordinary(row)
                    # load_ordinary already revalidates the canonical input digest.
                    raw = native.run_early_layout_search(
                        module, options.layout_execution_context, payload, grid, fixed_sha,
                        trials=1, candidates=1, beam_width=1, allow_profile_assumptions=True,
                        structural_beam_only=True)
                    replay = json.loads(raw)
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
                    if not descriptor_bound:
                        resources = json.loads(native.early_wave_supply_resources(module))
                    if normal_mode:
                        bind_normal_fact(module, fingerprint, resources)
                        if resources.get("input_sha256") != fingerprint or "pressure_available" not in resources:
                            raise ValueError("missing bound Normal resource footprint")
                    footprints[cache_key] = resources
                scores[cache_key] = score
            except (ValueError, RuntimeError, KeyError, TypeError, OSError) as error:
                scores[cache_key] = dict(available=False, failure=str(error))
            if capacity is not None:
                scores[cache_key]["normal_lds_capacity"] = capacity
        score = scores[cache_key]
        entry = dict(num_warps=key[0], trial=key[1], materialized_input_sha256=row["materialized_input_sha256"],
                     service_demand_ns=score.get("service_demand_ns") if score["available"] else None,
                     eight_trip_demand_ns=score.get("eight_trip_demand_ns") if score["available"] else None,
                     aggregate_execution_available=score.get("aggregate_execution_available"),
                     failure=score.get("failure"))
        if normal_mode:
            entry["physical_input_sha256"] = fingerprint
        if descriptor_bound:
            entry["normal_lds_capacity"] = score.get("normal_lds_capacity")
            entry["normal_resource_observation"] = observations.get(cache_key)
        result["scores"].append(entry)
        branches.append(dict(num_warps=key[0], report=dict(trials=[
            dict(trial=key[1], ir_legal=True, structural_score=score)])))
    result["seed_replays"] = 0 if normal_mode else len(scores)
    if normal_mode:
        result.update(normal_scores=normal_scores, baseline_physical_input_sha256=physical_input_identity(baseline))
    identities = {candidate_key(row): (row.get("normal_ttgir_sha256") if descriptor_bound
                                      else physical_input_identity(row)) for row in rows}
    event_rows = {(row["num_warps"], row["trial"]): row for row in rows}
    projected_evidence = {}
    ordinary_conversion_sites = {}
    result["exchange_projections_inspected"] = 0

    def inspect(warps, trial):
        return footprints[identities[(warps, trial)]]

    def inspect_exchange(warps, trial):
        row = event_rows[warps, trial]
        fingerprint = physical_input_identity(row, scored=True)
        if fingerprint is None:
            raise ValueError("missing frozen collective exchange projection")
        cache_key = identities[warps, trial]
        if cache_key not in projected_evidence:
            module = load_normal(row, load_projected, fingerprint) if normal_mode else load_projected(row)
            if not module.verify() or module.get_int_attr("ttg.num-warps") != warps:
                raise ValueError("invalid frozen collective exchange projection")
            if descriptor_bound:
                work, resources = scores[cache_key], footprints[cache_key]
            else:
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
            if normal_mode:
                for fact in (work, plan, facts):
                    bind_normal_fact(module, fingerprint, fact)
            projected_evidence[cache_key] = dict(input_sha256=fingerprint, plan=plan, work=work,
                resources=dict(resources, num_warps=warps), collective_domains=domains,
                conversion_sites=facts["conversion_sites"])
            result["exchange_projections_inspected"] += 1
        return dict(projected_evidence[cache_key],
                    load_ordinary_conversion_sites=lambda: inspect_ordinary_conversions(row))

    def inspect_ordinary_conversions(row):
        fingerprint = physical_input_identity(row)
        if fingerprint not in ordinary_conversion_sites:
            module = load_normal(row, load_ordinary, fingerprint) if normal_mode else load_ordinary(row)
            if digest(module.str_nodebug()) != fingerprint:
                raise ValueError("conversion evidence differs from the frozen materialization")
            fact = json.loads(native.early_collective_supply_facts(module))
            if normal_mode:
                bind_normal_fact(module, fingerprint, fact)
            ordinary_conversion_sites[fingerprint] = fact["conversion_sites"]
        return ordinary_conversion_sites[fingerprint]

    picks, evidence = freeze_native_supply(
        branches, seed_id[0], grid, profiles, inspect,
        shared_traffic=True, admit_physical_ties=True,
        minimum_nominal_speedup=minimum,
        retain_admission=True, inspect_exchange=inspect_exchange, reference_trial=seed_id[1])
    choice = "traffic-tie-issue"
    proposal, details = picks[choice], evidence[choice]
    if details.get("reason") == "missing-compared-default":
        from ..models.control.cfg_resource_cost import try_cfg_resource_supply

        scoped = try_cfg_resource_supply(source, lineage, baseline, rows, options, grid, native, load_ordinary,
                                         inspect, profiles, minimum)
        if scoped is not None:
            scoped_pick, scoped_details = scoped
            if "shared_control_paths" in scoped_details:
                proposal, details = scoped_pick, scoped_details
            else:
                details["shared_control_paths"] = scoped_details
    if normal_mode:
        for record in [proposal, *details.get("admitted", ())]:
            if record is not None:
                row = event_rows[candidate_key(record)]
                physical = physical_input_identity(row)
                if record["materialized_input_sha256"] != physical:
                    raise ValueError("resource admission differs from frozen Normal TTGIR")
                record.update(materialized_input_sha256=row["materialized_input_sha256"],
                              physical_input_sha256=physical)
        for record in details.get("candidate_admission", ()):
            record["physical_input_sha256"] = physical_input_identity(event_rows[candidate_key(record)])
        if descriptor_bound:
            from ..policy.resource_review import review_pairs
            from ..policy.decision import active
            from ..policy.joint_evidence import observe_issue_rounds
            if active(event_report) and seed_id in identities:
                for rec in details.get("candidate_admission", ()):
                    member = candidate_key(rec)
                    if member in identities and member[0] < seed_id[0]:
                        observe_issue_rounds(rec, baseline, event_rows[member],
                                             scores[identities[seed_id]], scores[identities[member]])
            review_pairs(event_report, details.get("candidate_admission", ()), result["scores"], event_rows,
                         seed_id, inventories, grid, profiles, minimum, payload=payload)
    result.update(proposal=proposal, admitted=details.get("admitted", []), evidence=details,
                  decision="resource-candidate-qualified" if proposal else details.get(
                      "reason", "resource-no-qualified-advantage"))
    return result


@dataclass(frozen=True)
class FrozenSeedProjection:
    raw_sha256: str
    fixed_program_sha256: str
    trial: dict
    trace: Path


def visible_budget_fields(stages, options, trial, raw_sha256):
    """Read a canonical visibility layer from this raw candidate's prefix receipt."""
    if not stages or not options.layout_wave_budget:
        return {}
    k, x = options.layout_wave_budget
    receipt = stages.get((options.num_warps, trial))
    if receipt is None or receipt[0] != raw_sha256 or trial > x:
        return {}
    stage = receipt[1]
    if type(stage) is not int or not 0 <= stage <= k or (stage == 0) != (trial == 0):
        return {}
    return {"first_visible_wave_budget": max(stage, trial)}


def score_frozen_branch(native, parse_module, candidates, trace, options, grid, fixed_sha, address_options,
                        *, defer_calendar=False, frozen_seed_projection=None, frozen_prefix_stages=None):
    """Project the sealed physical candidates one at a time with the unified native ABI."""
    trace.mkdir()
    projection = dict(address_options)
    if defer_calendar:
        projection["unified_projection_only"] = True
    if options.layout_analytic_thread_locality:
        projection["project_thread_locality"] = True
    trials = []
    reused_seed = False
    for index, (path, expected_sha) in enumerate(candidates):
        contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected_sha:
            raise ValueError("frozen raw TTGIR does not match its manifest")
        raw_path = trace / f"candidate-{index}.ttgir"
        raw_path.write_bytes(contents)
        order_fields = visible_budget_fields(frozen_prefix_stages, options, index, expected_sha)
        if (index == 0 and defer_calendar and frozen_seed_projection is not None
                and frozen_seed_projection.fixed_program_sha256 == fixed_sha
                and frozen_seed_projection.raw_sha256 == expected_sha):
            trial = frozen_seed_projection.trial
            projected_sha = trial.get("scored_input_sha256")
            if projected_sha and projected_sha != trial["materialized_input_sha256"]:
                projected = frozen_seed_projection.trace / "scored-candidate-0.ttgir"
                (trace / "scored-candidate-0.ttgir").write_bytes(projected.read_bytes())
            trials.append(_bind_visible_budget(trial.copy(), order_fields))
            reused_seed = True
            continue
        module = parse_module(raw_path)
        if not module.verify() or module.get_int_attr("ttg.num-warps") != options.num_warps:
            raise ValueError("frozen raw TTGIR has an invalid width or module")
        canonical_sha = digest(module.str_nodebug())
        work = trace / f"projection-{index}"
        work.mkdir()
        raw = native.run_early_layout_search(
            module, options.layout_execution_context, options.layout_analytic_profile, grid, fixed_sha,
            trials=1, candidates=1, beam_width=1, allow_profile_assumptions=options.layout_analytic_allow_assumptions,
            trace_path=str(work), unified_analytic_search=True, project_layouts=True,
            hoist_loop_offsets=options.layout_analytic_hoist_loop_offsets, **projection)
        result = json.loads(raw)
        trial, = result["trials"]
        if (result["fixed_program_sha256"] != fixed_sha or result["backend_lowering_calls"]
                or result["ir_committed"] is not False or result["scoring_projection"] != UNIFIED_SCORE_PROJECTION_VERSION
                or trial["trial"] != 0 or trial.get("materialized_input_sha256") != canonical_sha):
            raise ValueError("frozen candidate failed the unified native projection contract")
        projected_sha = trial.get("scored_input_sha256")
        if projected_sha and projected_sha != canonical_sha:
            path = trace / f"scored-candidate-{index}.ttgir"
            (work / "scored-candidate-0.ttgir").replace(path)
        trials.append(_bind_visible_budget(trial | {"trial": index}, order_fields))
    report = dict(fixed_program_sha256=fixed_sha, scoring_projection=UNIFIED_SCORE_PROJECTION_VERSION,
                  backend_lowering_calls=0, ir_committed=False, trials=trials, trials_consumed=len(trials))
    if reused_seed:
        report["preselection_projection_reused"] = True
    return report


def score_search_pool(branches, root, parse_module, options, grid, native, fixed_sha,
                      *, deployment_only=False, calendar_executor=None, parse_calendar_module=None,
                      frozen_seed_scores=(), admission=DEFAULT_ADMISSION, physical=None):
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
            _bind_visible_budget(row, candidate)
            if physical is None and row["input_sha256"]:
                pending.append((row, None if candidate.get("event_score_deferred") else candidate["score"]))
            rows.append(row)

    if physical is not None:
        physical.bind(rows)
        pending = [(row, None) for row in rows if row["physical_input_sha256"]]
        # A projection and a normal suffix can share text without sharing
        # descriptor identity. Never seed this calendar with a prefix receipt.
        frozen_seed_scores = ()

    def read_scored(row, parse):
        if physical is None:
            return load_candidate(root, row, parse, scored=True)
        module = physical.read(row)
        if parse is parse_module:
            return module
        # Never pass an MLIR context between workers.
        return parse(parallel_inputs[candidate_key(row)])

    parallel_inputs = {}
    ordinary_rows = {row["num_warps"]: row for row in rows if row["trial"] == 0}
    exact_seed_scores = {}
    seeded = set()
    for seed in frozen_seed_scores:
        ordinary = ordinary_rows.get(seed["num_warps"])
        if (ordinary is None or not seed["input_sha256"]
                or any(seed[key] != ordinary[key] for key in ("input_sha256", "materialized_input_sha256"))):
            continue
        for scenario in seed["scenarios"]:
            key = (seed["input_sha256"], scenario["profile_sha256"])
            if seed.get("deferred_only"):
                if (deployment_only and scenario["task_budget"] == evaluator.task_budget
                        and "calendar_demand_pruned" not in scenario):
                    exact_seed_scores[key] = scenario
            elif scenario["predicted_ns"] is not None and not scenario["failure"]:
                evaluator.cache[key] = scenario
                seeded.add(key)

    def evaluate(row, nominal, *, parse=parse_module, limits=()):
        if exact_seed_scores:
            for _, profile_sha, _ in evaluator.profiles:
                key = (row["input_sha256"], profile_sha)
                scenario = exact_seed_scores.get(key)
                if scenario is None or key in evaluator.cache:
                    continue
                # A verified exact price is also evidence that a seed
                # misses the cutoff; do not rerun it merely to prune it.
                if limits and not valid_cost(scenario["predicted_ns"]):
                    continue
                evaluator.cache[key] = scenario
                seeded.add(key)
        row["scenarios"] = evaluator.evaluate(
            lambda: read_scored(row, parse), row["input_sha256"], nominal,
            limits=limits)
        if nominal is None and row["scenarios"]:
            row["failure"] = row["scenarios"][0]["failure"]

    parallel_projections = 0
    if deployment_only:
        # A single priced default scenario can still rule out a candidate.
        # A missing default scenario has no cutoff; other sources may supply
        # evidence only if every available event comparison remains open.
        default = next(((row, nominal) for row, nominal in pending
                        if (row["num_warps"], row["trial"]) == (options.num_warps, 0)), None)
        # Only in the bound Normal walk with no prefix or cutoff can the
        # reference run beside challengers. Use the existing isolated workers
        # and put it first, even if there is a duplicate Normal fingerprint.
        parallel_default = (default is not None and physical is not None
                            and getattr(evaluator, "policy", None) == UNIFIED_V2
                            and calendar_executor is not None and len(pending) > 1)
        if default is not None and not parallel_default:
            evaluate(*default)
        comparable = (default is not None and bool(default[0]["scenarios"]) and
                      any(valid_cost(case["predicted_ns"]) for case in default[0]["scenarios"]))
        # A one-sided score may still retain local evidence. With experimental
        # providers, neither a T0 time nor an unfinished calendar establishes
        # applicability. Evaluate both sides under the unchanged task budget.
        paired_walk = getattr(evaluator, "policy", None) and default is not None
        if comparable or paired_walk:
            baseline = default[0]
            limits = () if paired_walk else tuple(admission.calendar_limit_ns(case["predicted_ns"])
                                                  for case in baseline["scenarios"])
            comparable = True
            deferred = {}
            walk = ([default] + [pair for pair in pending if pair[0] is not baseline]
                    if parallel_default else pending)
            for row, nominal in walk:
                if row is baseline and not parallel_default:
                    continue
                if calendar_executor is None:
                    evaluate(row, nominal, limits=limits)
                else:
                    key = row.get("normal_ttgir_sha256", row["input_sha256"])
                    if physical is not None and key not in deferred:
                        path = root / f"calendar-normal-w{row['num_warps']}-t{row['trial']}.ttgir"
                        path.write_text(str(physical.read(row)))
                        parallel_inputs[candidate_key(row)] = path
                    deferred.setdefault(key, []).append((row, nominal))
            if deferred:
                # Every cutoff depends only on the priced compiler default.
                # Each worker owns the cache keys of an isolated projection.
                futures = [
                    (work, calendar_executor.submit(evaluate, *work[0], parse=parse_calendar_module, limits=limits))
                    for work in deferred.values()
                ]
                parallel_projections = len(futures)
                for work, future in futures:
                    future.result()
                    first = work[0][0]
                    for row, nominal in work[1:]:
                        row["scenarios"] = first["scenarios"]
                        if nominal is None and row["scenarios"]:
                            row["failure"] = row["scenarios"][0]["failure"]
    else:
        comparable = True
        for row, nominal in pending:
            evaluate(row, nominal)
    # The pool, Normal suffixes, calendar runs and producer prices are frozen.
    # Rerun no search and never use a relaxed setting in legacy modes.
    if physical is not None and getattr(evaluator, "policy", None) == UNIFIED_V2:
        from ..core.cost import DIRECTION_ADMISSION
        admission = DIRECTION_ADMISSION
    report = freeze_pool(rows, options.num_warps, evaluator,
                         lambda row: read_scored(row, parse_module), policy=admission)
    if physical is not None and getattr(evaluator, "policy", None) == UNIFIED_V2:
        from ..policy.qualification import collect_changed_services, collect_domains

        def recheck(base, row, threshold):
            return event_evidence(base, row, evaluator, lambda r: read_scored(r, parse_module), admission=threshold)

        collect_domains(report, recheck)
        endpoint = getattr(evaluator, "changed_service_endpoint", None)
        if endpoint is not None:
            def compare_changed(base, row, old, new):
                raw_left = endpoint(base, old, lambda r: read_scored(r, parse_module), upper=False)
                raw_right = endpoint(row, new, lambda r: read_scored(r, parse_module), upper=True)
                return changed_memory_service.compare(raw_left, raw_right)

            collect_changed_services(report, compare_changed)
    if getattr(evaluator, "empty_trace_reuses", None):
        report["empty_capacity_trace_reuse"] = sorted(evaluator.empty_trace_reuses)
    if getattr(evaluator, "capacity_reuses", None):
        report["empty_capacity_schedule_reuse"] = sorted(evaluator.capacity_reuses)
    if parallel_projections:
        report["parallel_calendar_projections"] = parallel_projections
    if seeded:
        consumed = {(row["input_sha256"], scenario["profile_sha256"])
                    for row in rows for scenario in row["scenarios"]}
        report["preselection_scores_reused"] = len(seeded & consumed)
    if not comparable:
        report["event_calendar_candidates_skipped"] = len(pending) - int(default is not None)
    report["unified_task_budget"] = evaluator.task_budget
    if getattr(evaluator, "policy", None):
        report["layout_opt_policy"] = evaluator.policy
    if options.layout_analytic_project_layouts:
        report["unified_scoring_projection"] = UNIFIED_SCORE_PROJECTION_VERSION
    if price_inventory_mode():
        try:
            _attach_pool_prices(report, "unified", rows,
                                lambda row: read_scored(row, parse_module), evaluator)
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            report["unified_price_keys_failure"] = str(error)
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
    report = freeze_pool(rows, options.num_warps, evaluator, parse_module)
    report["unified_task_budget"] = evaluator.task_budget
    if collect_price_keys:
        _attach_pool_prices(report, "unified", rows, parse_module, evaluator)
    return report

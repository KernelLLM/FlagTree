"""Fixed-TTIR analytic layout/warp search with a frozen backend eligibility order."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache, partial
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from ..config.analytic import (
    SERVICE_PROFILE_MAX_BYTES, READ_WINDOW_SCENARIOS, READ_WINDOW_FIELDS, validate_comparison_payloads,
    validate_composition_profiles, read_window_option, without_read_window, validate_read_window_profiles,
    masked_vmem_option, validate_masked_vmem_profiles, validate_compact_profiles, UNIFIED_DISABLED_OPTIONS,
    validate_read_window_review_profiles, unified_deployment, validate_resource_fallback_profile,
    bind_analytic_options, price_inventory_mode,
)
from ..core.identity import digest, fixed_program_identity
from ..core.profiles import (
    STAGE, MODEL_VERSION, OWNERSHIP_MODEL_VERSION, DEFAULT_ADVANTAGE_RATIO, BUFFER_COMPOSITION_LIMIT,
    BUFFER_READ_WINDOW_LIMIT, BW1000_LAUNCH_FLOOR_NS, model_version_for, unified_event_profile,
    unified_profile_set, bundled_layout_price, read_window_is_eligible, absolute_score,
)
from ..config.width_domain import canonical_num_warps,divide_budget
from ..models.matrix.mmac_ranking import apply_measured_mmac_windows
from ..scheduling.issue_supply import SUPPLY_DEPLOYMENTS, freeze_native_supply

BUFFER_COMPACT_MASK_LIMIT = 'buffer-compact-mask-composition'
MASKED_VMEM_LIMITS = frozenset({BUFFER_COMPACT_MASK_LIMIT, BUFFER_COMPOSITION_LIMIT,
    'buffer-mixed-resident-cta-windows', 'buffer-grouped-predicate-scenario-unvalidated',
    'runtime-scalar-bf16-mask-scenario-unvalidated'})
_BUFFER_WINDOW_OPS = re.compile(
    r'^[ \t]*(buffer_(?:load|store)_\w+|s_waitcnt(?:_vmcnt)?\b[^\n]*\bvmcnt\(\d+\))(?=[ \t]|$)', re.M)
# Predeclared for the BW1000 independent whole-kernel holdout.
COMPOSITION_ADVANTAGE = 1.25


def scalar_window_matches(assembly, expected):
    """Verify the first physical read burst after the early ranking is frozen."""
    scratch = re.findall(r'^[ \t]*\.amdhsa_private_segment_fixed_size[ \t]+(\d+)', assembly, re.M)
    if scratch != ['0']:
        return False
    ops = _BUFFER_WINDOW_OPS.findall(assembly)
    first_buffer = next((i for i, op in enumerate(ops) if op.startswith('buffer_')), len(ops))
    window = ops[first_buffer:first_buffer + expected]
    after = first_buffer + expected
    return window == ['buffer_load_dword'] * expected and after < len(ops) and ops[after].startswith('s_waitcnt')


def whole_wave_masks(values):
    full_wave = (1 << 64) - 1
    return bool(values) and all(int(mask, 16) in (0, full_wave) for mask in values)


def masked_vmem_is_eligible(score):
    reasons = set(score.get('deployment_ineligible_reasons', ()))
    if (score.get('deployment_ineligible_reason') not in reasons or not reasons <= MASKED_VMEM_LIMITS):
        return False
    scope = score.get('masked_vmem_read_write_scope', {})
    if (scope.get('read_write_storage_disjoint') is not True or
            scope.get('ordered_header_scalar_and_terminal_writes') is not True or
            not 320 <= score.get('grid_ctas', 0) <= 1040 or
            not 0 < scope.get('max_header_buffer_reads_per_cta', 0) <= 3 or
            not 0 < scope.get('max_output_buffer_writes_per_cta', 0) <= 2 or
            not 0 < scope.get('max_scalar_reads_per_cta', 0) <= 8):
        return False
    group = score.get('buffer_grouped_predicate', {})
    scalar = score.get('runtime_scalar_bf16_mask', {})
    if (group.get('group_lanes') != 8 or group.get('active_groups') != 2 or
            group.get('proved_matching_load_instances') != group.get('load_instances') or
            not group.get('load_instances') or scalar.get('scenario') != 'active' or
            scalar.get('proved_matching_dispatches') != scalar.get('wave_dispatches') or
            not scalar.get('wave_dispatches')):
        return False
    waves = score.get('num_warps')
    if waves not in (1, 2, 4, 8):
        return False
    batches = score.get('buffer_concurrency', {}).get('batches', ())
    if not batches:
        return False
    for batch in batches:
        if batch.get('packets') != 1 or batch.get('active_ctas_per_cu') not in (4, 5, 6, 8, 12, 13):
            return False
        if batch['direction'] == 'store':
            if (batch['lane_bytes'] != 4 or batch['packet_order'] != 'compact-mask' or
                    batch.get('wave_masks') != ['ff'] + ['0'] * (waves - 1)):
                return False
        elif (batch['lane_bytes'] != 2 or batch.get('lane_pattern') != 'full' or
              batch.get('packets_per_stripe') != 1 or batch.get('origin_phase_bytes', 0) != 0):
            return False
        elif batch['packet_order'] == 'address-basis':
            basis = batch.get('address_basis_bytes', ())
            while basis and basis[-1] == 0:
                basis = basis[:-1]
            if basis not in ([2, 4, 8], [2, 4, 8, 16, 32, 64]):
                return False
        elif waves != 1 or batch['packet_order'] != 'wave-major':
            return False
    return True


def masked_vmem_suffix_matches(assembly, scope):
    if re.findall(r'^\s*\.amdhsa_private_segment_fixed_size\s+(\d+)', assembly, re.M) != ['0']:
        return False
    actual = re.findall(r'^\s+((?:buffer|global|flat)_(?:load|store)_\w+)\s', assembly, re.M)
    expected = (['buffer_load_ushort'] * scope['max_header_buffer_reads_per_cta'] +
                ['global_load_ushort'] * scope['max_scalar_reads_per_cta'] +
                ['buffer_store_dword'] * scope['max_output_buffer_writes_per_cta'])
    return actual == expected


def compact_baseline_is_eligible(score):
    if score.get('deployment_ineligible_reason') != BUFFER_COMPACT_MASK_LIMIT:
        return False
    compact = [batch for batch in score.get('buffer_concurrency', {}).get('batches', ())
               if 'wave_masks' in batch]
    return bool(compact) and all(
        batch['packet_order'] == 'compact-mask' and batch['packets'] == 1
        and whole_wave_masks(batch['wave_masks']) for batch in compact
    )


@lru_cache(maxsize=7)
def compact_completion_scenarios(payload):
    """Keep issue costs and test removing excess compact completion delays."""
    result = []
    for directions in (('load',), ('store',), ('load', 'store')):
        profile = json.loads(payload)
        for entry in profile['buffer_concurrency']['compact_cases']:
            if (entry['direction'] in directions and 'address_basis' not in entry
                    and whole_wave_masks(entry['wave_masks'])):
                for point in entry['wave_endpoints']:
                    # The profile reader requires a strictly positive endpoint.
                    point['completion_ns'] = max(point['issue_ns'], 1e-6)
        scenario = json.dumps(profile, separators=(',', ':'))
        result.append(scenario)
    return tuple(result)


def composition_advantage(default_scores, candidate_scores):
    fastest_default = min(default_scores) + BW1000_LAUNCH_FLOOR_NS
    slowest_candidate = max(candidate_scores) + BW1000_LAUNCH_FLOOR_NS
    return fastest_default / slowest_candidate


def freeze_ranking(branches,initial,profile_sha,context_sha,fixed_sha,model_version=MODEL_VERSION):
    ranked=[]
    for branch in branches:
        report=branch.get('report',{})
        if not report.get('available'):continue
        if (report.get('active_scorer')!='early-analytic' or report.get('fallback_allowed') is not False or
            report.get('fixed_program_sha256')!=fixed_sha or report.get('ir_committed') is not True):
            raise ValueError('invalid native analytic search contract')
        for row in report['trials']:
            if not row['model_supported']:continue
            if not row['ir_legal'] or row['backend_compilable'] is not None:
                raise ValueError('analytic ranking already contains backend feedback')
            score = row['score']
            entry = dict(num_warps=branch['num_warps'], trial=row['trial'],
                         predicted_ns=absolute_score(score, profile_sha, context_sha, model_version),
                         input_sha256=score['input_sha256'])
            if reason := score.get('deployment_ineligible_reason'):
                entry['deployment_ineligible_reason'] = reason
            if read_window_is_eligible(score):
                entry['buffer_read_window'] = score['buffer_read_window']
            if masked_vmem_is_eligible(score):
                entry['masked_vmem_read_write_scope'] = score['masked_vmem_read_write_scope']
            if original := row.get('materialized_input_sha256'):
                entry['materialized_input_sha256'] = original
            ranked.append(entry)
    ranked.sort(key=lambda row:(row['predicted_ns'],row['num_warps']!=initial,row['num_warps'],row['trial']))
    payload=json.dumps(ranked,sort_keys=True,separators=(',',':'),allow_nan=False)
    return ranked,digest(payload)


def freeze_service_demand(branches, initial, profile_sha, context_sha, fixed_sha):
    ranked = []
    for branch in branches:
        native = branch.get("report", {})
        for trial in native.get("trials", []):
            score = trial.get("structural_score", {})
            if not score.get("available"):
                continue
            cost = score.get("service_demand_ns")
            repeated = score.get("eight_trip_demand_ns")
            if (not trial["ir_legal"] or trial["backend_compilable"] is not None or
                    native.get("fixed_program_sha256") != fixed_sha or
                    native.get("backend_lowering_calls") != 0 or score.get("deployment_eligible") is not False or
                    score.get("method") not in {"hcu-early-service-demand-v1",
                                                "hcu-early-service-demand-v1+wave-exposure-v1"} or
                    score.get("profile_payload_sha256") != profile_sha or
                    score.get("execution_context_sha256") != context_sha or
                    not all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in (cost, repeated))):
                raise ValueError("invalid structural service demand contract")
            ranked.append(dict(num_warps=branch["num_warps"], trial=trial["trial"],
                               input_sha256=score["input_sha256"],
                               materialized_input_sha256=trial.get("materialized_input_sha256", score["input_sha256"]),
                               service_demand_ns=cost, eight_trip_demand_ns=repeated))
    ranked.sort(key=lambda r: (r["service_demand_ns"], r["num_warps"] != initial, r["num_warps"], r["trial"]))
    return ranked


def take_validated_stage(stages, name, source):
    """Consume a validated output only for its original stage input."""
    if not stages:
        return None
    expected, output = stages.pop(name, (None, None))
    if expected is not None and (source is expected if name == 'llir' else source == expected):
        return output
    stages.clear()
    return None


def comparison_scores(native, module, options, grid, profiles, *, default_composition=False,
                      read_window=False, compact_baseline=False, masked_vmem=False, executor=None, parse_module=None):
    context_sha = digest(options.layout_execution_context)

    def score(profile):
        payload, version, sha = profile
        candidate = parse_module() if parse_module is not None else module
        report = json.loads(native.score_early_layout(
            candidate, options.layout_execution_context, STAGE, payload, grid,
            options.layout_analytic_allow_assumptions))
        reason = report.get('deployment_ineligible_reason')
        supported = (compact_baseline_is_eligible(report) if compact_baseline else
                     masked_vmem_is_eligible(report) if masked_vmem else
                     read_window_is_eligible(report) if read_window else
                     not reason or (default_composition and reason == BUFFER_COMPOSITION_LIMIT))
        if not report.get('score_available') or not supported:
            return None
        return absolute_score(report, sha, context_sha, version)

    return list(map(score, profiles) if executor is None else executor.map(score, profiles))


def search_analytic_layouts(source,metadata,options,backend_cls,*,rank_only=False,
                            validated_stages=None, structural_beam_only=False, ordinary_prefix=False, _preflight=False,
                            frozen_candidates=None, on_frozen_scores=None, parallel_frozen_calendar=False,
                            frozen_seed_scores=(), frozen_seed_projections=None, frozen_normal=None,
                            frozen_prefix_stages=None, frozen_matrix_axes=(), frozen_lineage=None,
                            frozen_conversion_axes=(), frozen_local_reductions=(),
                            frozen_normal_identity=None, secondary=None):
    """Run production beam search. Experiments can stop at the ranking boundary."""

    from triton._C.libtriton import ir,hcu,passes
    from triton.backends.compiler import GPUTarget
    from triton.runtime._layout_model_context import parse_context
    from triton.runtime.errors import HSACOError
    if not hasattr(hcu,'run_early_layout_search'):raise RuntimeError('native early analytic search binding unavailable')
    context=parse_context(options.layout_execution_context);grid=context['grid']
    if grid is None:raise ValueError('analytic search requires the actual bound grid')
    unified = options.layout_analytic_deployment == "unified"
    if frozen_candidates is not None and (not unified or not options.layout_analytic_project_layouts):
        raise ValueError("frozen candidates require unified scoring with native projections")
    if unified:
        primary, *scenarios = unified_profile_set(
            options.layout_analytic_profile, options.layout_analytic_comparison_profiles)
        options = replace(options, layout_analytic_profile=primary,
                          layout_analytic_comparison_profiles=tuple(scenarios))
    route = None
    sector_payload = getattr(options, "layout_analytic_sector_prices", "")
    collective_fallback = getattr(options, "layout_analytic_collective_fallback", False) and not rank_only
    mmac_fallback = getattr(options, "layout_analytic_mmac_fallback", False) and not rank_only
    mmac_issue_supply = getattr(options, "layout_analytic_mmac_issue_supply", "")
    loop_exchange = getattr(options, "layout_analytic_loop_exchange", False) and not rank_only
    sector_issue_supply = getattr(options, "layout_analytic_sector_issue_supply", "")
    wave_pair = getattr(options, "layout_analytic_wave_pair", False) and not rank_only
    sector_route = False
    if options.layout_analytic_fallback_profile:
        fallback = options.layout_analytic_fallback_profile
        admit_ties = options.layout_analytic_fallback_ties
        strict = replace(options, layout_analytic_fallback_profile="", layout_analytic_fallback_ties=False,
                         layout_analytic_sector_prices="", layout_analytic_collective_fallback=False,
                         layout_analytic_mmac_fallback=False, layout_analytic_mmac_issue_supply="", layout_analytic_loop_exchange=False, layout_analytic_sector_issue_supply="", layout_analytic_wave_pair=False)
        probe_options = replace(strict, layout_num_warps=(strict.num_warps,), layout_analytic_trials=1,
                                layout_analytic_candidates=1, layout_analytic_beam=1)
        probe = search_analytic_layouts(source, {}, probe_options, backend_cls, rank_only=True, _preflight=True)
        if probe["backend_lowering_calls_during_ranking"] or any(
                row["trial"] != 0 or row["num_warps"] != options.num_warps for row in probe["frozen_ranking"]):
            raise ValueError("calibrated default feasibility probe violated its one-layout contract")
        calibrated = bool(probe["frozen_ranking"])
        fallback_choice = "traffic-tie-issue" if admit_ties else "traffic-issue"
        route = dict(policy="calibrated-default-else-common-traffic-ties-v1" if admit_ties else
                     "calibrated-default-else-common-traffic-v1", structural_policy=fallback_choice,
                     path="calibrated" if calibrated else "common-traffic",
                     probe_status=probe["branches"][0]["status"], probe_trials=probe["trials_consumed"],
                     initial_num_warps=options.num_warps, probe_ranking_sha256=probe["frozen_ranking_sha256"],
                     calibrated_profile_sha256=digest(strict.layout_analytic_profile),
                     structural_profile_sha256=digest(fallback))
        if sector_payload:
            from ..policy.sector_search import seed_probe
            flags = seed_probe(source,strict,backend_cls,grid,require_buffer_mapping=collective_fallback)
            sector_route = any(flags.values())
            route.update(sector_seed_probes=flags, sector_probe_trials=len(flags),
                         sector_prices_sha256=digest(sector_payload))
            if sector_route:
                route.update(path="projected-sector", structural_policy="projected-sector")
        options = strict if calibrated and not sector_route else replace(
            strict, layout_analytic_profile=fallback, layout_analytic_deployment=fallback_choice,
            layout_analytic_allow_assumptions=True, layout_analytic_project_layouts=False,
            layout_analytic_hoist_loop_offsets=True, layout_analytic_thread_locality=False,
            layout_analytic_buffer_composition=False, layout_analytic_compact_mask=False,
            layout_analytic_masked_vmem=False, layout_analytic_buffer_read_window=False,
            layout_analytic_comparison_profiles=())
    choices=options.layout_num_warps or (options.num_warps,)
    if frozen_candidates is None:
        budgets=divide_budget(options.layout_analytic_trials,choices)
    else:
        if set(frozen_candidates) != set(choices) or any(not rows for rows in frozen_candidates.values()):
            raise ValueError("frozen candidates must cover every registered warp count")
        budgets = {warps: len(frozen_candidates[warps]) for warps in choices}
        if sum(budgets.values()) != options.layout_analytic_trials:
            raise ValueError("frozen candidate count differs from the trial budget")
    profile_sha=digest(options.layout_analytic_profile);context_sha=digest(options.layout_execution_context)
    structural_model = json.loads(options.layout_analytic_profile).get("structural_service_demand")
    if unified and structural_model:
        raise ValueError("unified scoring requires an event profile")
    if structural_model == "rank-only-v2-mmac" and not rank_only:
        raise ValueError("measured MMAC structural windows require an explicit ranking-only experiment")
    model_version = model_version_for(options.layout_analytic_profile)
    supply_policy = options.layout_analytic_deployment in SUPPLY_DEPLOYMENTS
    if supply_policy:
        ordinary_prefix = structural_beam_only = True
    if structural_beam_only and not rank_only and not supply_policy:
        raise ValueError('structural beam experiments stop at the frozen ranking')
    ttir=str(source)
    fixed, fixed_sha = fixed_program_identity(ttir, options, grid)
    report=dict(schema='early-analytic-warp-search-v1',available=False,initial_num_warps=options.num_warps,
        profile_payload_sha256=profile_sha,fixed_program_sha256=fixed_sha,fixed_program=fixed,
        total_trial_budget=options.layout_analytic_trials,branches=[],backend_attempts=[],
        timing_used_for_selection=False,learned_model_used=False,
        fallback_allowed=not rank_only)
    dump=os.environ.get('FLAGTREE_LAYOUT_TUNING_DUMP','');trace=os.environ.get('FLAGTREE_LAYOUT_TUNING_TRACE','')
    if _preflight:
        dump = trace = ""
    if route:
        report["analytic_route"] = route
    if frozen_lineage is not None:
        members = {w: [raw_sha for _, raw_sha in rows] for w, rows in frozen_candidates.items()}
        if (frozen_lineage["policy"] != "verified-ordinary-wave-layout-variants-v1"
                or digest(ttir) != frozen_lineage["source_sha256"]
                or context_sha != frozen_lineage["context_sha256"] or members != frozen_lineage["members"]):
            raise ValueError("frozen layout candidates differ from the verified common source")
        report["frozen_logical_lineage"] = frozen_lineage | {
            "fixed_program_sha256": fixed_sha, "layout_only": True,
        }
    late_service_directory = (os.environ.get("TRITON_HCU_LAYOUT_LATE_SERVICE_DIAGNOSTIC")
                              if unified and not _preflight and not rank_only else None)

    started=time.perf_counter()
    defer_calendar = (unified and options.layout_analytic_project_layouts and not rank_only
                      and not trace and not dump
                      and os.environ.get("FLAGTREE_EARLY_ANALYTIC_PARALLEL_SCORING") != "1"
                      and price_inventory_mode() != "1")
    parallel = os.environ.get('FLAGTREE_EARLY_ANALYTIC_PARALLEL_SCORING') == '1'
    parallel_calendar = parallel_frozen_calendar and defer_calendar
    workers = ThreadPoolExecutor(max_workers=4) if parallel or parallel_calendar else nullcontext()
    with tempfile.TemporaryDirectory(prefix='triton-early-analytic-') as temporary, workers as executor:
        root=Path(trace) if trace else Path(temporary)/'candidates';root.mkdir(parents=True,exist_ok=True)
        ttir_file=Path(temporary)/'fixed.ttir';ttir_file.write_text(ttir+'\n')
        branch_options = {warps: replace(options, num_warps=warps, layout_num_warps=()) for warps in choices}
        branch_metadata = {warps: dict(metadata, num_warps=warps) for warps in choices}
        context_backend = (backend_cls(GPUTarget('hip', options.arch, options.warp_size))
                           if parallel or parallel_calendar else None)

        def parse_module(path, *, isolated=False):
            if isolated:
                context = ir.context()
                ir.load_dialects(context)
                context_backend.load_dialects(context)
            else:
                context = source.context
            module = ir.parse_mlir_module(str(path), context)
            module.context = context
            return module

        from ..context import SearchContext
        from ..report import bind_report

        run = SearchContext(source, options, grid, backend_cls, metadata, report, fixed_sha, started,
                            root, ttir_file, parse_module, branch_options, frozen_normal, frozen_normal_identity)
        persist = bind_report(run, unified=unified, rank_only=rank_only, preflight=_preflight, dump=dump,
                              late_service_directory=late_service_directory, isolated=context_backend is not None)

        def evaluate_branch(warps):
            begin=time.perf_counter();row=dict(num_warps=warps,trial_budget=budgets[warps],status='starting')
            opts = branch_options[warps]
            if frozen_candidates is not None:
                from ..scheduling.evaluator import score_frozen_branch
                from ..core.physical import normal_policy
                native = score_frozen_branch(
                    hcu, lambda path: parse_module(path, isolated=parallel), frozen_candidates[warps],
                    root / f"warps-{warps}", opts, grid, fixed_sha, backend_cls._layout_address_options(opts),
                    defer_calendar=(defer_calendar or (frozen_normal is not None and frozen_normal_identity is not None
                                                       and normal_policy(opts))),
                    frozen_prefix_stages=frozen_prefix_stages,
                    frozen_seed_projection=(frozen_seed_projections or {}).get(warps))
                return row | dict(status="evaluated", report=native, analysis_seconds=time.perf_counter() - begin)
            try:
                module = parse_module(ttir_file, isolated=parallel)
                if ordinary_prefix or unified:
                    backend_cls.make_ttgir_layout_prefix(module, opts, prepare_addresses=False)
                else:
                    backend_cls.make_ttgir_layout_prefix(module, opts)
                projection = {}
                if unified:
                    projection["unified_analytic_search"] = True
                if defer_calendar:
                    projection["unified_projection_only"] = True
                if structural_beam_only:
                    projection["structural_beam_only"] = True
                if structural_model == "rank-only-v2-mmac":
                    projection["structural_mmac_compile_options"] = (
                        opts.kpack, opts.matrix_instr_nonkdim, opts.mmac_layout_force, opts.num_stages)
                if options.layout_analytic_project_layouts:
                    projection.update(project_layouts=True,
                                      hoist_loop_offsets=options.layout_analytic_hoist_loop_offsets,
                                      **backend_cls._layout_address_options(options))
                    if options.layout_analytic_thread_locality:
                        projection['project_thread_locality'] = True
                native=json.loads(hcu.run_early_layout_search(module,options.layout_execution_context,
                    options.layout_analytic_profile,grid,fixed_sha,trials=budgets[warps],
                    candidates=options.layout_analytic_candidates,beam_width=options.layout_analytic_beam,
                    allow_profile_assumptions=options.layout_analytic_allow_assumptions,
                    trace_path=str(root/('warps-'+str(warps))),
                    **projection))
                status = 'scored' if native['available'] else 'unsupported'
                if unified and native['available']:
                    status = 'evaluated'
                if structural_beam_only and any(t.get('structural_score', {}).get('available')
                                                for t in native.get('trials', [])):
                    status = 'structurally-scored'
                row.update(status=status, report=native)
            except (ValueError,RuntimeError) as error:row.update(status='early-rejected',reason=str(error))
            row['analysis_seconds'] = time.perf_counter() - begin
            return row

        if not parallel:
            report['branches'] = list(map(evaluate_branch, choices))
        else:
            # Launch branches with more potential wave work first. Consume
            # results in canonical warp order so ties and traces stay stable.
            work_order = sorted(choices, key=lambda warps: budgets[warps] * warps, reverse=True)
            futures = {warps: executor.submit(evaluate_branch, warps) for warps in work_order}
            report['branches'] = [futures[warps].result() for warps in choices]
        if unified:
            from ..evaluation import evaluate_pool

            cost_pool = evaluate_pool(
                run, rank_only=rank_only, secondary=secondary, defer_calendar=defer_calendar,
                calendar_executor=executor if parallel_calendar else None,
                frozen_seed_scores=frozen_seed_scores, frozen_matrix_axes=frozen_matrix_axes)
            ranked = report["frozen_ranking"]
            ranking_sha = report["frozen_ranking_sha256"]
        else:
            ranked,ranking_sha=freeze_ranking(report['branches'],options.num_warps,profile_sha,context_sha,fixed_sha,model_version)
        report.update(frozen_ranking=ranked,frozen_ranking_sha256=ranking_sha,
            all_early_scores_finished=True,backend_lowering_calls_during_ranking=0,
            trials_consumed=sum(b.get('report',{}).get('trials_consumed',0) for b in report['branches']))
        if on_frozen_scores is not None:
            on_frozen_scores(report)
        if structural_model in {"rank-only-v1", "rank-only-v2-mmac"}:
            structural = freeze_service_demand(report["branches"], options.num_warps, profile_sha, context_sha, fixed_sha)
            if structural_model == "rank-only-v2-mmac":
                scores = {(branch["num_warps"], row["trial"]): row.get("structural_score", {})
                          for branch in report["branches"] for row in branch.get("report", {}).get("trials", [])
                          if row.get("ir_legal")}
                structural, report["mmac_window_pool"] = apply_measured_mmac_windows(
                    structural, scores, options.num_warps)
            report["frozen_structural_ranking"] = structural
            report["frozen_structural_ranking_sha256"] = digest(json.dumps(structural, sort_keys=True, separators=(",", ":"),
                                                                          allow_nan=False))
        if report['trials_consumed']>options.layout_analytic_trials:raise RuntimeError('analytic global trial budget exceeded')
        sector_work = {} if collective_fallback and sector_route else None
        if supply_policy:
            def load_ownership(warps, trial):
                module = parse_module(root / f"warps-{warps}" / f"candidate-{trial}.ttgir")
                return json.loads(hcu.early_wave_supply_resources(module))
            supply_picks, supply_evidence = freeze_native_supply(
                report["branches"], options.num_warps, grid, json.loads(options.layout_analytic_profile),
                load_ownership, shared_traffic=options.layout_analytic_deployment.startswith("traffic-"),
                admit_physical_ties=options.layout_analytic_deployment.startswith("traffic-tie-"))
            if sector_route:
                from ..policy.sector_search import choose, validate_prices
                def load_sector(warps, trial):
                    return (parse_module(root / f"warps-{warps}" / f"candidate-{trial}.ttgir"),
                            branch_options[warps])
                chosen, evidence = choose(structural, options.num_warps, grid, options.layout_analytic_profile,
                                          validate_prices(sector_payload), load_sector, projected_work=sector_work,
                                          require_buffer_mapping=collective_fallback, issue_supply=sector_issue_supply)
                report["sector_selection"] = evidence
                supply_picks["projected-sector"] = chosen
            report.update(wave_supply_policy=options.layout_analytic_deployment, wave_supply_choices=supply_picks,
                          wave_supply_scenarios=supply_evidence, beam_parent_objective="pre-exposure-service-demand",
                          materialization_prefix="ordinary-before-optimize-thread-locality")
        if rank_only:
            report['ranking_only'] = True
            report['elapsed_seconds'] = time.perf_counter() - started
            persist()
            return report

        default_options = replace(options, layout_num_warps=(), layout_analytic_profile='', layout_analytic_deployment='guarded',
                                  layout_analytic_resource_fallback_profile='', layout_analytic_r17_special_prices='',
                                  layout_analytic_read_window_review_profiles=(),
                                  layout_analytic_allow_assumptions=False,
                                  layout_analytic_project_layouts=False,
                                  layout_analytic_hoist_loop_offsets=True,
                                  layout_analytic_thread_locality=False,
                                  layout_analytic_buffer_composition=False,
                                  layout_analytic_compact_mask=False,
                                  layout_analytic_masked_vmem=False,
                                  layout_analytic_buffer_read_window=False,
                                  layout_analytic_comparison_profiles=())

        def parse_trial(row, *, materialized=False, isolated=False, post_motion=False):
            changed = row.get('materialized_input_sha256')
            prefix = 'scored-candidate' if changed and not materialized else 'candidate'
            expected = changed if changed and materialized else row['input_sha256']
            filename = root / f"warps-{row['num_warps']}" / f"{prefix}-{row['trial']}.ttgir"
            module = parse_module(filename, isolated=isolated)
            if guarded and digest(module.str_nodebug()) != expected:
                raise ValueError('replayed early TTGIR differs from its frozen representation')
            if post_motion:
                pm = ir.pass_manager(module.context)
                passes.ttir.add_triton_licm(pm)
                passes.common.add_canonicalizer(pm)
                passes.common.add_cse(pm)
                pm.run(module, 'compact_early_post_buffer_motion')
                if not module.verify():
                    raise ValueError('early post-conversion projection is invalid')
            return module

        def compare_trial(row, module, profiles, *, default_composition=False, read_window=False,
                          compact_baseline=False, masked_vmem=False, post_motion=False):
            return comparison_scores(
                hcu, module, options, grid, profiles, default_composition=default_composition,
                read_window=read_window, compact_baseline=compact_baseline, executor=executor,
                masked_vmem=masked_vmem,
                parse_module=(lambda: parse_trial(row, isolated=True, post_motion=post_motion))
                if executor is not None else None)

        def lower_to_assembly(module, options, metadata):
            replay_file = Path(temporary) / 'replay.ttgir'
            replay_file.write_text(str(module) + '\n')
            copy = ir.parse_mlir_module(str(replay_file), source.context)
            copy.context = source.context
            llir = backend_cls.make_llir(copy, metadata, options)
            return llir, backend_cls.make_amdgcn(llir, metadata, options)

        from .attempt import try_ordinary_winner as attempt_winner

        try_ordinary_winner = partial(
            attempt_winner, run, default_options=default_options, unified=unified, secondary=secondary,
            lower_to_assembly=lower_to_assembly, validated_stages=validated_stages, persist=persist)
        if unified:
            from ..deployment import deploy_pool

            return deploy_pool(run, cost_pool, default_options, try_ordinary_winner, persist,
                               secondary=secondary, frozen_local_reductions=frozen_local_reductions,
                               frozen_conversion_axes=frozen_conversion_axes)

        default_module, default_validation = None, None
        default_metadata = dict(metadata)

        def choose_collective(rows, load, pool, expand_seeds=None):
            from ..policy.collective_fallback import POLICY, choose
            if not hasattr(hcu, "early_collective_supply_facts"):
                report["collective_selection"] = dict(policy=POLICY, reason="native collective binding unavailable")
                return None
            selected, evidence = choose(rows, options.num_warps, grid, fallback, load,
                                        existing_work=sector_work, expand_seeds=expand_seeds)
            report["collective_selection"] = dict(evidence, pool=pool, additional_beam_calls=0)
            return selected

        def choose_mmac(rows, load, pool, expand_seeds=None):
            from ..models.matrix.mmac_fallback import POLICY, choose
            if not hasattr(hcu, "projected_mmac_replica_facts"):
                report["mmac_selection"] = dict(policy=POLICY, reason="native MMAC binding unavailable")
                return None, POLICY
            selected, evidence = choose(rows, options.num_warps, grid, fallback, load,
                                        existing_work=sector_work, expand_seeds=expand_seeds,
                                        issue_supply=mmac_issue_supply)
            report["mmac_selection"] = dict(evidence, pool=pool, additional_beam_calls=0)
            if selected is not None or not loop_exchange or evidence.get("previous_mmac_choice"):
                return selected, POLICY
            from ..policy.collective_fallback import choose as choose_exchange
            from ..models.exchange.loop_exchange import POLICY as exchange_policy
            selected, evidence = choose_exchange(rows, options.num_warps, grid, fallback, load,
                                                 existing_work=sector_work, expand_seeds=expand_seeds,
                                                 loop_exchange=True)
            report["loop_exchange_selection"] = dict(evidence, pool=pool, additional_beam_calls=0)
            return selected, exchange_policy

        def try_wave_pair(rows, load, pool, expand_seeds=None):
            from ..policy.resident_wave_pair import POLICY, choose_projected

            if not wave_pair or report["backend_attempts"] or report.get("mmac_selection", {}).get("previous_mmac_choice"):
                return None
            if expand_seeds is not None:
                hardware = json.loads(fallback)
                if (options.num_warps == hardware["compute_partitioning"]["count"] and
                        math.prod(grid) <= hardware["hardware_profile"]["resources"]["compute_units"]["value"]):
                    rows = rows + expand_seeds()
            selected, evidence = choose_projected(rows, options.num_warps, grid, fallback, load)
            report["wave_pair_selection"] = dict(evidence, pool=pool)
            if selected is not None:
                return try_ordinary_winner(selected, lambda w,t: load(w,t)[0], selection_policy=POLICY)
            return None

        if supply_policy:
            selected = supply_picks["projected-sector" if sector_route else options.layout_analytic_deployment]
            failure = "no-qualified-supply-advantage"
            def load_ordinary(warps, trial):
                return parse_module(root / f"warps-{warps}" / f"candidate-{trial}.ttgir")

            if selected is not None:
                module = try_ordinary_winner(selected, load_ordinary)
                if module is not None:
                    return module
                failure = "frozen-wave-supply-layout-rejected"
            elif collective_fallback:
                def load_for_projection(warps, trial):
                    return load_ordinary(warps, trial), branch_options[warps]

                selected = choose_collective(structural, load_for_projection, "existing-ordinary-beam")
                if selected is not None:
                    module = try_ordinary_winner(selected, load_ordinary, selection_policy="projected-collective-service-v1")
                    if module is not None:
                        return module
                    failure = "frozen-collective-layout-rejected"
                elif mmac_fallback:
                    selected, selection_policy = choose_mmac(structural, load_for_projection, "existing-ordinary-beam")
                    if selected is not None:
                        module = try_ordinary_winner(selected, load_ordinary,
                                                     selection_policy=selection_policy)
                        if module is not None:
                            return module
                        failure = f"{selection_policy}-layout-rejected" if loop_exchange else "frozen-mmac-layout-rejected"
                    elif report["mmac_selection"].get("issue_supply"):
                        failure = "projected-mmac-issue-supply-reduced"
                if wave_pair and selected is None:
                    module = try_wave_pair(structural, load_for_projection, "existing-ordinary-beam")
                    if module is not None:
                        return module
            report.update(deployment_action="compiler-default", deployed_num_warps=options.num_warps,
                          fallback_reason=failure, elapsed_seconds=time.perf_counter()-started)
            persist()
            return backend_cls.make_ttgir(source, metadata, default_options)

        guarded = options.layout_analytic_deployment == 'guarded'
        candidates = list(enumerate(ranked))
        unavailable = 'no-analytic-score'
        if guarded and ranked:
            # Resource-calendar scores exclude launch overhead. Evaluate the
            # practical speedup threshold on the predicted full launch time.
            launch_floor = (BW1000_LAUNCH_FLOOR_NS if options.arch == 'gfx936' and
                            (options.layout_analytic_buffer_composition or
                             options.layout_analytic_buffer_read_window) else 0.)
            baseline = next((row for row in ranked if
                             row['num_warps'] == options.num_warps and row['trial'] == 0), None)
            guard = dict(policy='normal-suffix-equivalence-v3', threshold=DEFAULT_ADVANTAGE_RATIO,
                         launch_floor_ns=launch_floor, baseline=baseline, checked=False,
                         comparable=False, cases=[])
            composition = (options.layout_analytic_buffer_composition and baseline is not None and
                           baseline.get('deployment_ineligible_reason') == BUFFER_COMPOSITION_LIMIT)
            read_window = (options.layout_analytic_buffer_read_window and baseline is not None and
                           read_window_is_eligible(baseline))
            masked_vmem = bool(options.layout_analytic_masked_vmem and baseline and
                               baseline.get('masked_vmem_read_write_scope'))
            if masked_vmem:
                guard['masked_vmem_read_write_experiment'] = {'advantage': COMPOSITION_ADVANTAGE}
            compact = False
            if (options.layout_analytic_compact_mask and baseline and
                    baseline.get('deployment_ineligible_reason') == BUFFER_COMPACT_MASK_LIMIT):
                native_seed = next(trial['score'] for branch in report['branches']
                                   if branch['num_warps'] == options.num_warps
                                   for trial in branch['report']['trials'] if trial['trial'] == 0)
                compact = compact_baseline_is_eligible(native_seed)
                guard['compact_mask_scenarios'] = dict(baseline_contract=compact)
                if compact:
                    launch_floor = BW1000_LAUNCH_FLOOR_NS
                    guard['launch_floor_ns'] = launch_floor
            if read_window:
                guard['buffer_read_window_experiment'] = dict(
                    launch_floor_ns=launch_floor, advantage=1 / DEFAULT_ADVANTAGE_RATIO,
                    reference='optimistic-default / pessimistic-candidate',
                    assembly_checked_after_ranking=True)
            if composition:
                guard['buffer_composition_experiment'] = dict(
                    launch_floor_ns=BW1000_LAUNCH_FLOOR_NS, advantage=COMPOSITION_ADVANTAGE,
                    reference='optimistic-default / pessimistic-candidate')
            report['default_comparison'] = guard
            if not baseline or baseline['predicted_ns'] <= 0:
                candidates = []
                unavailable = 'unscored-compiler-seed'
            elif (reason := baseline.get('deployment_ineligible_reason')) and not (composition or read_window or compact or masked_vmem):
                candidates = []
                unavailable = reason
            else:
                default_time = baseline['predicted_ns'] + launch_floor
                advantages = [(rank, row) for rank, row in candidates
                              if (row['predicted_ns'] + launch_floor) / default_time < DEFAULT_ADVANTAGE_RATIO]
                candidates = [(rank, row) for rank, row in advantages if
                              (read_window_is_eligible(row) if read_window else
                               bool(row.get('masked_vmem_read_write_scope')) if masked_vmem else
                               not row.get('deployment_ineligible_reason'))]
                unavailable = ('no-deployment-qualified-advantage-over-seed' if advantages and not candidates
                               else 'no-predicted-advantage-over-seed')

        if guarded and candidates:
            # Check the actual normal default after the early ranking freezes.
            # A scored seed is comparable only while its priced IR survives.
            persist()
            default_source = ir.parse_mlir_module(str(ttir_file), source.context)
            default_source.context = source.context
            default_module = backend_cls.make_ttgir(default_source, default_metadata, default_options)
            default_ir = default_module.str_nodebug()
            guard.update(checked=True, seed_ir_sha256=baseline['input_sha256'],
                         default_ir_sha256=digest(default_ir))
            try:
                seed_module = parse_trial(baseline)
                guard['comparable'] = (seed_module.str_nodebug() == default_ir or
                                       hcu.same_scored_layout(seed_module, default_module))
            except (ValueError, RuntimeError) as error:
                guard['seed_replay_failure'] = str(error)
            if not guard['comparable']:
                candidates = []
                unavailable = 'compiler-default-changes-scored-ir'
            else:
                comparisons = options.layout_analytic_comparison_profiles
                if options.layout_analytic_buffer_read_window and not compact:
                    comparisons = (comparisons[:READ_WINDOW_SCENARIOS] if read_window
                                   else comparisons[READ_WINDOW_SCENARIOS:])
                if options.layout_analytic_buffer_composition and not (composition or read_window or compact):
                    comparisons = comparisons[:-1]
                alternate_profiles = [(p, model_version_for(p), digest(p)) for p in comparisons]
                baseline_scores = compare_trial(baseline, seed_module, alternate_profiles,
                                                default_composition=composition, read_window=read_window,
                                                compact_baseline=compact, masked_vmem=masked_vmem)
                guard.update(profiles=[profile_sha, *(sha for _, _, sha in alternate_profiles)],
                             baseline_scores_ns=[baseline['predicted_ns'], *baseline_scores])
                compact_scores = []
                if compact and all(score is not None and score > 0 for score in baseline_scores):
                    profiles = [(payload, model_version_for(payload), digest(payload))
                                for measured in (options.layout_analytic_profile, *comparisons)
                                for payload in compact_completion_scenarios(measured)]
                    compact_scores = compare_trial(baseline, seed_module, profiles, compact_baseline=True)
                    guard['compact_mask_scenarios'].update(
                        profiles=[sha for _, _, sha in profiles], baseline_scores_ns=compact_scores)
                if any(score is None or score <= 0 for score in [*baseline_scores, *compact_scores]):
                    candidates = []
                    unavailable = 'unscored-compiler-seed-in-comparison-profile'
                else:
                    unavailable = 'no-eligible-advantage-over-compiler'
        persist()
        # Supplementary early scores and the backend only filter eligibility.
        # The primary order remains frozen.
        for rank,row in candidates:
            warps=row['num_warps'];opts=branch_options[warps]
            attempt=dict(rank=rank,num_warps=warps,trial=row['trial'],status='compiling')
            try:
                module = parse_trial(row)
                candidate_metadata=dict(branch_metadata[warps])
                if guarded:
                    alternate_scores = compare_trial(row, module, alternate_profiles, read_window=read_window,
                                                     masked_vmem=masked_vmem)
                    ratios = [(row['predicted_ns'] + launch_floor) / default_time]
                    ratios.extend((score + launch_floor) / (reference + launch_floor) if score is not None else None
                                  for score, reference in zip(alternate_scores, baseline_scores, strict=True))
                    check = dict(rank=rank, ratios=ratios)
                    guard['cases'].append(check)
                    if any(ratio is None or ratio >= DEFAULT_ADVANTAGE_RATIO for ratio in ratios):
                        check['status'] = 'no-common-predicted-advantage'
                        continue
                    alternate_projection = None
                    if compact:
                        alternate_projection = parse_trial(row, post_motion=True)
                        projection_ir = alternate_projection.str_nodebug()
                        moved_scores = []
                        if projection_ir != module.str_nodebug():
                            base_profile = (options.layout_analytic_profile, model_version, profile_sha)
                            moved_scores = compare_trial(
                                row, alternate_projection, [base_profile, *alternate_profiles],
                                post_motion=True)
                            check.update(early_post_motion_sha256=digest(projection_ir),
                                         early_post_motion_scores_ns=moved_scores)
                            if any(score is None or score <= 0 for score in moved_scores):
                                check['status'] = 'unscored-early-post-motion-projection'
                                continue
                        advantage = composition_advantage(
                            [baseline['predicted_ns'], *baseline_scores, *compact_scores],
                            [row['predicted_ns'], *alternate_scores, *moved_scores])
                        check['compact_scenario_advantage'] = advantage
                        if advantage <= 1 / DEFAULT_ADVANTAGE_RATIO:
                            check['status'] = 'insufficient-compact-mask-scenario-advantage'
                            continue
                    if composition:
                        advantage = composition_advantage([baseline['predicted_ns'], *baseline_scores],
                                                          [row['predicted_ns'], *alternate_scores])
                        check['composition_advantage'] = advantage
                        if advantage < COMPOSITION_ADVANTAGE:
                            check['status'] = 'insufficient-buffer-composition-advantage'
                            continue
                    if masked_vmem:
                        advantage = min(baseline['predicted_ns'], *baseline_scores) / max(row['predicted_ns'], *alternate_scores)
                        check['masked_vmem_advantage'] = advantage
                        if advantage < COMPOSITION_ADVANTAGE:
                            check['status'] = 'insufficient-masked-vmem-advantage'
                            continue
                    if read_window:
                        advantage = composition_advantage([baseline['predicted_ns'], *baseline_scores],
                                                          [row['predicted_ns'], *alternate_scores])
                        check['read_window_advantage'] = advantage
                        if advantage <= 1 / DEFAULT_ADVANTAGE_RATIO:
                            check['status'] = 'insufficient-buffer-read-window-advantage'
                            continue
                    opts = replace(default_options, num_warps=warps)
                    candidate_ir = module.str_nodebug()
                    if row.get('materialized_input_sha256'):
                        module = parse_trial(row, materialized=True)
                module=backend_cls.make_ttgir_after_layout_slot(module,candidate_metadata,opts)
                if not module.verify() or module.get_int_attr('ttg.num-warps')!=warps:
                    raise ValueError('selected early IR/warp failed verification')
                if guarded:
                    normal_ir = module.str_nodebug()
                    check.update(early_ir_sha256=digest(candidate_ir), normal_ir_sha256=digest(normal_ir))
                    if candidate_ir != normal_ir and not hcu.same_scored_layout(parse_trial(row), module):
                        if alternate_projection is None or not hcu.same_scored_layout(alternate_projection, module):
                            check['status'] = 'normal-suffix-changes-scored-ir'
                            continue
                        check['matched_early_projection'] = 'post-buffer-motion'
                    check['status'] = 'eligible'
                if guarded and read_window and default_validation is None:
                    default_validation = lower_to_assembly(default_module, default_options, default_metadata)
                    window = guard['buffer_read_window_experiment']
                    window['default_packet_count_verified'] = scalar_window_matches(
                        default_validation[1], baseline['buffer_read_window']['packets_per_wave'])
                    if not window['default_packet_count_verified']:
                        check['status'] = 'default-buffer-read-window-changed'
                        unavailable = check['status']
                        break
                report['backend_attempts'].append(attempt)
                llir, asm = lower_to_assembly(module, opts, candidate_metadata)
                if guarded and masked_vmem:
                    if default_validation is None:
                        default_validation = lower_to_assembly(default_module, default_options, default_metadata)
                    if not masked_vmem_suffix_matches(default_validation[1], baseline['masked_vmem_read_write_scope']):
                        check['status'] = 'default-masked-vmem-suffix-changed'
                        break
                    if not masked_vmem_suffix_matches(asm, row['masked_vmem_read_write_scope']):
                        check['status'] = 'candidate-masked-vmem-suffix-changed'
                        attempt['status'] = check['status']
                        continue
                if guarded and read_window:
                    check['candidate_packet_count_verified'] = scalar_window_matches(
                        asm, row['buffer_read_window']['packets_per_wave'])
                    if not check['candidate_packet_count_verified']:
                        check['status'] = 'candidate-buffer-read-window-changed'
                        attempt['status'] = check['status']
                        continue
                binary=backend_cls.make_hsaco(asm,candidate_metadata,opts)
                attempt.update(status='backend-compilable',hsaco_sha256=hashlib.sha256(binary).hexdigest())
                if validated_stages is not None:
                    validated_stages.update(llir=(module,llir), amdgcn=(llir,asm), hsaco=(asm,binary))
                report.update(available=True,selected_num_warps=warps,selected_trial=row['trial'],
                    selected_cost_ns=row['predicted_ns'],selected_rank=rank,
                    deployment_action='analytic-layout',
                    elapsed_seconds=time.perf_counter()-started,
                    normal_pipeline_repeats_frozen_winner_lowering=validated_stages is None)
                metadata.update(candidate_metadata);metadata['num_warps']=warps;persist()
                return module
            except (ValueError,RuntimeError,HSACOError) as error:
                if attempt not in report['backend_attempts']:
                    report['backend_attempts'].append(attempt)
                attempt.update(status='backend-rejected',reason=str(error));persist()
        reason = unavailable if guarded else ('all-ranked-candidates-rejected' if ranked else 'no-analytic-score')
        if guarded and report['backend_attempts']:
            reason = 'all-comparable-candidates-rejected'
        elif collective_fallback and guarded:
            from ..policy.collective_fallback import ordinary_seed_pool
            untouched = options.num_warps
            rows, seed_paths = ordinary_seed_pool(ttir_file, (untouched,), default_options, backend_cls, parse_module)

            expanded_seeds = None

            def expand_collective_seeds():
                nonlocal expanded_seeds
                if expanded_seeds is None:
                    expanded_seeds, paths = ordinary_seed_pool(ttir_file, (w for w in choices if w != untouched),
                                                               default_options, backend_cls, parse_module)
                    seed_paths.update(paths)
                return expanded_seeds

            def load_collective_seed(warps, trial):
                path, option = seed_paths[warps]
                return parse_module(path), option

            selected = choose_collective(rows, load_collective_seed, "ordinary-warp-seeds", expand_collective_seeds)
            if selected is not None:
                module = try_ordinary_winner(selected, lambda w, t: load_collective_seed(w, t)[0], selection_policy="projected-collective-service-v1")
                if module is not None:
                    return module
                reason = 'frozen-collective-layout-rejected'
            elif mmac_fallback:
                selected, selection_policy = choose_mmac(rows, load_collective_seed, "ordinary-warp-seeds", expand_collective_seeds)
                if selected is not None:
                    module = try_ordinary_winner(selected, lambda w, t: load_collective_seed(w, t)[0],
                                                 selection_policy=selection_policy)
                    if module is not None:
                        return module
                    reason = f"{selection_policy}-layout-rejected" if loop_exchange else "frozen-mmac-layout-rejected"
                elif report["mmac_selection"].get("issue_supply"):
                    reason = 'projected-mmac-issue-supply-reduced'
            if wave_pair and selected is None:
                module = try_wave_pair(rows, load_collective_seed, "ordinary-warp-seeds", expand_collective_seeds)
                if module is not None:
                    return module
        report.update(deployment_action='compiler-default', fallback_reason=reason,
                      elapsed_seconds=time.perf_counter()-started,
                      deployed_num_warps=options.num_warps)
        # Each proposal used a fresh module. The original TTIR can therefore
        # enter the ordinary suffix with its original launch options.
        if default_module is not None:
            metadata.update(default_metadata)
        if validated_stages is not None and default_validation is not None:
            llir, asm = default_validation
            validated_stages.update(llir=(default_module, llir), amdgcn=(llir, asm))
        persist()
        return default_module if default_module is not None else backend_cls.make_ttgir(source, metadata, default_options)

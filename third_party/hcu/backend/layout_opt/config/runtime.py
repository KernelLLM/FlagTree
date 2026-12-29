"""Resolve the launch route and options before both JIT cache lookups."""

import os

from .width_domain import bind_num_warps
from .analytic import bind_analytic_options, unified_deployment
from .presets import WAVE_PASSES


def layout_tuning_pass_kind():
    if os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS") in ("off", *WAVE_PASSES):
        # This pipeline is bound from the actual JIT launch, before cache lookup.
        # Its ordinary lowering must not enter a second experimental IR pass.
        return None
    if os.environ.get("FLAGTREE_LAYOUT_TUNING", "") in ("", "0", "false"):
        return None
    if os.environ.get("FLAGTREE_NICETREE_DP", "") not in ("", "0", "false"):
        raise ValueError("Select one layout pass per compilation; native tuning and NiceTree DP are mutually exclusive")
    kind = os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS", "model")
    if kind not in ("model", "program-cost", "early-analytic"):
        raise ValueError("FLAGTREE_LAYOUT_TUNING_PASS must be model, program-cost or early-analytic")
    model = tuple(os.environ.get("FLAGTREE_LAYOUT_TUNING_" + key, "")
                  for key in ("JOINT_MODEL", "JOINT_MODEL_SHA256", "JOINT_POLICY"))
    if kind == "early-analytic":
        if any(model) or os.environ.get("FLAGTREE_LAYOUT_TUNING_PRICE", ""):
            raise ValueError("early analytic search forbids learned weights and ProgramCost prices")
        if os.environ.get("FLAGTREE_LAYOUT_TUNING_MODE", "search") != "search":
            raise ValueError("early analytic runtime requires search mode")
        if os.environ.get("FLAGTREE_LAYOUT_TUNING_ALGORITHM", "beam") != "beam":
            raise ValueError("early analytic runtime currently supports structural beam search")
        if os.environ.get("FLAGTREE_LAYOUT_TUNING_CANDIDATE_POLICY", "legacy") != "legacy":
            raise ValueError("early analytic runtime requires structural legacy proposals")
        return kind
    if kind == "program-cost" and any(model):
        raise ValueError("ProgramCost pass forbids learned-model options; no mixed scoring")
    if kind == "model":
        if os.environ.get("FLAGTREE_LAYOUT_TUNING_PRICE", ""):
            raise ValueError("Model pass forbids price tables and ProgramCost fallback")
        if any(os.environ.get("FLAGTREE_LAYOUT_TUNING_" + key, "0") != "0"
               for key in ("SEMANTIC_FEATURES", "EXTENDED_ACCESS")):
            raise ValueError("Model pass uses its own fact analysis; historical experimental feature flags are forbidden")
        mode = os.environ.get("FLAGTREE_LAYOUT_TUNING_MODE", "analyze")
        if mode in ("probe", "replay") and any(model):
            raise ValueError("Unranked layout probe/replay forbids model weights")
        replay_trial = os.environ.get("FLAGTREE_LAYOUT_TUNING_REPLAY_TRIAL", "")
        if mode == "replay" and (not replay_trial.isdigit() or int(replay_trial) < 0):
            raise ValueError("Replay mode requires a non-negative layout trial number")
        if mode != "replay" and replay_trial:
            raise ValueError("FLAGTREE_LAYOUT_TUNING_REPLAY_TRIAL is valid only in replay mode")
        facts_only = mode in ("analyze", "enumerate", "probe", "replay") and not any(model)
        if not facts_only and (not all(model) or model[2] != "generic-current-layout-v114"):
            raise ValueError("Model pass requires stage-bound generic-current-layout-v114 weights; older facts require retraining")
    return kind


def uses_default_layout(arch, override_arch, options):
    selected = os.getenv("FLAGTREE_LAYOUT_TUNING_PASS")
    enabled = os.getenv("FLAGTREE_LAYOUT_TUNING")
    wave = (selected in WAVE_PASSES and enabled not in ("", "0", "false")
            or selected is None and enabled is None)
    return (arch == "gfx936" and (override_arch or arch) == "gfx936"
            and wave
            and os.getenv("FLAGTREE_NICETREE_DP", "") in ("", "0", "false")
            and (selected in WAVE_PASSES or unified_deployment(options)) and options.get("num_ctas", 1) == 1
            and not options.get("wasp_enabled") and not options.get("layout_analytic_mmac_operand_placement")
            and not options.get("layout_workload_context"))


def apply_context_defaults(options, bound, hcu):
    # Bind before the JIT cache lookup, only for the context-backed Wave path.
    if options.get("layout_analytic_width_cost") is None:
        bound["layout_analytic_width_cost"] = True
    if options.get("layout_analytic_secondary_admission") is None:
        bound["layout_analytic_secondary_admission"] = True
    if options.get("layout_analytic_width_secondary") is None:
        bound["layout_analytic_width_secondary"] = options.get("layout_analytic_width_cost") is not False
    if options.get("layout_analytic_width_issue") is None:
        bound["layout_analytic_width_issue"] = (options.get("layout_analytic_width_cost") is not False
                                                and options.get("layout_analytic_width_secondary") is not False)
    if options.get("layout_analytic_width_nonmatrix") is None:
        bound["layout_analytic_width_nonmatrix"] = all(
            options.get(k) is not False for k in ("layout_analytic_width_cost", "layout_analytic_width_secondary",
                                                 "layout_analytic_width_issue"))
    if options.get("layout_analytic_lane_locality") is None:
        bound["layout_analytic_lane_locality"] = all(
            options.get(k) is not False for k in ("layout_analytic_width_cost", "layout_analytic_width_secondary",
                                                 "layout_analytic_width_issue", "layout_analytic_width_nonmatrix"))
    if options.get("layout_analytic_matrix_conversion") is None:
        bound["layout_analytic_matrix_conversion"] = (
            hasattr(hcu.passes.ttgpuir, "matrix_conversion_warp_splits")
            and all(options.get(k) is not False for k in (
                "layout_analytic_width_cost", "layout_analytic_width_secondary", "layout_analytic_width_issue",
                "layout_analytic_width_nonmatrix", "layout_analytic_lane_locality")))
    if options.get("layout_analytic_local_reduction") is None:
        bound["layout_analytic_local_reduction"] = (options.get("layout_analytic_width_nonmatrix")
                                                   if options.get("layout_analytic_width_nonmatrix") is not None
                                                   else bound.get("layout_analytic_width_nonmatrix", False))
    if options.get("layout_analytic_matrix_cast_placement") is None:
        bound["layout_analytic_matrix_cast_placement"] = (
            bool(bound.get("layout_analytic_matrix_conversion"))
            and hasattr(hcu, "move_cast_before_replica"))
    if options.get("layout_analytic_wave_risk") is None:
        bound["layout_analytic_wave_risk"] = "reserve-service"


def bind_layout_options(options, kind, uses_default_layout, hcu):
    if kind == "early-analytic" or (options.get("layout_execution_context") and uses_default_layout(options)):
        wave = kind is None
        bound = bind_analytic_options(dict(options, layout_analytic_deployment="unified") if wave else options)
        if wave:
            apply_context_defaults(options, bound, hcu)
        if bound["layout_analytic_deployment"] == "unified":
            # The Wave scorer consumes the same projected IR as its frozen pool.
            bound["layout_analytic_project_layouts"] = True
            bound["layout_analytic_hoist_loop_offsets"] = False
            from ..core.budget import DEFAULT_TASK_BUDGET, unified_task_budget

            budget = unified_task_budget(options.get("layout_analytic_unified_task_budget",
                os.getenv("FLAGTREE_EARLY_ANALYTIC_UNIFIED_TASK_BUDGET", "1500000")))
            if budget != DEFAULT_TASK_BUDGET or "layout_analytic_unified_task_budget" in options:
                bound["layout_analytic_unified_task_budget"] = budget
        elif options.get("layout_analytic_unified_task_budget", 1_000_000) != 1_000_000:
            raise ValueError("an increased analytic task budget requires unified scoring")
        return bound
    if (options.get("layout_analytic_unified_task_budget", 1_000_000) != 1_000_000 or
            options.get("layout_analytic_profile") or options.get("layout_analytic_fallback_profile") or
            options.get("layout_analytic_resource_fallback_profile") or
            options.get("layout_analytic_r17_special_prices") or
            options.get("layout_analytic_read_window_review_profiles") or
            options.get("layout_analytic_fallback_ties") or options.get("layout_analytic_sector_prices") or
            options.get("layout_analytic_collective_fallback") or options.get("layout_analytic_mmac_fallback") or
            options.get("layout_analytic_mmac_issue_supply") or options.get("layout_analytic_loop_exchange") or options.get("layout_analytic_sector_issue_supply") or
            options.get("layout_analytic_wave_pair") or
            options.get("layout_analytic_allow_assumptions") or
            options.get("layout_analytic_comparison_profiles") or options.get("layout_analytic_project_layouts") or
            not options.get("layout_analytic_hoist_loop_offsets", True) or
            options.get("layout_analytic_thread_locality") or
            options.get("layout_analytic_buffer_composition") or options.get("layout_analytic_buffer_read_window") or
            options.get("layout_analytic_compact_mask") or options.get("layout_analytic_masked_vmem")):
        raise ValueError("analytic options require the independent early-analytic pass")
    enabled = (kind == "model" and
               os.environ.get("FLAGTREE_LAYOUT_TUNING_MODE", "analyze") == "search")
    return bind_num_warps(options, enabled=enabled)

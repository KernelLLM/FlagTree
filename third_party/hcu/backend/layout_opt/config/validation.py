"""Check the public HIP layout fields without importing the compiler or binding a model."""

import json

from ..scheduling.issue_supply import SUPPLY_DEPLOYMENTS
from .analytic import (
    READ_WINDOW_SCENARIOS, SERVICE_PROFILE_MAX_BYTES, UNIFIED_DISABLED_OPTIONS,
    validate_comparison_payloads, validate_compact_profiles, validate_composition_profiles,
    validate_masked_vmem_profiles, validate_read_window_profiles, validate_read_window_review_profiles,
    validate_resource_fallback_profile,
)


def validate_layout_options(options):
    if type(options.layout_analytic_matrix_cast_placement) is not bool:
        raise ValueError("invalid Wave matrix cast placement flag")
    if options.layout_analytic_prebroadcast is not False or options.layout_analytic_replicated_reads is not False:
        raise ValueError("post-selection Wave layout generation has been removed")
    if type(options.layout_analytic_local_reduction) is not bool:
        raise ValueError("invalid Wave local reduction flag")
    if type(options.layout_analytic_matrix_conversion) is not bool:
        raise ValueError("invalid Wave matrix conversion flag")
    if type(options.layout_analytic_lane_locality) is not bool:
        raise ValueError("invalid Wave lane locality flag")
    if type(options.layout_analytic_width_nonmatrix) is not bool:
        raise ValueError("invalid Wave nonmatrix width flag")
    if type(options.layout_analytic_width_issue) is not bool:
        raise ValueError("invalid Wave equal-payload issue flag")
    if type(options.layout_analytic_width_secondary) is not bool:
        raise ValueError("invalid Wave secondary width flag")
    if type(options.layout_analytic_secondary_admission) is not bool:
        raise ValueError("invalid Wave secondary admission flag")
    if type(options.layout_analytic_width_cost) is not bool:
        raise ValueError("invalid width evaluation flag")
    if options.layout_analytic_wave_risk != "off":
        from ..policy.risk import MODES
        if options.layout_analytic_wave_risk not in MODES:
            raise ValueError("invalid Wave risk policy")
    budget = options.layout_wave_budget
    if not isinstance(budget, (tuple, list)) or (budget and (len(budget) != 2 or any(
            type(value) is not int or value < 1 for value in budget))):
        raise ValueError("layout_wave_budget must be a pair of positive integers (K, X)")
    object.__setattr__(options, 'layout_wave_budget', tuple(budget))
    placement = options.layout_analytic_mmac_operand_placement
    if type(placement) is not bool:
        raise ValueError("early MMAC operand placement option must be bool")
    if placement and (options.arch != "gfx936" or options.layout_analytic_profile or options.layout_num_warps
                      or options.wasp_enabled or options.num_ctas != 1):
        raise ValueError("early MMAC operand placement requires ordinary single-CTA gfx936 compilation")
    if options.layout_analytic_sector_prices:
        from ..policy.sector_search import validate_prices
        if not options.layout_analytic_fallback_profile or not options.layout_analytic_fallback_ties or options.arch != "gfx936":
            raise ValueError("sector service requires the calibrated BW1000 fallback comparison")
        validate_prices(options.layout_analytic_sector_prices)
    if type(options.layout_analytic_collective_fallback) is not bool or (
            options.layout_analytic_collective_fallback and (not options.layout_analytic_fallback_profile or
                                                          options.arch != "gfx936")):
        raise ValueError("projected collective fallback requires an ordinary BW1000 fallback profile")
    if type(options.layout_analytic_mmac_fallback) is not bool or (
            options.layout_analytic_mmac_fallback and (not options.layout_analytic_collective_fallback or
                                                    options.wasp_enabled or options.num_ctas != 1)):
        raise ValueError("projected MMAC fallback requires the single-CTA BW1000 collective path")
    if type(options.layout_analytic_sector_issue_supply) is not str:
        raise ValueError("sector issue supply mode must be a string")
    if options.layout_analytic_sector_issue_supply:
        from ..models.matrix.mmac_issue_supply import ISSUE_SUPPLY_DEPTH
        if options.layout_analytic_sector_issue_supply not in ISSUE_SUPPLY_DEPTH or not options.layout_analytic_sector_prices:
            raise ValueError("sector issue supply requires a supported depth and measured sector prices")
    if type(options.layout_analytic_wave_pair) is not bool or (
            options.layout_analytic_wave_pair and not options.layout_analytic_collective_fallback):
        raise ValueError("wave-pair comparison requires the ordinary projected-layout pool")
    if type(options.layout_analytic_loop_exchange) is not bool or (
            options.layout_analytic_loop_exchange and not options.layout_analytic_mmac_issue_supply):
        raise ValueError("loop collective exchange requires the ordinary issue-supply path")
    if type(options.layout_analytic_mmac_issue_supply) is not str:
        raise ValueError("projected MMAC issue supply mode must be a string")
    if options.layout_analytic_mmac_issue_supply:
        from ..models.matrix.mmac_issue_supply import ISSUE_SUPPLY_DEPTH
        if (not options.layout_analytic_mmac_fallback or
                options.layout_analytic_mmac_issue_supply not in ISSUE_SUPPLY_DEPTH):
            raise ValueError("projected MMAC issue supply requires an enabled replica fallback and a known mode")
    if type(options.layout_analytic_fallback_ties) is not bool or (
            options.layout_analytic_fallback_ties and not options.layout_analytic_fallback_profile):
        raise ValueError("shared-traffic tie selection requires a fallback profile")
    if options.layout_analytic_unified_task_budget != 1_000_000:
        from ..core.budget import unified_task_budget

        unified_task_budget(options.layout_analytic_unified_task_budget)
    if options.layout_analytic_read_window_review_profiles != ():

        if options.layout_analytic_deployment != "unified" or not options.layout_analytic_resource_fallback_profile:
            raise ValueError("cross-W read window review requires unified scoring and the resource profile")
        validate_read_window_review_profiles(options.layout_analytic_read_window_review_profiles)
    if options.layout_analytic_r17_special_prices != "":
        from ..policy.sector_search import validate_prices

        if (not isinstance(options.layout_analytic_r17_special_prices, str)
                or len(options.layout_analytic_r17_special_prices.encode()) > SERVICE_PROFILE_MAX_BYTES
                or options.layout_analytic_deployment != "unified"
                or not options.layout_analytic_resource_fallback_profile):
            raise ValueError("invalid unified R17 mechanism options")
        validate_prices(options.layout_analytic_r17_special_prices)
    if options.layout_analytic_resource_fallback_profile != "":

        validate_resource_fallback_profile(options.layout_analytic_resource_fallback_profile)
        if (options.layout_analytic_deployment != "unified" or not options.layout_analytic_profile
                or options.arch != "gfx936"):
            raise ValueError("resource fallback requires unified gfx936 analytic scoring")
    if options.layout_analytic_fallback_profile:
        fallback = options.layout_analytic_fallback_profile
        if (not options.layout_analytic_profile or options.layout_analytic_deployment != "guarded"
                or not isinstance(fallback, str) or len(fallback.encode()) > SERVICE_PROFILE_MAX_BYTES):
            raise ValueError("calibrated-first selection requires guarded and structural profiles")
        if json.loads(fallback).get("structural_wave_exposure") != "bw1000-issue-dependency-v1" or (
                json.loads(fallback).get("structural_service_demand") != "rank-only-v1"):
            raise ValueError("calibrated fallback requires a BW1000 wave supply profile")
    if options.layout_analytic_profile:
        if (not isinstance(options.layout_analytic_profile, str) or
            len(options.layout_analytic_profile.encode()) > SERVICE_PROFILE_MAX_BYTES):
            raise ValueError("invalid analytic service profile payload")
        if options.arch != "gfx936":
            raise ValueError("early analytic version 1 currently targets gfx936")
        if type(options.layout_analytic_allow_assumptions) is not bool:
            raise ValueError("analytic assumption mode must be bool")
        if options.layout_analytic_deployment in SUPPLY_DEPLOYMENTS:
            profile = json.loads(options.layout_analytic_profile)
            if (not options.layout_analytic_allow_assumptions or profile.get("structural_service_demand") != "rank-only-v1"
                    or profile.get("structural_wave_exposure") != "bw1000-issue-dependency-v1"):
                raise ValueError("wave supply selection requires the conditional BW1000 issue and dependency profile")
        if options.layout_analytic_deployment == "unified" and any(
                getattr(options, name) != value for name, value in UNIFIED_DISABLED_OPTIONS.items()):
            raise ValueError("unified analytic deployment requires legacy selectors to be disabled")
        if options.layout_analytic_deployment not in ("guarded", "unified", "preserved", *SUPPLY_DEPLOYMENTS):
            raise ValueError("invalid analytic deployment mode")
        if type(options.layout_analytic_project_layouts) is not bool or (
            options.layout_analytic_project_layouts and options.layout_analytic_deployment not in ("guarded", "unified")
        ):
            raise ValueError("pre-score layout cleanup requires guarded analytic deployment")
        if type(options.layout_analytic_hoist_loop_offsets) is not bool or (
            not options.layout_analytic_hoist_loop_offsets and not options.layout_analytic_project_layouts
        ):
            raise ValueError("changing early loop offset hoisting requires pre-score layout cleanup")
        if type(options.layout_analytic_thread_locality) is not bool or (
            options.layout_analytic_thread_locality and not options.layout_analytic_project_layouts
        ):
            raise ValueError("early thread locality requires pre-score layout cleanup")
        profiles = options.layout_analytic_comparison_profiles
        if (not isinstance(profiles, tuple) or
            any(not isinstance(p, str) or not 0 < len(p.encode()) <= SERVICE_PROFILE_MAX_BYTES for p in profiles)):
            raise ValueError("invalid analytic comparison profile payload")
        validate_comparison_payloads(profiles)
        if profiles and options.layout_analytic_deployment not in ("guarded", "unified"):
            raise ValueError("comparison profiles require guarded analytic deployment")
        if type(options.layout_analytic_buffer_composition) is not bool:
            raise ValueError("analytic buffer composition option must be bool")
        if type(options.layout_analytic_buffer_read_window) is not bool:
            raise ValueError("analytic buffer read window option must be bool")
        if type(options.layout_analytic_compact_mask) is not bool:
            raise ValueError("analytic compact mask option must be bool")
        if options.layout_analytic_masked_vmem:
            if (options.arch != "gfx936" or not options.layout_analytic_allow_assumptions or
                    options.layout_analytic_deployment != "guarded"):
                raise ValueError("masked VMEM experiment requires guarded gfx936 service comparison")
            validate_masked_vmem_profiles((options.layout_analytic_profile, *profiles))
        if options.layout_analytic_compact_mask:
            if (options.arch != "gfx936" or not options.layout_analytic_allow_assumptions or
                not options.layout_analytic_project_layouts or options.layout_analytic_hoist_loop_offsets):
                raise ValueError("compact mask comparison requires the gfx936 profile and both early loop projections")
            validate_compact_profiles((options.layout_analytic_profile, *profiles))
        composition_primary = options.layout_analytic_profile
        composition_profiles = profiles
        if options.layout_analytic_buffer_read_window:
            if not options.layout_analytic_allow_assumptions or not options.layout_analytic_project_layouts:
                raise ValueError("buffer read window requires the experimental profile and early layout cleanup")
            composition_primary = validate_read_window_profiles(composition_primary, profiles[:READ_WINDOW_SCENARIOS])
            composition_profiles = profiles[READ_WINDOW_SCENARIOS:]
        if options.layout_analytic_buffer_composition:
            if not options.layout_analytic_allow_assumptions or not options.layout_analytic_project_layouts:
                raise ValueError("buffer composition requires the experimental profile and early layout cleanup")
            validate_composition_profiles(composition_primary, composition_profiles)
        elif options.layout_analytic_buffer_read_window and composition_profiles:
            raise ValueError("additional profile scenarios require the buffer composition experiment")
        for value, limit in ((options.layout_analytic_trials, 4096), (options.layout_analytic_candidates, 32), (options.layout_analytic_beam, 32)):
            if type(value) is not int or not 1 <= value <= limit:
                raise ValueError("invalid analytic search budget")
    if options.layout_execution_context:
        from triton.runtime._layout_model_context import parse_context
        parse_context(options.layout_execution_context)
    if options.layout_workload_context:
        from triton.runtime._layout_context import parse_context
        parse_context(options.layout_workload_context)

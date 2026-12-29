"""Preserve the compiler key and option hash, including historical field and policy order."""

import hashlib
import os
from pathlib import Path

from .presets import policy_setting
from ..providers import load_provider, policy_id
from ..registry import MODELS, PRICE_MODELS, SPECIALISTS


def options_hash(options):
    key = '_'.join([f'{name}-{val}' for name, val in options.__dict__.items()
                    if (not name.startswith("layout_analytic_") or options.layout_analytic_profile or
                        (name == "layout_analytic_mmac_operand_placement" and val)) and
                    (name not in ("layout_analytic_collective_fallback", "layout_analytic_mmac_fallback",
                                  "layout_analytic_mmac_issue_supply", "layout_analytic_loop_exchange", "layout_analytic_sector_issue_supply", "layout_analytic_wave_pair",
                                  "layout_analytic_resource_fallback_profile", "layout_analytic_r17_special_prices",
                                  "layout_analytic_read_window_review_profiles") or val) and
                    (name != "layout_analytic_release" or val) and
                    (name != "layout_analytic_width_cost" or val) and
                    (name != "layout_analytic_secondary_admission" or val) and
                    (name != "layout_analytic_width_secondary" or val) and
                    (name != "layout_analytic_width_issue" or val) and
                    (name != "layout_analytic_width_nonmatrix" or val) and
                    (name != "layout_analytic_lane_locality" or val) and
                    (name != "layout_analytic_matrix_conversion" or val) and
                    (name != "layout_analytic_local_reduction" or val) and
                    (name != "layout_analytic_replicated_reads" or val) and
                    (name != "layout_analytic_prebroadcast" or val) and
                    (name != "layout_analytic_matrix_cast_placement" or val) and
                    (name != "layout_analytic_wave_risk" or val != "off") and
                    (name != "layout_storage_context" or val) and
                    (name != "layout_analytic_unified_task_budget" or val != 1_000_000) and
                    (name not in ("layout_workload_context", "layout_execution_context", "layout_num_warps",
                                  "layout_wave_budget") or val)])
    if getattr(options, "layout_analytic_comparison_profiles", ()):
        from ..policy.authority import VERSION
        key += ":" + VERSION
    from ..core.physical import VERSION as physical_version, normal_policy
    if normal_policy(options):
        key += ":" + physical_version
    if options.layout_analytic_width_issue:
        key += ":equal-payload-issue-read-v2"
    if options.layout_analytic_width_nonmatrix:
        from ..policy.nonmatrix_width import POLICY as nonmatrix_policy
        key += ":" + nonmatrix_policy
    if options.layout_analytic_lane_locality:
        from ..policy.lane_locality import POLICY as locality_policy
        key += ":" + locality_policy
    if options.layout_analytic_matrix_conversion:
        from ..models.matrix.conversion import POLICY as conversion_policy
        key += ":" + conversion_policy
    if options.layout_analytic_local_reduction:
        from ..models.exchange.local_reduction import POLICY as reduction_policy
        key += ":" + reduction_policy
    if options.layout_analytic_matrix_cast_placement:
        from ..transforms.cast_placement import POLICY as placement_policy
        key += ":" + placement_policy
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def backend_key(base):
    from ..generator.settings import (
        PREFIX_RANK_STATES, generator_config, online_wave_pass, register_reduction_pool_enabled,
    )

    # Keep inactive price modules unloaded. Policy order is shared with execution.
    prices = tuple(policy_id(spec) for spec in PRICE_MODELS if policy_setting(spec.setting) == "1")
    policies = tuple(policy_id(spec) for spec in SPECIALISTS) + prices
    from ..policy.admission import UNIFIED_COST_POLICY

    pass_name = online_wave_pass()
    generator = generator_config(pass_name)
    suffix = "".join(f"-{policy}" for policy in policies if policy)
    if register_reduction_pool_enabled(pass_name):
        from ..backend.probe import packaged_probe, probe_cache_identity

        suffix += f"-register-reduction-pool-v1-direct-rank-v1-states{PREFIX_RANK_STATES}-component-v1"
        suffix += "-matrix-endpoints-v2-structural-demand-v1-frozen-pool-v1-" + probe_cache_identity(packaged_probe())
        from ..calibration.physical_tariffs import lds8_price_cache_identity
        from ..scheduling.shared_windows import SHARED_WINDOW_VERSION
        suffix += "-" + lds8_price_cache_identity() + "-" + SHARED_WINDOW_VERSION
    return base + f"-wave-unified-k{generator['k']}-x{generator['x']}-{UNIFIED_COST_POLICY}" + suffix


def independent_pass_key(base, kind, stage):
    keys = ("MODE", "TRIALS", "CANDIDATES", "BEAM", "REPLAY_TRIAL", "ALGORITHM", "DP_VARIABLES", "DP_STATES", "ORACLE_SPT_CAP",
            "SEMANTIC_FEATURES", "EXTENDED_ACCESS", "CANDIDATE_POLICY", "CANDIDATE_POOL", "NUM_WARPS")
    config = tuple((key, os.environ.get("FLAGTREE_LAYOUT_TUNING_" + key, "")) for key in keys)
    revision = "v186" if kind == "model" else "v6.8" if kind == "early-analytic" else "v100"
    payload = ("independent-layout-passes-" + revision, stage, kind, config)
    if kind == "early-analytic":
        filename = os.environ.get("FLAGTREE_EARLY_ANALYTIC_PROFILE", "")
        profile_sha = hashlib.sha256(Path(filename).read_bytes()).hexdigest() if filename else "explicit-in-options"
        payload += ("analytic-service-v1-v2-v3+structural-beam+normal-suffix-equivalence-v1",
                    profile_sha, os.environ.get("FLAGTREE_EARLY_ANALYTIC_ALLOW_ASSUMPTIONS", "0"))
        model = MODELS["linked_matrix_price"]
        if policy_setting(model.setting) == "1":
            provider = load_provider(model)
            payload += (provider.POLICY, provider.data()['training_sha256'])
    elif kind == "model":
        payload += ("absolute-model-num-warps-search+all-branch-facts+native-unified183", "hcu-current-candidate-projection-v114",
                    "native-prefix-through-first-post-slot-RLC+bounded-direct-call-expansion+symbol-dce+cse-licm-cse+exact-linearlayout-order-reuse-v25+execution-context-v1+distributed-reduce-gather-cat-v159+dot-operand-lds-lookahead-v163+declared-order-register-groups-v165+collective-primitive-pooling-v173")
        model = tuple(os.environ.get("FLAGTREE_LAYOUT_TUNING_" + key, "")
                      for key in ("JOINT_MODEL", "JOINT_MODEL_SHA256", "JOINT_POLICY"))
        if any(model):
            actual = hashlib.sha256(Path(model[0]).read_bytes()).hexdigest()
            if actual != model[1]:
                raise ValueError("Learned layout deployment SHA256 mismatch")
            payload += (model, actual)
    else:
        price_path = os.environ.get("FLAGTREE_LAYOUT_TUNING_PRICE", "")
        digest = hashlib.sha256(Path(price_path).read_bytes()).hexdigest() if price_path else ""
        payload += (price_path, digest)
    # DUMP/TRACE paths affect diagnostics only, not the compiled cache key.
    return base + "-layout-" + kind + "-" + revision + "-" + hashlib.sha256(repr(payload).encode()).hexdigest()

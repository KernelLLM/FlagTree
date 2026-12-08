from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm, hcu, distributed, tle
from triton._common_ir import ENABLED as COMMON_IR_ENABLED
from triton import knobs
from triton.runtime.errors import HSACOError
from triton.runtime._distributed import DistributedRtContext
from dataclasses import dataclass, replace
from .layout_wave_policy import WAVE_PASSES, policy_setting
from .layout_num_warps import bind_num_warps, search_num_warps
from .layout_wave_supply import SUPPLY_DEPLOYMENTS
from .layout_analytic import (SERVICE_PROFILE_MAX_BYTES, bind_analytic_options, search_analytic_layouts, unified_deployment, UNIFIED_DISABLED_OPTIONS,
                              READ_WINDOW_SCENARIOS, masked_vmem_option, read_window_option, take_validated_stage,
                              validate_compact_profiles, validate_comparison_payloads, validate_composition_profiles,
                              validate_masked_vmem_profiles, validate_read_window_profiles)
from typing import Any, Dict, Tuple
from types import ModuleType
import hashlib
import json
import tempfile
import re
import subprocess
import functools
import warnings
import os
from pathlib import Path
from .distributed import Distributed, extern_libs_hash, link_flagcx


def get_min_dot_size(target: GPUTarget):
    # We fallback to use FMA and cast arguments if certain configurations is
    # not supported natively by matrix core units.
    return lambda lhs_type, rhs_type: (1, 1, 1)


def is_pingpong_schedule_enabled(arch, use_async_copy):
    return (arch == "gfx942" or (arch == "gfx950" and use_async_copy is True)
            ) if knobs.hcu.use_block_pingpong is None else knobs.hcu.use_block_pingpong


def is_in_thread_transpose_enabled(arch):
    return (arch == "gfx942") if knobs.hcu.use_in_thread_transpose is None else knobs.hcu.use_in_thread_transpose


_AMDGCN_TARGET_RE = re.compile(r'\.amdgcn_target\s+"amdgcn-amd-amdhsa-[^-"]*-(gfx[0-9a-z]+(?::[a-z0-9]+[+-])*)"')


def _retarget_clang_args(clang_args, asm_text):
    m = _AMDGCN_TARGET_RE.search(asm_text)
    args = [a for a in clang_args if a != ""]
    if not m:
        return args
    return [f"-mcpu={m.group(1)}" if str(a).startswith("-mcpu=") else a for a in args]
_LAYOUT_MODEL_STAGE = "after-f32-dot-tc-remove-layout-conversions-before-optimize-thread-locality-v1"


def _layout_tuning_pass_kind():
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


def _wave_policy_cache_suffix():
    from .layout_atomic_exchange import selected_policy as atomic_exchange_policy
    from .layout_grid_predicate import selected_policy as grid_predicate_policy
    from .layout_keyed_workload import selected_policy as keyed_workload_policy
    from .layout_loop_operand_span import POLICY as operand_span_policy, enabled as operand_span_enabled
    from .layout_masked_mean import selected_policy as masked_mean_policy
    from .layout_matrix_pressure import selected_policy as matrix_pressure_policy
    from .wave_generator.wave_policy import online_wave_pass, rank_state_budget, register_reduction_pool_enabled

    grouped_price = None
    if policy_setting("FLAGTREE_WAVE_GROUPED_READ_PRICE") == "1":
        from .layout_grouped_read_price import POLICY as grouped_price

    recurrence_price = None
    if policy_setting("FLAGTREE_WAVE_DUAL_RECURRENCE_PRICE") == "1":
        from .layout_dual_recurrence_price import POLICY as recurrence_price

    dual_paged_price = None
    if policy_setting("FLAGTREE_WAVE_DUAL_PAGED_PRICE") == "1":
        from .layout_dual_paged_price import POLICY as paged_policy, PRICE_SHA256
        dual_paged_price = f"{paged_policy}-{PRICE_SHA256}"

    linked_matrix_price = None
    if policy_setting("FLAGTREE_WAVE_LINKED_MATRIX_PRICE") == "1":
        from .layout_linked_matrix_price import POLICY, data as linked_stage_data

        linked_matrix_price = f"{POLICY}-{linked_stage_data()['training_sha256']}"

    policies = (matrix_pressure_policy(), masked_mean_policy(), atomic_exchange_policy(),
                operand_span_policy if operand_span_enabled() else None, grid_predicate_policy(),
                keyed_workload_policy(), grouped_price, recurrence_price, dual_paged_price, linked_matrix_price)
    suffix = ""
    pass_name = online_wave_pass()
    if register_reduction_pool_enabled(pass_name):
        suffix += "-register-reduction-pool-v1"
    if (state_cap := rank_state_budget(pass_name)) is not None:
        suffix += f"-rank-states{state_cap}-no-deadline"
    return suffix + "".join(f"-{policy}" for policy in policies if policy)


@dataclass(frozen=True)
class HIPOptions:
    # Canonical JIT-bound payload. Empty keeps the experiment disabled.
    layout_workload_context: str = ""
    layout_execution_context: str = ""
    layout_storage_context: str = ""
    layout_analytic_profile: str = ""
    layout_analytic_fallback_profile: str = ""
    layout_analytic_resource_fallback_profile: str = ""
    layout_analytic_r17_special_prices: str = ""
    layout_analytic_read_window_review_profiles: Tuple[str, ...] = ()
    layout_analytic_fallback_ties: bool = False
    layout_analytic_sector_prices: str = ""
    layout_analytic_collective_fallback: bool = False
    layout_analytic_mmac_fallback: bool = False
    layout_analytic_mmac_issue_supply: str = ""
    layout_analytic_wave_pair: bool = False
    layout_analytic_loop_exchange: bool = False
    layout_analytic_sector_issue_supply: str = ""
    layout_analytic_allow_assumptions: bool = False
    layout_analytic_project_layouts: bool = False
    layout_analytic_hoist_loop_offsets: bool = True
    layout_analytic_thread_locality: bool = False
    layout_analytic_buffer_composition: bool = False
    layout_analytic_compact_mask: bool = False
    layout_analytic_masked_vmem: bool = False
    layout_analytic_buffer_read_window: bool = False
    layout_analytic_deployment: str = "guarded"
    layout_analytic_unified_task_budget: int = 1_000_000
    layout_analytic_comparison_profiles: Tuple[str, ...] = ()
    layout_analytic_trials: int = 64
    layout_analytic_candidates: int = 12
    layout_analytic_beam: int = 3
    layout_analytic_mmac_operand_placement: bool = False
    num_warps: int = 4
    layout_num_warps: Tuple[int, ...] = ()
    layout_wave_k: int = None
    layout_wave_x: int = None
    layout_wave_policy: str = ""
    waves_per_eu: int = 1
    num_stages: int = 2
    num_ctas: int = 1
    extern_libs: dict = None
    debug: bool = False
    sanitize_overflow: bool = True
    arch: str = None
    # We have native support for OCP fp8 variants since CDNA4/RDNA4. For earlier generations,
    # we software emulate the support for them.
    # For leagcy HCU, enable software emulation for fp8e4nv conversions.
    supported_fp8_dtypes: Tuple[str] = ("fp8e4nv", "fp8e5")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "ieee"
    allowed_dot_input_precisions: Tuple[str] = ("ieee", )
    enable_fp_fusion: bool = True
    launch_cooperative_grid: bool = False
    matrix_instr_nonkdim: int = 0
    kpack: int = 1
    allow_flush_denorm: bool = False
    max_num_imprecise_acc_default: int = 0
    backend_name: str = 'hip'
    instrumentation_mode: str = ""
    optimize_epilogue: bool = True
    # 0: mfma
    # 1: mmac legacy
    # 2: mmac interleave
    # 3: mmac transpose
    # 4: mmac interleave and transpose
    mmac_layout_force: int = -1

    async_copy_use_single_buffer: bool = True

    # The following option provides hints to the HCUGPU backend regarding instruction scheduling
    # for all `tt.dot` operations in a kernel. The "none" variant preserves the default
    # instruction scheduling of the HCUGPU backend which aims at maximizing occupancy.
    # The option is experimental and may change at any time regarding its semantics and/or may
    # be gone entirely anytime.
    #
    # Current experimental scheduling variants:
    #
    # local-prefetch: implements instruction scheduling similar to the one from the ROCm Composable
    #                 Kernel library. Note, this variant requires the use of buffer load/store ops
    #                 and a special software pipelining style - i.e., 1x LDS and 1x register
    #                 prefetch buffers for each GEMM tile.
    # attention: enables a bunch of optimizations for attention kernels, including:
    #            - iglp 2 and sched.barrier around it
    #            - sink-insts-to-avoid-spills flag to avoid register spills
    # memory-bound-attention: enables custom scheduling strategy in llvm backend,
    #            This option targets special FA variant, which is memory bound and
    #            has a lot of elementwise operations from fused operand dequantizations.
    #            Note that this option is highly experimental,
    #            and will be removed as soon as default sceduler algorithm is fixed.
    #
    # Option allows to set multiple variants divided by commas:
    # schedule_hint="attention,memory-bound-attention"
    schedule_hint: str = 'none'

    # Extend options for HCU(legacy), used for old arch like gfx928, gfx936
    # 1. set scheduling latency for mmac and ds:
    #    - none: use default scheduling latency which equal mmac1-ds5
    #    - see get_options_args() to get more options.
    sched_latency: str = 'none'

    # wasp options
    wasp_enabled: bool = False
    wdra_enabled: bool = False
    wasp_num_load_warps: int = None
    wasp_num_mma_warps: int = None
    wdra_num_load_regs: int = None
    wdra_num_mma_regs_main: int = None
    wdra_num_mma_regs_tail: int = None

    def __post_init__(self):
        placement = self.layout_analytic_mmac_operand_placement
        if type(placement) is not bool:
            raise ValueError("early MMAC operand placement option must be bool")
        if placement and (self.arch != "gfx936" or self.layout_analytic_profile or self.layout_num_warps
                          or self.wasp_enabled or self.num_ctas != 1):
            raise ValueError("early MMAC operand placement requires ordinary single-CTA gfx936 compilation")
        if self.layout_analytic_sector_prices:
            from .layout_sector_search import validate_prices
            if not self.layout_analytic_fallback_profile or not self.layout_analytic_fallback_ties or self.arch != "gfx936":
                raise ValueError("sector service requires the calibrated BW1000 fallback comparison")
            validate_prices(self.layout_analytic_sector_prices)
        if type(self.layout_analytic_collective_fallback) is not bool or (
                self.layout_analytic_collective_fallback and (not self.layout_analytic_fallback_profile or
                                                              self.arch != "gfx936")):
            raise ValueError("projected collective fallback requires an ordinary BW1000 fallback profile")
        if type(self.layout_analytic_mmac_fallback) is not bool or (
                self.layout_analytic_mmac_fallback and (not self.layout_analytic_collective_fallback or
                                                        self.wasp_enabled or self.num_ctas != 1)):
            raise ValueError("projected MMAC fallback requires the single-CTA BW1000 collective path")
        if type(self.layout_analytic_sector_issue_supply) is not str:
            raise ValueError("sector issue supply mode must be a string")
        if self.layout_analytic_sector_issue_supply:
            from .layout_mmac_issue_supply import ISSUE_SUPPLY_DEPTH
            if self.layout_analytic_sector_issue_supply not in ISSUE_SUPPLY_DEPTH or not self.layout_analytic_sector_prices:
                raise ValueError("sector issue supply requires a supported depth and measured sector prices")
        if type(self.layout_analytic_wave_pair) is not bool or (
                self.layout_analytic_wave_pair and not self.layout_analytic_collective_fallback):
            raise ValueError("wave-pair comparison requires the ordinary projected-layout pool")
        if type(self.layout_analytic_loop_exchange) is not bool or (
                self.layout_analytic_loop_exchange and not self.layout_analytic_mmac_issue_supply):
            raise ValueError("loop collective exchange requires the ordinary issue-supply path")
        if type(self.layout_analytic_mmac_issue_supply) is not str:
            raise ValueError("projected MMAC issue supply mode must be a string")
        if self.layout_analytic_mmac_issue_supply:
            from .layout_mmac_issue_supply import ISSUE_SUPPLY_DEPTH
            if (not self.layout_analytic_mmac_fallback or
                    self.layout_analytic_mmac_issue_supply not in ISSUE_SUPPLY_DEPTH):
                raise ValueError("projected MMAC issue supply requires an enabled replica fallback and a known mode")
        if type(self.layout_analytic_fallback_ties) is not bool or (
                self.layout_analytic_fallback_ties and not self.layout_analytic_fallback_profile):
            raise ValueError("shared-traffic tie selection requires a fallback profile")
        if self.layout_analytic_unified_task_budget != 1_000_000:
            from .layout_unified_scoring import unified_task_budget

            unified_task_budget(self.layout_analytic_unified_task_budget)
        if self.layout_analytic_read_window_review_profiles != ():
            from .layout_analytic import validate_read_window_review_profiles

            if self.layout_analytic_deployment != "unified" or not self.layout_analytic_resource_fallback_profile:
                raise ValueError("cross-W read window review requires unified scoring and the resource profile")
            validate_read_window_review_profiles(self.layout_analytic_read_window_review_profiles)
        if self.layout_analytic_r17_special_prices != "":
            from .layout_sector_search import validate_prices

            if (not isinstance(self.layout_analytic_r17_special_prices, str)
                    or len(self.layout_analytic_r17_special_prices.encode()) > SERVICE_PROFILE_MAX_BYTES
                    or self.layout_analytic_deployment != "unified"
                    or not self.layout_analytic_resource_fallback_profile):
                raise ValueError("invalid unified R17 mechanism options")
            validate_prices(self.layout_analytic_r17_special_prices)
        if self.layout_analytic_resource_fallback_profile != "":
            from .layout_analytic import validate_resource_fallback_profile

            validate_resource_fallback_profile(self.layout_analytic_resource_fallback_profile)
            if (self.layout_analytic_deployment != "unified" or not self.layout_analytic_profile
                    or self.arch != "gfx936"):
                raise ValueError("resource fallback requires unified gfx936 analytic scoring")
        if self.layout_analytic_fallback_profile:
            fallback = self.layout_analytic_fallback_profile
            if (not self.layout_analytic_profile or self.layout_analytic_deployment != "guarded"
                    or not isinstance(fallback, str) or len(fallback.encode()) > SERVICE_PROFILE_MAX_BYTES):
                raise ValueError("calibrated-first selection requires guarded and structural profiles")
            if json.loads(fallback).get("structural_wave_exposure") != "bw1000-issue-dependency-v1" or (
                    json.loads(fallback).get("structural_service_demand") != "rank-only-v1"):
                raise ValueError("calibrated fallback requires a BW1000 wave supply profile")
        if self.layout_analytic_profile:
            if (not isinstance(self.layout_analytic_profile, str) or
                len(self.layout_analytic_profile.encode()) > SERVICE_PROFILE_MAX_BYTES):
                raise ValueError("invalid analytic service profile payload")
            if self.arch != "gfx936":
                raise ValueError("early analytic version 1 currently targets gfx936")
            if type(self.layout_analytic_allow_assumptions) is not bool:
                raise ValueError("analytic assumption mode must be bool")
            if self.layout_analytic_deployment in SUPPLY_DEPLOYMENTS:
                profile = json.loads(self.layout_analytic_profile)
                if (not self.layout_analytic_allow_assumptions or profile.get("structural_service_demand") != "rank-only-v1"
                        or profile.get("structural_wave_exposure") != "bw1000-issue-dependency-v1"):
                    raise ValueError("wave supply selection requires the conditional BW1000 issue and dependency profile")
            if self.layout_analytic_deployment == "unified" and any(
                    getattr(self, name) != value for name, value in UNIFIED_DISABLED_OPTIONS.items()):
                raise ValueError("unified analytic deployment requires legacy selectors to be disabled")
            if self.layout_analytic_deployment not in ("guarded", "unified", "preserved", *SUPPLY_DEPLOYMENTS):
                raise ValueError("invalid analytic deployment mode")
            if type(self.layout_analytic_project_layouts) is not bool or (
                self.layout_analytic_project_layouts and self.layout_analytic_deployment not in ("guarded", "unified")
            ):
                raise ValueError("pre-score layout cleanup requires guarded analytic deployment")
            if type(self.layout_analytic_hoist_loop_offsets) is not bool or (
                not self.layout_analytic_hoist_loop_offsets and not self.layout_analytic_project_layouts
            ):
                raise ValueError("changing early loop offset hoisting requires pre-score layout cleanup")
            if type(self.layout_analytic_thread_locality) is not bool or (
                self.layout_analytic_thread_locality and not self.layout_analytic_project_layouts
            ):
                raise ValueError("early thread locality requires pre-score layout cleanup")
            profiles = self.layout_analytic_comparison_profiles
            if (not isinstance(profiles, tuple) or
                any(not isinstance(p, str) or not 0 < len(p.encode()) <= SERVICE_PROFILE_MAX_BYTES for p in profiles)):
                raise ValueError("invalid analytic comparison profile payload")
            validate_comparison_payloads(profiles)
            if profiles and self.layout_analytic_deployment not in ("guarded", "unified"):
                raise ValueError("comparison profiles require guarded analytic deployment")
            if type(self.layout_analytic_buffer_composition) is not bool:
                raise ValueError("analytic buffer composition option must be bool")
            if type(self.layout_analytic_buffer_read_window) is not bool:
                raise ValueError("analytic buffer read window option must be bool")
            if type(self.layout_analytic_compact_mask) is not bool:
                raise ValueError("analytic compact mask option must be bool")
            if self.layout_analytic_masked_vmem:
                if (self.arch != "gfx936" or not self.layout_analytic_allow_assumptions or
                        self.layout_analytic_deployment != "guarded"):
                    raise ValueError("masked VMEM experiment requires guarded gfx936 service comparison")
                validate_masked_vmem_profiles((self.layout_analytic_profile, *profiles))
            if self.layout_analytic_compact_mask:
                if (self.arch != "gfx936" or not self.layout_analytic_allow_assumptions or
                    not self.layout_analytic_project_layouts or self.layout_analytic_hoist_loop_offsets):
                    raise ValueError("compact mask comparison requires the gfx936 profile and both early loop projections")
                validate_compact_profiles((self.layout_analytic_profile, *profiles))
            composition_primary = self.layout_analytic_profile
            composition_profiles = profiles
            if self.layout_analytic_buffer_read_window:
                if not self.layout_analytic_allow_assumptions or not self.layout_analytic_project_layouts:
                    raise ValueError("buffer read window requires the experimental profile and early layout cleanup")
                composition_primary = validate_read_window_profiles(composition_primary, profiles[:READ_WINDOW_SCENARIOS])
                composition_profiles = profiles[READ_WINDOW_SCENARIOS:]
            if self.layout_analytic_buffer_composition:
                if not self.layout_analytic_allow_assumptions or not self.layout_analytic_project_layouts:
                    raise ValueError("buffer composition requires the experimental profile and early layout cleanup")
                validate_composition_profiles(composition_primary, composition_profiles)
            elif self.layout_analytic_buffer_read_window and composition_profiles:
                raise ValueError("additional profile scenarios require the buffer composition experiment")
            for value, limit in ((self.layout_analytic_trials, 4096), (self.layout_analytic_candidates, 32), (self.layout_analytic_beam, 32)):
                if type(value) is not int or not 1 <= value <= limit:
                    raise ValueError("invalid analytic search budget")
        if self.layout_execution_context:
            from triton.runtime._layout_model_context import parse_context
            parse_context(self.layout_execution_context)
        if self.layout_workload_context:
            from triton.runtime._layout_context import parse_context
            parse_context(self.layout_workload_context)
        gfx_major = int(self.arch[3:-2])  # Drop "gfx" prefix and minor/patch number
        warp_size = 32 if gfx_major >= 10 else 64
        object.__setattr__(self, 'warp_size', warp_size)
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
            "num_warps must be a power of 2"

        if (self.arch == 'gfx950') and (self.kpack != 1):
            warnings.warn(
                f"kpack is deprecated starting from gfx950 and will be removed in later releases. So for now kpack = {self.kpack} will be overwritten to 1 to make transitioning easier."
            )
            object.__setattr__(self, 'kpack', 1)

        # default_libdir = Path(__file__).parent / 'lib'
        # HCU toolchain uses this path.
        default_libdir = Path(HIPBackend.path_to_rocm()) / 'amdgcn/bitcode/'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        for lib in ["ocml", "ockl", "hip", "opencl"]:  # Add hip and opencl for HCU toolchain.
            extern_libs[lib] = str(default_libdir / f'{lib}.bc')
        # rocshmem_device_lib = str(default_libdir / 'librocshmem_device.bc')

        if "flagcx" not in extern_libs:
            extern_libs.update(Distributed().get_extern_libs())

        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        # object.__setattr__(self, 'rocshmem_device_lib', rocshmem_device_lib)

    def hash(self):
        values = dict(self.__dict__)
        values["extern_libs"] = extern_libs_hash(self.extern_libs)
        key = '_'.join([f'{name}-{val}' for name, val in values.items()
                        if (not name.startswith("layout_analytic_") or self.layout_analytic_profile or
                            (name == "layout_analytic_mmac_operand_placement" and val)) and
                        (name not in ("layout_analytic_collective_fallback", "layout_analytic_mmac_fallback",
                                      "layout_analytic_mmac_issue_supply", "layout_analytic_loop_exchange", "layout_analytic_sector_issue_supply", "layout_analytic_wave_pair",
                                      "layout_analytic_resource_fallback_profile", "layout_analytic_r17_special_prices",
                                      "layout_analytic_read_window_review_profiles") or val) and
                        (name not in ("layout_wave_k", "layout_wave_x") or val is not None) and
                        (name != "layout_wave_policy" or val) and
                        (name != "layout_storage_context" or val) and
                        (name != "layout_analytic_unified_task_budget" or val != 1_000_000) and
                        (name not in ("layout_workload_context", "layout_execution_context", "layout_num_warps") or val)])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class HIPBackend(BaseBackend):
    supports_layout_workload_context = True

    def uses_default_layout(self, options):
        selected = os.getenv("FLAGTREE_LAYOUT_TUNING_PASS")
        enabled = os.getenv("FLAGTREE_LAYOUT_TUNING")
        wave = (selected in WAVE_PASSES and enabled not in ("", "0", "false")
                or selected is None and enabled is None)
        return (self.target.arch == "gfx936" and (knobs.runtime.override_arch or self.target.arch) == "gfx936"
                and wave
                and os.getenv("FLAGTREE_NICETREE_DP", "") in ("", "0", "false")
                and (selected in WAVE_PASSES or unified_deployment(options)) and options.get("num_ctas", 1) == 1
                and not options.get("wasp_enabled") and not options.get("layout_analytic_mmac_operand_placement")
                and not options.get("layout_workload_context"))

    def uses_layout_execution_context(self):
        return _layout_tuning_pass_kind() in ("model", "early-analytic")

    def uses_layout_storage_separation(self, options):
        return _layout_tuning_pass_kind() == "early-analytic" and not unified_deployment(options) and (
            read_window_option(options) or masked_vmem_option(options))

    def uses_layout_storage_views(self, execution_context):
        if policy_setting("FLAGTREE_WAVE_DUAL_PAGED_PRICE") != "1":
            return False
        from .layout_dual_paged_price import accepts_context
        return accepts_context(execution_context)

    def bind_layout_num_warps(self, options):
        kind = _layout_tuning_pass_kind()
        if kind == "early-analytic" or (options.get("layout_execution_context") and self.uses_default_layout(options)):
            wave = kind is None
            bound = bind_analytic_options(dict(options, layout_analytic_deployment="unified") if wave else options)
            if bound["layout_analytic_deployment"] == "unified":
                # The Wave scorer consumes the same projected IR as its frozen pool.
                bound["layout_analytic_project_layouts"] = True
                bound["layout_analytic_hoist_loop_offsets"] = False
                from .layout_unified_scoring import DEFAULT_TASK_BUDGET, unified_task_budget
                from .wave_generator.wave_policy import generator_config
                generator = generator_config(k=options.get("layout_wave_k"), x=options.get("layout_wave_x"))
                bound.update(layout_wave_k=generator["k"], layout_wave_x=generator["x"],
                             layout_wave_policy=_wave_policy_cache_suffix())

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
    instrumentation = None
    supports_native_tensor_specialization = False

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'hip'

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        assert isinstance(target.arch, str)
        self.binary_ext = "hsaco"

    def get_target_name(self, options) -> str:
        return f"hip:{options.arch}"

    def parse_options(self, opts) -> Any:
        legacy_sched_variant = opts.pop("instruction_sched_variant", None)
        args = {'arch': knobs.runtime.override_arch or self.target.arch}

        if opts.get("num_ctas", 1) > 1 and not hcu.supports_multi_cta_launch(self.target.arch):
            raise ValueError(f"num_ctas > 1 not supported on {self.target.arch}")

        # Enable XF32 (TF32) for CDNA3 GPUs
        if self.target.arch == 'gfx942':
            allowed_dot_input_precisions = set(HIPOptions.allowed_dot_input_precisions)
            allowed_dot_input_precisions.update({'tf32'})
            args["allowed_dot_input_precisions"] = tuple(sorted(allowed_dot_input_precisions))

        if "supported_fp8_dtypes" not in opts:
            args["supported_fp8_dtypes"] = tuple(sorted(HIPOptions.supported_fp8_dtypes))

        if self.target.arch == 'gfx950':
            deprecated_fp8_dot_operand_dtypes = set(HIPOptions.deprecated_fp8_dot_operand_dtypes)
            deprecated_fp8_dot_operand_dtypes.update({"fp8e5b16", "fp8e4b8"})
            args["deprecated_fp8_dot_operand_dtypes"] = tuple(sorted(deprecated_fp8_dot_operand_dtypes))

        if "enable_fp_fusion" not in opts:
            args["enable_fp_fusion"] = knobs.language.default_fp_fusion

        if "optimize_epilogue" not in opts:
            args["optimize_epilogue"] = knobs.hcu.optimize_epilogue

        # dtk triton compatibility: consume legacy compiler.py options and ignore.
        opts.pop("num_ldmatrixes", None)
        opts.pop("enable_mmacfuse", None)
        opts.pop("reorder_instr", None)

        args.update({k: opts[k] for k in HIPOptions.__dataclass_fields__.keys() \
                     if k in opts and opts[k] is not None})
        args.update(self.bind_layout_num_warps(opts))

        # Consume the legacy `instruction_sched_variant` option and map it to
        # `schedule_hint`. If both are present, keep the explicit schedule_hint.
        if args.get("schedule_hint", "none") == "none" and legacy_sched_variant is not None:
            args["schedule_hint"] = legacy_sched_variant

        if args.get("wasp_enabled"):
            if args.get("wdra_enabled"):
                assert args["wasp_num_load_warps"] == 4
                assert args["wasp_num_mma_warps"] in [4, 8]
            else:
                args.pop("wdra_num_load_regs", None)
                args.pop("wdra_num_mma_regs_main", None)
                args.pop("wdra_num_mma_regs_tail", None)
        else:
            assert not args.get("wdra_enabled"), "wdra_enabled is only supported when wasp_enabled is True"
            args.pop("wasp_num_load_warps", None)
            args.pop("wasp_num_mma_warps", None)
            args.pop("wdra_num_load_regs", None)
            args.pop("wdra_num_mma_regs_main", None)
            args.pop("wdra_num_mma_regs_tail", None)

        return HIPOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
        )

    def get_codegen_implementation(self, options):
        return {"min_dot_size": get_min_dot_size(self.target)}

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.hip import libdevice
        # from triton.language.extra.hip import librocshmem_device
        from triton.language.extra.hip import libnvshmem_device

        return {
            "triton.language.extra.libdevice": libdevice, "triton.language.extra.libshmem_device": libnvshmem_device
        }

    def load_dialects(self, ctx):
        distributed.ir.load_dialects(ctx)
        hcu.load_dialects(ctx)
        tle.load_dialects(ctx)
        if COMMON_IR_ENABLED:
            tle.load_tile_dialects(ctx)
        if HIPBackend.instrumentation:
            HIPBackend.instrumentation.load_dialects(ctx)

    @staticmethod
    def is_within_2gb(arg):
        import torch

        MAX_INT_32 = 2**31 - 1
        if hasattr(arg, "ptr_range"):
            return arg.ptr_range() <= MAX_INT_32
        if isinstance(arg, torch.Tensor) and hasattr(arg, "untyped_storage"):
            return arg.untyped_storage().size() <= MAX_INT_32
        return False

    @staticmethod
    def parse_attr(desc):
        ret = BaseBackend.parse_attr(desc)
        if "S" in desc:
            ret += [["tt.pointer_range", 32]]
        return ret

    @staticmethod
    def get_tensor_specialization(arg, **kwargs):
        ret = BaseBackend.get_tensor_specialization(arg, **kwargs)
        if knobs.hcu.use_buffer_ops and HIPBackend.is_within_2gb(arg):
            ret += "S"
        return ret

    @staticmethod
    def path_to_rocm():
        rocm_path = os.getenv("ROCM_PATH")
        if rocm_path is not None:
            return rocm_path

        candidates = [Path("/opt/rocm"), Path("/opt/dtk")]
        for candidate in candidates:
            if candidate.is_dir():
                return str(candidate)

        return str(candidates[0])

    @staticmethod
    def path_to_rocm_llvm():
        rocm_path = Path(HIPBackend.path_to_rocm())
        llvm_subdir = "aillvm" if rocm_path.name == "dtk" else "llvm"
        return rocm_path / llvm_subdir

    @staticmethod
    def path_to_rocm_lld():
        llvm_path = HIPBackend.path_to_rocm_llvm()
        # Check env path for ld.lld
        lld_env_path = knobs.hcu.lld_path
        if lld_env_path is not None:
            lld = Path(lld_env_path)
            if lld.is_file():
                return lld
        # Check backend for ld.lld (used for pytorch wheels)
        lld = Path(__file__).parent / "llvm/bin/ld.lld"
        if lld.is_file():
            return lld
        lld = llvm_path / "bin/ld.lld"
        if lld.is_file():
            return lld
        lld = Path("/usr/bin/ld.lld")
        if lld.is_file():
            return lld
        raise Exception(f"ROCm linker not found under {llvm_path}/bin/ld.lld. "
                        "Set 'TRITON_HIP_LLD_PATH' to its path.")

    @staticmethod
    def path_to_rocm_clang():
        llvm_path = HIPBackend.path_to_rocm_llvm()
        # Check env path for clang
        clang_env_path = os.getenv("TRITON_HIP_CLANG_PATH",
                                   # By default, use clang-18
                                   str(llvm_path / "bin/clang-18"))
        if clang_env_path is not None:
            clang = Path(clang_env_path)
            if clang.is_file():
                return clang
        clang = llvm_path / "bin/clang"
        if clang.is_file():
            return clang
        clang = Path("/usr/bin/clang")
        if clang.is_file():
            return clang
        raise Exception(f"ROCm compiler not found under {llvm_path}/bin/clang. "
                        "Set 'TRITON_HIP_CLANG_PATH' to its path.")

    @staticmethod
    def _get_clang_args(metadata, options):
        arch_args = {
            "gfx928": [
                "-mllvm=-support-512-vgprs=true",
            ],
            "gfx936": [
                "-mllvm=-support-768-vgprs=true",
            ],
            "gfx938": [
                "-mllvm=-support-768-vgprs=true",
            ],
            "gfx946": [
                "-mllvm=-support-512-vgprs=true",
            ],
            "gfx92a": [
                "-mllvm=-support-512-vgprs=true",
            ],
        }
        if options.arch in arch_args:
            options_args = arch_args[options.arch]
        else:
            raise ValueError(f"Unknown arch: {options.arch}")

        version_args = {
            "18": [
                "-mllvm=-enable-hcu-approx-func-fp-math=true",
                "-mllvm=-hcu-update-wait-by-reverse-search=true",
            ],
        }
        clang_out = subprocess.check_output([HIPBackend.path_to_rocm_clang(), "--version"])
        match = re.search(r"version\s*(?P<major>\d+)\.(?P<minor>\d+)([\d.]+)?", clang_out.decode())
        clang_major = match.group("major")
        clang_minor = match.group("minor")
        if clang_major in version_args:
            options_args.extend(version_args[clang_major])

        if options.sched_latency != 'none':
            sched_latency_args = {
                "mmac5-ds10":
                ["-mllvm=-enable-latency-hack=true", "-mllvm=-mmac-latency=5", "-mllvm=-ds-load-store-latency=10"],
                "mmac5-ds6":
                ["-mllvm=-enable-latency-hack=true", "-mllvm=-mmac-latency=5", "-mllvm=-ds-load-store-latency=6"],
            }
            if options.sched_latency in sched_latency_args:
                options_args.extend(sched_latency_args[options.sched_latency])
            else:
                raise ValueError(f"Unsupported scheduling latency: {options.sched_latency}")

        clang_args = [
            "-target",
            hcu.TARGET_TRIPLE,
            f"-mcpu={options.arch}:xnack-",
            "-mllvm=-check-valu-data-forward-hazards=0",
            "-mllvm=-disable-cluster-lds-memops=true",
            # Note: when register spill after ds_read_matrix, result is wrong for compiler backend. disable current.
            "-mllvm=-hcu-pre-emit-load-store-opt=false",
            "-mllvm=-vgpr-greedy-alloc-mode=local-wave" if options.wdra_enabled else "",
            *options_args,
            "-O3",
        ]

        return clang_args

    @staticmethod
    def make_ttir(mod, metadata, options):
        # flagtree tle raw: dushmemx_cumodule_init runs after the hsaco is loaded.
        kernel_init_hooks = mod.get_operation().get_str_attr("tle.raw.kernel_init_hooks")
        metadata["kernel_init_hooks"] = kernel_init_hooks.split(",") if kernel_init_hooks else []

        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        if COMMON_IR_ENABLED:
            tle.passes.commonir.add_to_ttgir(pm, False)
        passes.ttir.add_rewrite_tensor_pointer(pm)
        passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_combine(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def _make_ttgir_before_layout_slot(mod, options):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        # Fuse node transfers before inserting the implicit runtime arguments,
        # while pointer bindings still refer to the original argument indices.
        tle.passes.add_fuse_node_remote_transfers(pm)
        if DistributedRtContext().is_lite_mode:
            tle.passes.add_params_for_distribution(pm)
        passes.ttir.add_convert_to_ttgpuir(pm, f"hip:{options.arch}", options.num_warps, options.warp_size,
                                           options.num_ctas)
        tle.raw_passes.add_tle_convert_arg_to_memdesc(pm)
        tle.raw_passes.add_tle_remove_redundant_copy(pm)
        # flagtree tle: lower tle.extract_tile
        tle.passes.add_lower_extract_tile(pm)
        # flagtree tle: lower tle.insert_tile
        tle.passes.add_lower_insert_tile(pm)
        # TritonDistributed Extension
        # distributed.passes.ttir.add_convert_to_ttgpuir_ext(pm, f"hip:{options.arch}", options.num_warps,
        #                                                    options.warp_size, options.num_ctas)
        pm.run(mod, 'make_ttgir_early')
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        emuTF32 = False
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_process_shared_memory_hint(pm)  # flagtree hints
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        return pm

    @staticmethod
    def make_ttgir_layout_prefix(mod, options, *, prepare_addresses=True):
        pm = HIPBackend._make_ttgir_before_layout_slot(mod, options)
        if (prepare_addresses and options.layout_analytic_profile and options.layout_analytic_deployment == "guarded"
                and not options.layout_analytic_thread_locality
                and knobs.hcu.use_buffer_ops):
            profile = json.loads(options.layout_analytic_profile)
            if "buffer_memory" in profile or "buffer_concurrency" in profile:
                # Normalize addresses once per wave branch. Layout trials only
                # materialize encodings and score the resulting early TTGIR.
                HIPBackend._add_ttgir_address_passes(pm, options)
        pm.run(mod, 'make_ttgir_layout_prefix')

    @staticmethod
    def _layout_address_options(options):
        return dict(arch=options.arch, buffer_ops=knobs.hcu.use_buffer_ops,
                    buffer_atomics=knobs.hcu.use_buffer_atomics,
                    small_tensor_range=knobs.hcu.buffer_ops_analyze_small_tensor_range)

    @staticmethod
    def _add_ttgir_address_passes(pm, options):
        hcu.passes.ttgpuir.add_layout_address_passes(pm, **HIPBackend._layout_address_options(options))

    @staticmethod
    def make_ttgir(mod, metadata, options, *, validated_stages=None):
        if options.layout_analytic_profile:
            if options.layout_analytic_deployment == "unified":
                from .layout_wave_pipeline import compile_wave
                return compile_wave(mod, metadata, options, HIPBackend, validated_stages)
            return search_analytic_layouts(mod, metadata, options, HIPBackend,
                                           validated_stages=validated_stages)
        if options.layout_num_warps:
            return search_num_warps(mod, metadata, options, HIPBackend)
        pm = HIPBackend._make_ttgir_before_layout_slot(mod, options)
        # Both independent scoring passes run at the user-selected early slot.
        # Model scoring has no operator-family or ProgramCost fallback route.
        _layout_kind = _layout_tuning_pass_kind()
        if options.layout_analytic_mmac_operand_placement:
            if _layout_kind is not None or os.environ.get("FLAGTREE_NICETREE_DP", "") not in ("", "0", "false"):
                raise ValueError("early MMAC operand placement requires the ordinary early layout pipeline")
            pm.run(mod, 'make_ttgir_layout_prefix')
            plan = hcu.select_early_mmac_operand_placement(mod, options.kpack, options.matrix_instr_nonkdim,
                                                           options.mmac_layout_force)
            mod = HIPBackend.make_ttgir_after_layout_slot(mod, metadata, options)
            selection = json.loads(plan)
            metadata["layout_analytic_mmac_placement"] = {
                "early_selection": selection,
                "materialization": (json.loads(hcu.apply_early_mmac_operand_placement(mod, plan))
                                    if selection["available"] else {"available": False}),
            }
            return mod
        if _layout_kind == "model":
            hcu.passes.ttgpuir.add_layout_model_tuning(
                pm, options.num_stages, options.arch, options.matrix_instr_nonkdim,
                options.kpack, options.mmac_layout_force, options.layout_execution_context)
        elif _layout_kind == "program-cost":
            hcu.passes.ttgpuir.add_layout_program_cost_tuning(pm)
        return HIPBackend.make_ttgir_after_layout_slot(mod, metadata, options, pm)

    @staticmethod
    def make_ttgir_after_layout_slot(mod, metadata, options, pm=None):
        """Shared production suffix starting at the layout tuning slot.

        Ordinary compilation passes its existing manager to preserve the
        complete pass sequence. Explicit candidate replay starts a manager
        here and therefore runs exactly the same following transforms.
        """
        if options.layout_analytic_profile:
            if pm is not None:
                raise ValueError("analytic candidates must already be at the declared early slot")
            # Version 1 is a closed blocked/slice semantic scope. Preserve its
            # exact ownership until direct LLVM conversion; later layout and
            # thread-locality choices would invalidate early service geometry.
            metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
            metadata["layout_analytic_pipeline"] = "preserved-early-blocked-v1"
            return mod
        if pm is None:
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
        # Same native builders as the model's read-only candidate projection.
        hcu.passes.ttgpuir.add_layout_thread_locality_and_tle(pm)
        #: ---- nice 树 DP 的**独立开关**（论文 §3.2.1，实验用） ------------------
        #:
        #: ⚠️ 注意**改这里**，不是 `compiler.py`：那个文件末尾把 `HIPBackend` 整个替换成了
        #: `compiler_hcu.HIPBackend`（`from .compiler_hcu import HIPBackend ... HIPBackend =
        #: HCUHIPBackend`），所以在 `compiler.py` 里改 `make_ttgir` 是一段**死代码** ——
        #: 症状是"开关设了、pass 也注册了，但一次都不跑"。
        #:
        #: `FLAGTREE_NICETREE_DP=1` 时用 DP 取代**做 layout 决策的那一步**；
        #: `FLAGTREE_NICETREE_DP_SLOT` 选换哪一格（两格看到的 IR 完全不同）：
        #:
        #:   `matmul`（默认）：取代 `accelerate-matmul`（**早**）。这时 IR 里 dot 的累加器
        #:       是 `#blocked`、操作数是 `#ttg.dot_op<{parent = #blocked}>`，**没有 smem
        #:       流水线、没有 `hcug.buffer_*`** —— 和"在最终形态 dump 上测出来的价表"
        #:       对不上（见 HANDOFF §3.5）。
        #:   `mls`：取代 `mls-encoding-insertion`（**晚**，`accelerate-matmul` 照旧跑）。
        #:       这时 dot 已经是 `#mma`/`dot_op@#mma`，但 `ttg.local_*` 还没被流水线造出来。
        #:
        #: 两条路后面那条 `remove_layout_conversions` 照旧收尾（convert 由"相邻两端 layout
        #: 不同"在收尾时插，所以 DP 看到的都是**还没有 convert** 的 IR）。
        #: 不设开关时走原管线，逐字节可比（A/B 与回退）。
        #: `..._PRICE` / `..._GRAPH` / `..._DUMP` 分别是价表 JSON / 决策图 JSON / dump 路径。
        _dp_on = os.environ.get("FLAGTREE_NICETREE_DP", "") not in ("", "0", "false")
        _dp_slot = os.environ.get("FLAGTREE_NICETREE_DP_SLOT", "matmul")
        _dp_at_matmul = _dp_on and _dp_slot == "matmul"
        _dp_at_mls = _dp_on and _dp_slot == "mls"
        if _dp_at_matmul:
            if os.environ.get("FLAGTREE_NICETREE_DP_DEBUG"):
                import sys as _sys
                print("[nice-tree-dp] switch: slot=matmul env=%r price=%r graph=%r dump=%r topk=%r"
                      % (os.environ.get("FLAGTREE_NICETREE_DP"),
                         os.environ.get("FLAGTREE_NICETREE_DP_PRICE"),
                         os.environ.get("FLAGTREE_NICETREE_DP_GRAPH"),
                         os.environ.get("FLAGTREE_NICETREE_DP_DUMP"),
                         os.environ.get("FLAGTREE_NICETREE_DP_TOPK")),
                      file=_sys.stderr)
            hcu.passes.ttgpuir.add_nice_tree_layout_dp(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        else:
            hcu.passes.ttgpuir.add_layout_matmul_prefix(
                pm, options.arch, options.matrix_instr_nonkdim,
                options.kpack, options.mmac_layout_force)
        if options.optimize_epilogue:
            hcu.passes.ttgpuir.add_optimize_epilogue(pm)
        hcu.passes.ttgpuir.add_optimize_dot_operands(pm, options.arch)

        #: 第二格：`FLAGTREE_NICETREE_DP_SLOT=mls` 时由 DP 接手这一步要定的 encoding。
        if _dp_at_mls:
            if os.environ.get("FLAGTREE_NICETREE_DP_DEBUG"):
                import sys as _sys
                print("[nice-tree-dp] switch: slot=mls env=%r price=%r graph=%r dump=%r topk=%r"
                      % (os.environ.get("FLAGTREE_NICETREE_DP"),
                         os.environ.get("FLAGTREE_NICETREE_DP_PRICE"),
                         os.environ.get("FLAGTREE_NICETREE_DP_GRAPH"),
                         os.environ.get("FLAGTREE_NICETREE_DP_DUMP"),
                         os.environ.get("FLAGTREE_NICETREE_DP_TOPK")),
                      file=_sys.stderr)
            hcu.passes.ttgpuir.add_nice_tree_layout_dp(pm)
        else:
            hcu.passes.ttgpuir.add_mls_encoding_insertion(pm)
        passes.ttgpuir.add_remove_layout_conversions(pm)

        hcu.passes.ttgpuir.add_hoist_layout_conversions(pm)

        passes.ttgpuir.add_fuse_nested_loops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)

        global_prefetch = getattr(knobs.hcu, "global_prefetch", 0)
        local_prefetch = getattr(knobs.hcu, "local_prefetch", 0)
        use_async_copy = knobs.hcu.use_async_copy

        # The `local-prefetch` scheduling variant requires turning on buffer ops.
        if options.schedule_hint == "local-prefetch":
            global_prefetch = 1

        async_copy_single_buffer = options.async_copy_use_single_buffer and (options.num_stages == 2
                                                                             and not global_prefetch)
        hcu.passes.ttgpuir.add_mls_stream_pipeline(pm, options.num_stages, global_prefetch, async_copy_single_buffer)

        use_block_pingpong = is_pingpong_schedule_enabled(options.arch, use_async_copy)
        hcu.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)

        if not options.wasp_enabled:
            if hasattr(hcu.passes.ttgpuir, "add_stream_pipeline"):
                hcu.passes.ttgpuir.add_stream_pipeline(pm, options.num_stages, global_prefetch, local_prefetch,
                                                       use_async_copy, use_block_pingpong)
            else:
                hcu.passes.ttgpuir.add_pipeline(pm, use_async_copy, use_block_pingpong)
        if use_async_copy:
            hcu.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch)
        passes.common.add_canonicalizer(pm)
        if options.schedule_hint.lower() != "none":
            for hint in options.schedule_hint.split(","):
                hcu.passes.ttgpuir.insert_instruction_sched_hints(pm, hint)
        passes.ttgpuir.add_remove_layout_conversions(pm)

        hcu.passes.ttgpuir.add_mls_lowering_pass(pm)

        passes.ttgpuir.add_reduce_data_duplication(pm)
        if is_in_thread_transpose_enabled(options.arch):
            hcu.passes.ttgpuir.add_in_thread_transpose(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        hcu.passes.ttgpuir.add_reorder_instructions(pm)
        if use_block_pingpong and options.num_stages > 1:
            hcu.passes.ttgpuir.add_block_pingpong(pm, options.num_stages)

        if options.wasp_enabled:
            passes.ttgpuir.add_warp_specialize_hcu(pm, 2, options.wdra_enabled, options.wasp_num_load_warps,
                                                   options.wasp_num_mma_warps)
            hcu.passes.ttgpuir.add_accelerate_matmul(pm, options.arch, options.matrix_instr_nonkdim, options.kpack,
                                                     options.mmac_layout_force)
            passes.ttgpuir.add_remove_layout_conversions(pm)
            if options.optimize_epilogue:
                hcu.passes.ttgpuir.add_optimize_epilogue(pm)
            passes.ttgpuir.add_optimize_dot_operands(pm, True)
            hcu.passes.ttgpuir.add_hoist_layout_conversions(pm)

        HIPBackend._add_ttgir_address_passes(pm, options)
        if 1:  #use_async_copy:
            hcu.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
        pm.run(mod, 'make_ttgir')
        metadata["tle_node_buffer_bindings"] = mod.get_operation().get_str_attr("tle.node_buffer_bindings") or ""
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def gluon_to_ttgir(src, metadata, options):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def make_llir(src, metadata, options):
        mod = src
        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        hcu.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
        # custom_lds_size is an experimental parameter that defines amount of LDS available
        # for one thread block. Measured in bytes.
        #
        # If custom_lds_size = 0, pass will consider all LDS is available for one threads block,
        # LDS size is determined by provided arch name.
        custom_lds_size = 0
        hcu.passes.ttgpuir.add_optimize_lds_usage(pm, options.arch, custom_lds_size)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        passes.convert.add_index_to_llvmir(pm)

        hcu.passes.ttgpuir.add_allocate_shared_memory(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        from .deferred_raw import (deferred_raw_materialize, finish_deferred_raw_materialize)
        deferred_raw_materialize(mod, pm)
        # Before inline: remember tle.raw so make_amdgcn can opt into dcc.
        metadata["hcu_tle_raw"] = "tle.dsl_region" in str(mod)
        tle.raw_passes.add_tle_dsl_region_inline(pm)
        kernel_name = mod.get_entry_func_name()
        # instrumentation point here so we can override IRs above (e.g., ttir and ttgir)
        if HIPBackend.instrumentation:
            HIPBackend.instrumentation.patch("ttgpuir_to_llvmir", pm, mod.context)
        ## __HIP_FTZ is used to control the denorm flushing behavior of exp2 op as follows:
        ## 1. If __HIP_FTZ = 1, exp2 flushes denorms in input and output regardless
        ##    of the value of kernel arg `allow_flush_denorm`.
        ## 2. If __HIP_FTZ = 0, whether exp2 flushes denorms in input and output
        ##    depends on the value of kernel arg `allow_flush_denorm`.
        ## 3. __HIP_FTZ is default to 1 and not exposed as a kernel argument.
        ##    For now it is used as a controller for developers only.
        __HIP_FTZ = True
        hcu.passes.ttgpuir.add_to_llvmir(pm, options.arch, __HIP_FTZ)
        hcu.passes.ttgpuir.set_func_inline_attrs(pm, options.arch)
        # TritonDistributed Extension: distributed -> llvm
        distributed.passes.ttgpuir.hcu.add_distributed_to_llvm(pm, options.arch, __HIP_FTZ)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)

        passes.convert.add_cf_to_llvmir(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)

        if options.wasp_enabled:
            hcu.passes.ttgpuir.add_warp_specialize_to_llvm(pm, options.arch, options.wasp_num_load_warps,
                                                           options.wasp_num_mma_warps, options.wdra_enabled,
                                                           options.wdra_num_load_regs or 0,
                                                           options.wdra_num_mma_regs_main or 0,
                                                           options.wdra_num_mma_regs_tail or 0)
            passes.convert.add_arith_to_llvmir(pm)
            passes.common.add_canonicalizer(pm)
            passes.common.add_cse(pm)
            passes.common.add_symbol_dce(pm)

        if options.schedule_hint.lower() != "none":
            hcu.passes.ttgpuir.lower_instruction_sched_hints(pm, options.arch, options.num_stages)

        # This can not be moved below the di_scope pass
        if HIPBackend.instrumentation:
            HIPBackend.instrumentation.patch("llvmir_to_llvm", pm, mod.context)

        if not knobs.compilation.disable_line_info and not knobs.compilation.dump_ir_extract_di_local_variables:
            passes.llvmir.add_di_scope(pm)

        hcu.passes.ttgpuir.add_builtin_func_to_llvmir(pm, __HIP_FTZ)
        # TritonDistributed Extension: libdevice -> llvm
        distributed.passes.ttgpuir.hcu.add_lib_device_to_llvmir(pm, __HIP_FTZ)
        pm.run(mod, 'make_llir')

        finish_deferred_raw_materialize()

        if knobs.compilation.dump_ir_extract_di_local_variables:
            # comments below on why separate it
            if not knobs.compilation.disable_line_info:
                pm = ir.pass_manager(mod.context)
                pm.enable_debug()
                passes.llvmir.add_di_scope(pm)
                pm.run(mod, 'make_llir.disable_line_info')

            # insert dbg intrinsic with several DI Attribute including source
            # var name and type info note: unknown reason for now, but this
            # pass and add_di_scope has to be run separately, otherwise if we
            # put them into previous pipline, it trigger a segmentfault without
            # any error message; could be due to a bug in mlir or pybind11
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.llvmir.add_di_local_variable(pm)
            pm.run(mod, 'make_llir.dump_ir_extract_di_local_variables')

        # LLVM-IR (MLIR) -> LLVM-IR (LLVM)
        llvm.init_targets()
        context = llvm.context()
        llvm_mod = llvm.to_module(mod, context)
        hcu.attach_target_triple(llvm_mod)
        target_features = ''
        if knobs.compilation.enable_asan:
            target_features = '+xnack'
        llvm.attach_datalayout(llvm_mod, hcu.TARGET_TRIPLE, options.arch, target_features)

        # Set various control constants on the LLVM module so that device
        # libraries can resolve references to them.
        hcu.set_isa_version(llvm_mod, options.arch)
        hcu.set_abi_version(llvm_mod, 500)
        hcu.set_bool_control_constant(llvm_mod, "__oclc_finite_only_opt", False)
        hcu.set_bool_control_constant(llvm_mod, "__oclc_correctly_rounded_sqrt32", True)
        hcu.set_bool_control_constant(llvm_mod, "__oclc_unsafe_math_opt", False)
        hcu.set_bool_control_constant(llvm_mod, "__oclc_wavefrontsize64", options.warp_size == 64)

        # WarpSpecialize Passes would set this attribute
        total_num_warps = src.get_int_attr("ttg.total-num-warps")
        total_num_warps = total_num_warps if total_num_warps is not None else options.num_warps

        # Set kernel attributes first given this may affect later optimizations.
        fns = [fn for fn in llvm_mod.get_functions() if not fn.is_declaration() and fn.name == kernel_name]

        # If wdra is enabled, this attribute is required by the LLVM backend.
        if options.wdra_enabled:
            fns[0].add_fn_attr("hcu-wdra-waves-per-tg", str(total_num_warps))
        # The public kernel should be kernel 0.
        fns[0].set_calling_conv(hcu.CALLING_CONV_AMDGPU_KERNEL)
        fns[0].add_fn_attr("amdgpu-flat-work-group-size", f"1,{options.num_warps*options.warp_size}")
        if "memory-bound-attention" in options.schedule_hint.split(','):
            fns[0].add_fn_attr("amdgpu-sched-strategy", "iterative-ilp")
        fns[0].add_fn_attr("uniform-work-group-size", "true")
        # LLVM HCUGPU backend supports the attribute "hcugpu-waves-per-eu"="<min>[, <max>]".
        # This attribute may be attached to a kernel function definition and is an optimization hint.
        # <min> parameter specifies the requested minimum number of waves per EU, and optional <max> parameter
        # specifies the requested maximum number of waves per EU (must be >= <min> if specified).
        # If <max> is omitted, then there is no restriction on the maximum number of waves per EU other than
        # the one dictated by the hardware for which the kernel is compiled. Passing 0, 0 as <min>, <max>
        # implies the default behavior (no limits).
        # Specifying N, N forces LLVM to focus on a single register count, simplifies some heuristics
        # and may improve scheduling.
        # FIXME: Keep legacy HCU behavior from Triton 3.1.x, need check triton-llvm waves_per_eu {0} or {0, 0} why not eliminate
        # fns[0].add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu}, {options.waves_per_eu}")
        fns[0].add_fn_attr("amdgpu-waves-per-eu", f"{options.waves_per_eu}")
        denormal_mode = "preserve-sign" if options.allow_flush_denorm else "ieee"
        fns[0].add_fn_attr("denormal-fp-math-f32", denormal_mode)
        if knobs.compilation.enable_asan:
            fns[0].add_fn_target_feature("+xnack")
            fns[0].add_fn_asan_attr()

        # Hint the compiler that we'd like the firmware to set the kernel arguments
        # to user SGPRs so that the kernel does not need to s_load its arguments
        # from memory.
        hcu.set_all_fn_arg_inreg(fns[0])
        metadata['use_nvshmem'] = False
        for k in llvm_mod.get_functions():
            if "nvshmem" in k.name and k.is_declaration():
                metadata['use_nvshmem'] = True
                break

        metadata['use_dushmem'] = False
        for k in llvm_mod.get_functions():
            if "dushmem" in k.name and k.is_declaration():
                metadata['use_dushmem'] = True
                break

        link_flagcx(llvm_mod, options.extern_libs, llvm, hcu, options.arch)

        if knobs.compilation.enable_asan:
            default_libdir = Path(__file__).parent / 'lib'
            paths = [
                str(default_libdir / 'asanrtl.bc'),
                str(default_libdir / "ocml.bc"),
                str(default_libdir / "ockl.bc")
            ]
            llvm.link_extern_libs(llvm_mod, paths)
        elif options.extern_libs:
            paths = [
                path for (name, path) in options.extern_libs
                if name != "flagcx" and hcu.need_extern_lib(llvm_mod, name)
            ]
            if len(paths) > 0:
                llvm.link_extern_libs(llvm_mod, paths)

        # if options.rocshmem_device_lib and metadata['use_rocshmem']:
        if metadata['use_nvshmem']:
            default_libdir = Path(__file__).parent / 'lib'
            llvm.link_extern_libs(llvm_mod, [str(default_libdir / "libnvshmem_device.bc")])

        llvm.optimize_module(llvm_mod, llvm.OPTIMIZE_O3, options.arch, '', [], options.enable_fp_fusion)

        # Architectures with architected SGPRs store the workgroup id in ttmp9 (X) and ttmp7 (Y[15:0], Z[31:16]).
        # These attributes are used to determine if Z should be masked out when loading Y. They are inferred during
        # optimize_module from calls to @llvm.amdgcn.workgroup.id.x/y/z(). We cannot rely on this because a
        # dispatch dimensions might be used even if there is no program_id() call for it.
        if hcu.has_architected_sgprs(options.arch):
            fns[0].remove_fn_attr("amdgpu-no-workgroup-id-x")
            fns[0].remove_fn_attr("amdgpu-no-workgroup-id-y")
            fns[0].remove_fn_attr("amdgpu-no-workgroup-id-z")

        if knobs.hcu.scalarize_packed_fops:
            hcu.add_scalarize_packed_fops_llvm_pass(fns[0])

        # Get some metadata
        metadata["shared"] = src.get_int_attr("ttg.shared")
        # Imported IR can reach lowering without the frontend launch options.
        has_grid_barrier = (src.get_operation().get_bool_attr("tle.has_grid_barrier")
                            or src.get_int_attr("tle.grid_barrier_scratch_offset") is not None)
        metadata["launch_cooperative_grid"] = options.launch_cooperative_grid or has_grid_barrier
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size") or 0
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment") or 1
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1

        hcu.cleanup_bitcode_metadata(llvm_mod)
        # Disable inlining of print related functions,
        # because inlining of these function could slow down compilation significantly
        hcu.disable_print_inline(llvm_mod)
        return str(llvm_mod)

    ## TODO: [HCU] integrate with rocshmem
    @staticmethod
    def make_amdgcn(src, metadata, options):
        # Find kernel names (there should only be one)
        # We get the name at the last possible step to accommodate `triton.compile`
        # on user-provided LLVM
        names = re.findall(r"define amdgpu_kernel void @([a-zA-Z_][a-zA-Z0-9_]*)", src)
        assert len(names) == 1
        metadata["name"] = names[0]
        # llvm -> hsaco
        flags = []
        # The sink-insts-to-avoid-spills flag asks LLVM backend to sink instructions
        # into loops to avoid register spills in the MachineSinking pass, while it
        # can also lead to regression in some cases. But from current observation,
        # the regression is not significant. It would be better to have some heuristics.
        if options.schedule_hint == 'attention':
            flags.append('sink-insts-to-avoid-spills')
        # features = '-real-true16' if 'gfx11' in options.arch else ''
        # amdgcn = llvm.translate_to_asm(src, hcu.TARGET_TRIPLE, options.arch, features, flags, options.enable_fp_fusion,
        #                                False)
        kernel_ir = str(src)
        # Prefer dcc for tle.raw when IR has no buffer.rsrc (dcc rejects that intrinsic).
        # Path follows FlagTree/DTK layout: {ROCM_PATH|/opt/dtk}/dcc/bin/dcc
        dcc = Path(HIPBackend.path_to_rocm()) / "dcc" / "bin" / "dcc"
        use_dcc = (bool(metadata.get("hcu_tle_raw")) and dcc.is_file()
                   and "llvm.amdgcn.make.buffer.rsrc" not in kernel_ir)
        metadata["hcu_raw_dcc"] = use_dcc
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix=".ll", delete=False) as f:
                llir_file = f.name
                f.write(kernel_ir)

            asm_file = tempfile.mktemp(suffix=".amdgcn")
            # dcc or aillvm clang: both drive llir -> .s
            asm_compiler = str(dcc) if use_dcc else HIPBackend.path_to_rocm_clang()
            asm_args = (["-target", hcu.TARGET_TRIPLE, f"-mcpu={options.arch}", "-O3"]
                        if use_dcc else HIPBackend._get_clang_args(metadata, options) + flags)

            # Fixme: link it before run llvm.optimize_module()
            if metadata['use_dushmem']:
                from triton.experimental.tle.raw.hcu.dushmem import resolve_dushmem_device_bitcode
                linked_file = tempfile.mktemp(suffix="_linked.bc")
                bitcode = resolve_dushmem_device_bitcode(arch=options.arch)
                llvm_link = str(HIPBackend.path_to_rocm_llvm() / "bin" / "llvm-link")
                link_command = [
                    llvm_link,
                    llir_file,
                    bitcode,
                    "-o",
                    linked_file,
                ]
                subprocess.run(link_command, check=True, capture_output=True, text=True)
                llir_file = linked_file

            # Compile to ASM; if dcc fails, retry with aillvm.
            asm_command = [asm_compiler] + asm_args + [llir_file, "-S", "-o", asm_file]
            result = subprocess.run(asm_command, capture_output=True, text=True)
            if result.returncode != 0 and use_dcc:
                print(f"[hcu_raw_dcc] dcc failed; falling back to aillvm\n{result.stderr}", flush=True)
                metadata["hcu_raw_dcc"] = False
                asm_command = ([HIPBackend.path_to_rocm_clang()] + HIPBackend._get_clang_args(metadata, options) +
                               flags + [llir_file, "-S", "-o", asm_file])
                result = subprocess.run(asm_command, check=True, capture_output=True, text=True)
            elif result.returncode != 0:
                raise subprocess.CalledProcessError(result.returncode, asm_command, result.stdout, result.stderr)
            if options.wdra_enabled:
                print(result.stdout + result.stderr, flush=True)

            with open(asm_file, "r") as fd_out:
                amdgcn = fd_out.read()

        except subprocess.CalledProcessError as e:
            print(f"Compilation failed: {e.stderr}")
            raise HSACOError(f"Compilation failed: {e.stderr}") from e
        except IOError as e:
            print(f"File operation failed: {str(e)}")
            raise HSACOError(f"File operation failed: {str(e)}") from e
        finally:
            # Clean up temporary files
            for file in [llir_file, asm_file]:
                if os.path.exists(file):
                    os.remove(file)
        if knobs.hcu.dump_amdgcn:
            print("// -----// HCUGCN Dump //----- //")
            print(amdgcn)
        return amdgcn

    @staticmethod
    def make_hsaco(src, metadata, options):
        # target_features = ''
        # if knobs.compilation.enable_asan:
        #     target_features = '+xnack'
        # hsaco = hcu.assemble_amdgcn(src, options.arch, target_features)
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix=".s", delete=False) as f:
                asm_file = f.name
                f.write(str(src))

            hsaco_file = tempfile.mktemp(suffix=".hsaco")

            clang_path = HIPBackend.path_to_rocm_clang()
            clang_args = HIPBackend._get_clang_args(metadata, options)
            clang_args = _retarget_clang_args(clang_args, str(src))

            # Linked device libraries can make the emitted assembly require
            # explicit target-ID features (for example sramecc+). Assemble with
            # that exact ID, rather than dropping features from the directive.
            target = re.search(r'^\s*\.amdgcn_target\s+"([^"]+)"', src, re.MULTILINE)
            if target is not None:
                prefix = hcu.TARGET_TRIPLE + "--"
                target_id = target.group(1)
                if not target_id.startswith(prefix):
                    raise HSACOError(f"Unexpected assembly target: {target_id}")
                target_id = target_id[len(prefix):]
                if target_id.split(":", 1)[0] != options.arch.split(":", 1)[0]:
                    raise HSACOError(f"Assembly targets {target_id}, but the kernel targets {options.arch}")
                clang_args = [f"-mcpu={target_id}" if arg.startswith("-mcpu=") else arg for arg in clang_args]

            # Compile to HSACO
            hsaco_command = [clang_path] + clang_args + ["-x", "assembler", asm_file, "-o", hsaco_file]
            subprocess.run(hsaco_command, check=True, capture_output=True, text=True)

            with open(hsaco_file, "rb") as fd_out:
                ret = fd_out.read()

        except subprocess.CalledProcessError as e:
            print(f"Compilation failed: {e.stderr}")
            raise HSACOError(f"Compilation failed: {e.stderr}") from e
        except IOError as e:
            print(f"File operation failed: {str(e)}")
            raise HSACOError(f"File operation failed: {str(e)}") from e

        return ret

    def add_stages(self, stages, options, language):
        # The stage dictionary is created for a single compilation. Keep the
        # validated outputs here, outside persistent metadata and cache keys.
        validated = {} if (
            options.layout_analytic_profile and not knobs.compilation.override
            and not knobs.compilation.use_ir_loc and knobs.runtime.add_stages_inspection_hook is None
        ) else None
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            if validated is None:
                stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options)
            else:
                stages["ttgir"] = lambda src, metadata: self.make_ttgir(
                    src, metadata, options, validated_stages=None if metadata.get("ir_override") else validated)
        elif language == Language.GLUON:
            if options.layout_num_warps:
                raise ValueError("num_warps layout search requires the Triton TTIR frontend")
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options)
        def selected_options(metadata):
            warps = metadata.get("num_warps", options.num_warps)
            return options if warps == options.num_warps else replace(options, num_warps=warps)
        def lower(name, stage, src, metadata):
            if validated:
                output = take_validated_stage(validated, name, src)
                report = metadata["layout_analytic_search"]
                if output is not None:
                    report.setdefault("validated_backend_stages_reused", []).append(name)
                    return output
                report["normal_pipeline_repeats_frozen_winner_lowering"] = True
            return stage(src, metadata, selected_options(metadata))
        stages["llir"] = lambda src, metadata: lower("llir", self.make_llir, src, metadata)
        stages["amdgcn"] = lambda src, metadata: lower("amdgcn", self.make_amdgcn, src, metadata)
        stages["hsaco"] = lambda src, metadata: lower("hsaco", self.make_hsaco, src, metadata)
        if knobs.runtime.add_stages_inspection_hook is not None:
            knobs.runtime.add_stages_inspection_hook(self, stages, options, language, None)

    def hash(self):
        version = subprocess.check_output([HIPBackend.path_to_rocm_clang(), "--version"], encoding='utf-8')
        base = f'{version}-{self.target}'
        kind = _layout_tuning_pass_kind()
        if kind is None:
            if not self.uses_default_layout({}):
                return base
            from .wave_generator.wave_policy import generator_defaults

            generator = generator_defaults()
            suffix = _wave_policy_cache_suffix()
            return base + f"-wave-unified-k{generator['k']}-x{generator['x']}-late-codegen-score-only-width-v18" + suffix
        keys = ("MODE", "TRIALS", "CANDIDATES", "BEAM", "REPLAY_TRIAL", "ALGORITHM", "DP_VARIABLES", "DP_STATES", "ORACLE_SPT_CAP",
                "SEMANTIC_FEATURES", "EXTENDED_ACCESS", "CANDIDATE_POLICY", "CANDIDATE_POOL", "NUM_WARPS")
        config = tuple((key, os.environ.get("FLAGTREE_LAYOUT_TUNING_" + key, "")) for key in keys)
        revision = "v186" if kind == "model" else "v6.6" if kind == "early-analytic" else "v100"
        payload = ("independent-layout-passes-" + revision, _LAYOUT_MODEL_STAGE, kind, config)
        if kind == "early-analytic":
            filename = os.environ.get("FLAGTREE_EARLY_ANALYTIC_PROFILE", "")
            profile_sha = hashlib.sha256(Path(filename).read_bytes()).hexdigest() if filename else "explicit-in-options"
            payload += ("analytic-service-v1-v2-v3+structural-beam+normal-suffix-equivalence-v1",
                        profile_sha, os.environ.get("FLAGTREE_EARLY_ANALYTIC_ALLOW_ASSUMPTIONS", "0"))
            if policy_setting("FLAGTREE_WAVE_LINKED_MATRIX_PRICE") == "1":
                from .layout_linked_matrix_price import POLICY, data as linked_stage_data

                payload += (POLICY, linked_stage_data()['training_sha256'])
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

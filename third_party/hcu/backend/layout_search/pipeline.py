"""Pass order for gfx936 layout planning, scheduling and verified code generation."""
import json
from pathlib import Path

from triton import knobs
from triton._C.libtriton import distributed, hcu, ir, llvm, passes, tle
from triton._common_ir import ENABLED as COMMON_IR_ENABLED
from triton.runtime._distributed import DistributedRtContext
from triton.backends.hcu.compiler_hcu import HIPBackend, is_in_thread_transpose_enabled, is_pingpong_schedule_enabled
from triton.backends.hcu.distributed import link_flagcx


def validate_layout_search_options(options):
    if (options.arch != 'gfx936' or options.warp_size != 64 or options.num_ctas != 1
            or options.wasp_enabled or options.wdra_enabled or is_in_thread_transpose_enabled(options.arch)
            or COMMON_IR_ENABLED or DistributedRtContext().is_lite_mode):
        raise ValueError("Unsupported HCU layout search configuration")


def candidate_shared_bytes(mod, options):
    """Query the official allocator without consuming the scored TTGIR.

    The backend can rewrite conversions to make them fit. Only its actual
    allocation after that optimization includes overlapping scratch lifetimes.
    """
    probe = hcu.layout.clone(mod)
    probe.context = mod.context
    pm = ir.pass_manager(probe.context)
    pm.enable_debug()
    hcu.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
    hcu.passes.ttgpuir.add_optimize_lds_usage(pm, options.arch, 0)
    passes.convert.add_scf_to_cf(pm)
    passes.gluon.add_inliner(pm)
    passes.convert.add_index_to_llvmir(pm)
    hcu.passes.ttgpuir.add_allocate_shared_memory(pm)
    passes.ttgpuir.add_allocate_global_scratch_memory(pm)
    pm.run(probe, 'hcu_layout_shared_capacity')
    return probe.get_int_attr('ttg.shared')


def make_verified_llir(mod, metadata, options):
    """Only sealed IR can cross the worker boundary, never pending raw sources."""
    from .audit import check_shared_allocations
    from .contracts import UnsupportedScope

    metadata["hcu_tle_raw"] = "tle.dsl_region" in str(mod)
    if metadata["hcu_tle_raw"]:
        raise UnsupportedScope("Raw source regions require the original JIT context")

    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    hcu.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
    hcu.passes.ttgpuir.add_optimize_lds_usage(pm, options.arch, 0)
    passes.convert.add_scf_to_cf(pm)
    passes.gluon.add_inliner(pm)
    passes.convert.add_index_to_llvmir(pm)
    hcu.passes.ttgpuir.add_allocate_shared_memory(pm)
    passes.ttgpuir.add_allocate_global_scratch_memory(pm)
    tle.raw_passes.add_tle_dsl_region_inline(pm)
    kernel_name = mod.get_entry_func_name()
    if HIPBackend.instrumentation:
        HIPBackend.instrumentation.patch("ttgpuir_to_llvmir", pm, mod.context)
    hip_ftz = True
    hcu.passes.ttgpuir.add_to_llvmir(pm, options.arch, hip_ftz)
    hcu.passes.ttgpuir.set_func_inline_attrs(pm, options.arch)
    distributed.passes.ttgpuir.hcu.add_distributed_to_llvm(pm, options.arch, hip_ftz)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    passes.convert.add_cf_to_llvmir(pm)
    passes.convert.add_arith_to_llvmir(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    passes.common.add_symbol_dce(pm)
    if options.schedule_hint.lower() != "none":
        hcu.passes.ttgpuir.lower_instruction_sched_hints(pm, options.arch, options.num_stages)
    if HIPBackend.instrumentation:
        HIPBackend.instrumentation.patch("llvmir_to_llvm", pm, mod.context)
    debug_variables = knobs.compilation.dump_ir_extract_di_local_variables
    if not knobs.compilation.disable_line_info and not debug_variables:
        passes.llvmir.add_di_scope(pm)
    hcu.passes.ttgpuir.add_builtin_func_to_llvmir(pm, hip_ftz)
    distributed.passes.ttgpuir.hcu.add_lib_device_to_llvmir(pm, hip_ftz)

    allocations = metadata.get("layout_shared_allocations")
    observe = hcu.layout.observe_lds(pm, list(allocations)) if allocations else None
    pm.run(mod, 'make_llir')
    if observe is not None:
        metadata["layout_observed_lds"] = check_shared_allocations(allocations, json.loads(observe()))
    if debug_variables:
        # The DI variable pass requires a separate run after DI scopes.
        if not knobs.compilation.disable_line_info:
            pm = ir.pass_manager(mod.context)
            pm.enable_debug()
            passes.llvmir.add_di_scope(pm)
            pm.run(mod, 'make_llir.disable_line_info')
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.llvmir.add_di_local_variable(pm)
        pm.run(mod, 'make_llir.dump_ir_extract_di_local_variables')
    hcu.layout.reconcile_casts(mod)

    llvm.init_targets()
    context = llvm.context()
    module = llvm.to_module(mod, context)
    hcu.attach_target_triple(module)
    asan = knobs.compilation.enable_asan
    llvm.attach_datalayout(module, hcu.TARGET_TRIPLE, options.arch, "+xnack" if asan else "")
    hcu.set_isa_version(module, options.arch)
    hcu.set_abi_version(module, 500)
    hcu.set_bool_control_constant(module, "__oclc_finite_only_opt", False)
    hcu.set_bool_control_constant(module, "__oclc_correctly_rounded_sqrt32", True)
    hcu.set_bool_control_constant(module, "__oclc_unsafe_math_opt", False)
    hcu.set_bool_control_constant(module, "__oclc_wavefrontsize64", options.warp_size == 64)

    kernel = next(fn for fn in module.get_functions() if not fn.is_declaration() and fn.name == kernel_name)
    kernel.set_calling_conv(hcu.CALLING_CONV_AMDGPU_KERNEL)
    kernel.add_fn_attr("amdgpu-flat-work-group-size", f"1,{options.num_warps * options.warp_size}")
    if "memory-bound-attention" in options.schedule_hint.split(','):
        kernel.add_fn_attr("amdgpu-sched-strategy", "iterative-ilp")
    kernel.add_fn_attr("uniform-work-group-size", "true")
    kernel.add_fn_attr("amdgpu-waves-per-eu", str(options.waves_per_eu))
    kernel.add_fn_attr("denormal-fp-math-f32", "preserve-sign" if options.allow_flush_denorm else "ieee")
    if asan:
        kernel.add_fn_target_feature("+xnack")
        kernel.add_fn_asan_attr()
    hcu.set_all_fn_arg_inreg(kernel)
    declarations = [fn.name for fn in module.get_functions() if fn.is_declaration()]
    metadata["use_nvshmem"] = any("nvshmem" in name for name in declarations)
    metadata["use_dushmem"] = any("dushmem" in name for name in declarations)
    link_flagcx(module, options.extern_libs, llvm, hcu, options.arch)
    libdir = Path(__file__).parents[1] / "lib"
    if asan:
        llvm.link_extern_libs(module, [str(libdir / name) for name in ("asanrtl.bc", "ocml.bc", "ockl.bc")])
    elif options.extern_libs:
        libraries = [path for name, path in options.extern_libs
                     if name != "flagcx" and hcu.need_extern_lib(module, name)]
        if libraries:
            llvm.link_extern_libs(module, libraries)
    if metadata["use_nvshmem"]:
        llvm.link_extern_libs(module, [str(libdir / "libnvshmem_device.bc")])
    llvm.optimize_module(module, llvm.OPTIMIZE_O3, options.arch, "", [], options.enable_fp_fusion)
    if hcu.has_architected_sgprs(options.arch):
        for axis in "xyz":
            kernel.remove_fn_attr("amdgpu-no-workgroup-id-" + axis)
    if knobs.hcu.scalarize_packed_fops:
        hcu.add_scalarize_packed_fops_llvm_pass(kernel)
    metadata["shared"] = mod.get_int_attr("ttg.shared")
    metadata["launch_cooperative_grid"] = (options.launch_cooperative_grid
        or mod.get_operation().get_bool_attr("tle.has_grid_barrier")
        or mod.get_int_attr("tle.grid_barrier_scratch_offset") is not None)
    for scope in ("global", "profile"):
        metadata[scope + "_scratch_size"] = mod.get_int_attr(f"ttg.{scope}_scratch_memory_size") or 0
        metadata[scope + "_scratch_align"] = mod.get_int_attr(f"ttg.{scope}_scratch_memory_alignment") or 1
    hcu.cleanup_bitcode_metadata(module)
    hcu.disable_print_inline(module)
    return str(module)


def specialize_launch(mod, options, launch_facts):
    validate_layout_search_options(options)
    if launch_facts:
        # Constant masks, strides and loop bounds affect vectorization and
        # the choice of layout. Expose them before the first TTGIR encoding.
        pm = ir.pass_manager(mod.context)
        hcu.layout.add_specialize_launch(pm, launch_facts['grid'], launch_facts['integers'])
        hcu.layout.add_reduction_payload(pm)
        passes.common.add_canonicalizer(pm)
        hcu.layout.add_repeated_reads(pm, options.num_warps)
        if not launch_facts.get('preserve_iteration'):
            hcu.layout.add_active_tile(pm, options.matrix_instr_nonkdim)
        pm.run(mod, 'hcu_layout_specialize_launch')


def make_layout_planning_ttgir(mod, metadata, options):
    validate_layout_search_options(options)
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    # Fuse node transfers before inserting the implicit runtime arguments,
    # while pointer bindings still refer to the original argument indices.
    tle.passes.add_fuse_node_remote_transfers(pm)
    passes.ttir.add_convert_to_ttgpuir(pm, f"hip:{options.arch}", options.num_warps, options.warp_size,
                                       options.num_ctas)
    tle.raw_passes.add_tle_convert_arg_to_memdesc(pm)
    tle.raw_passes.add_tle_remove_redundant_copy(pm)
    # flagtree tle: lower tle.extract_tile
    tle.passes.add_lower_extract_tile(pm)
    # flagtree tle: lower tle.insert_tile
    tle.passes.add_lower_insert_tile(pm)
    pm.run(mod, 'make_ttgir_early')
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    passes.ttgpuir.add_coalesce(pm)
    passes.ttgpuir.add_process_shared_memory_hint(pm)  # flagtree hints
    passes.ttgpuir.add_f32_dot_tc(pm, False)
    passes.common.add_canonicalizer(pm)
    passes.ttgpuir.add_remove_layout_conversions(pm)
    passes.ttgpuir.add_optimize_thread_locality(pm)
    # begin flagtree tle
    tle.passes.add_select_encodings(pm)
    tle.passes.add_insert_local_pointer_barriers(pm)
    tle.passes.add_optimize_local_pointer_loads(pm)
    tle.passes.add_optimize_local_pointer_stores(pm)
    # end flagtree tle
    hcu.passes.ttgpuir.add_accelerate_matmul(pm, options.arch, options.matrix_instr_nonkdim, options.kpack,
                                               options.mmac_layout_force)
    passes.common.add_canonicalizer(pm)
    pm.run(mod, "hcu_layout_planning_snapshot")
    planned = hcu.layout.prepare(mod)
    planned.context = mod.context
    metadata["tle_node_buffer_bindings"] = planned.get_operation().get_str_attr("tle.node_buffer_bindings") or ""
    metadata["tensordesc_meta"] = planned.get_tensordesc_metadata()
    return planned


def make_layout_suffix(mod, metadata, options):
    validate_layout_search_options(options)
    hcu.layout.prepare_in_place(mod)
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    hcu.passes.ttgpuir.add_optimize_dot_operands(pm, options.arch)
    hcu.passes.ttgpuir.add_mls_encoding_insertion(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttgpuir.add_fuse_nested_loops(pm)
    passes.common.add_canonicalizer(pm)
    passes.ttir.add_triton_licm(pm)
    passes.common.add_canonicalizer(pm)

    global_prefetch = getattr(knobs.hcu, "global_prefetch", 0)
    use_async_copy = knobs.hcu.use_async_copy

    # The `local-prefetch` scheduling variant requires turning on buffer ops.
    if options.schedule_hint == "local-prefetch":
        global_prefetch = 1

    async_copy_single_buffer = options.async_copy_use_single_buffer and (options.num_stages == 2
                                                                         and not global_prefetch)
    hcu.passes.ttgpuir.add_mls_stream_pipeline(pm, options.num_stages, global_prefetch, async_copy_single_buffer)

    use_block_pingpong = is_pingpong_schedule_enabled(options.arch, use_async_copy)
    hcu.passes.ttgpuir.add_schedule_loops(pm, options.num_stages)

    hcu.passes.ttgpuir.add_pipeline(pm, use_async_copy, use_block_pingpong)
    if use_async_copy:
        hcu.passes.ttgpuir.add_coalesce_async_copy(pm, options.arch)
    passes.common.add_canonicalizer(pm)
    if options.schedule_hint.lower() != "none":
        for hint in options.schedule_hint.split(","):
            hcu.passes.ttgpuir.insert_instruction_sched_hints(pm, hint)
    hcu.passes.ttgpuir.add_mls_lowering_pass(pm)

    passes.ttgpuir.add_reduce_data_duplication(pm)
    hcu.passes.ttgpuir.add_reorder_instructions(pm)
    if use_block_pingpong and options.num_stages > 1:
        hcu.passes.ttgpuir.add_block_pingpong(pm, options.num_stages)
    if knobs.hcu.use_buffer_ops:
        hcu.passes.ttgpuir.add_canonicalize_pointers(pm)
        passes.common.add_canonicalizer(pm)
        hcu.passes.ttgpuir.add_convert_to_buffer_ops(
            pm,
            options.arch,
            knobs.hcu.use_buffer_atomics,
            knobs.hcu.buffer_ops_analyze_small_tensor_range,
        )
    hcu.passes.ttgpuir.add_fold_true_cmpi(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_symbol_dce(pm)
    hcu.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
    # Packet ownership is fixed after dot and loop scheduling. Keep the
    # conversion arithmetic visible to the TTGIR scorer and anchor audit.
    hcu.layout.add_fp8_conversions(pm)
    pm.run(mod, "hcu_layout_selected_suffix")
    hcu.layout.cse_in_place(mod)
    metadata["tle_node_buffer_bindings"] = mod.get_operation().get_str_attr("tle.node_buffer_bindings") or ""
    metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
    return mod

"""Early planning, layout suffix and selected TTGIR conversion."""
import json
from triton import knobs
from triton._C.libtriton import hcu, ir, passes, tle
from triton.runtime._distributed import DistributedRtContext
from triton.backends.hcu.compiler_hcu import HIPBackend, is_pingpong_schedule_enabled


def run_verified_conversion(pm, mod, metadata):
    """Only sealed IR can cross the worker boundary, never pending raw sources."""
    from .audit import check_shared_allocations
    from .contracts import UnsupportedScope

    if metadata.get("hcu_tle_raw"):
        raise UnsupportedScope("Raw source regions require the original JIT context")
    allocations = metadata.get("layout_shared_allocations")
    observe = hcu.layout.observe_lds(pm, list(allocations)) if allocations else None
    pm.run(mod, 'make_llir')
    if observe is not None:
        metadata["layout_observed_lds"] = check_shared_allocations(allocations, json.loads(observe()))


def _early_pipeline(mod, options):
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
    passes.common.add_canonicalizer(pm)
    passes.ttgpuir.add_remove_layout_conversions(pm)
    passes.ttgpuir.add_optimize_thread_locality(pm)
    # begin flagtree tle
    tle.passes.add_select_encodings(pm)
    tle.passes.add_insert_local_pointer_barriers(pm)
    tle.passes.add_optimize_local_pointer_loads(pm)
    tle.passes.add_optimize_local_pointer_stores(pm)
    # end flagtree tle
    hcu.layout.add_accelerate_matmul_candidates(pm, options.arch, options.matrix_instr_nonkdim, options.kpack,
                                             options.mmac_layout_force)
    return pm


def make_layout_planning_ttgir(mod, metadata, options):
    HIPBackend.validate_layout_search_options(options)
    pm = _early_pipeline(mod, options)
    passes.common.add_canonicalizer(pm)
    pm.run(mod, "hcu_layout_planning_snapshot")
    planned = hcu.layout.prepare(mod)
    planned.context = mod.context
    return HIPBackend._ttgir_metadata(planned, metadata)


def make_layout_suffix(mod, metadata, options):
    HIPBackend.validate_layout_search_options(options)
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
    pm.run(mod, "hcu_layout_selected_suffix")
    hcu.layout.cse_in_place(mod)
    return HIPBackend._ttgir_metadata(mod, metadata)

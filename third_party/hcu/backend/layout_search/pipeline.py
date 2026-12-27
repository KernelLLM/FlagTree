"""Early planning, layout suffix and selected TTGIR conversion."""
import json
from triton._C.libtriton import hcu, ir, passes, tle
from triton._common_ir import ENABLED as COMMON_IR_ENABLED
from triton.runtime._distributed import DistributedRtContext
from triton.backends.hcu.compiler_hcu import HIPBackend, is_in_thread_transpose_enabled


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
    pm = HIPBackend._prepare_llir(probe, options)
    pm.run(probe, 'hcu_layout_shared_capacity')
    return probe.get_int_attr('ttg.shared')


def make_verified_llir(mod, metadata, options):
    """Only sealed IR can cross the worker boundary, never pending raw sources."""
    from .audit import check_shared_allocations
    from .contracts import UnsupportedScope

    pm = HIPBackend._prepare_llir(mod, options)
    kernel_name = HIPBackend._add_llvm_conversion(pm, mod, metadata, options)
    if metadata["hcu_tle_raw"]:
        raise UnsupportedScope("Raw source regions require the original JIT context")
    allocations = metadata.get("layout_shared_allocations")
    observe = hcu.layout.observe_lds(pm, list(allocations)) if allocations else None
    pm.run(mod, 'make_llir')
    if observe is not None:
        metadata["layout_observed_lds"] = check_shared_allocations(allocations, json.loads(observe()))
    HIPBackend._extract_debug_variables(mod)
    hcu.layout.reconcile_casts(mod)
    return HIPBackend._translate_llvm(mod, metadata, options, kernel_name)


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
    pm = HIPBackend._prepare_ttgir(mod, options)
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
    passes.common.add_canonicalizer(pm)
    pm.run(mod, "hcu_layout_planning_snapshot")
    planned = hcu.layout.prepare(mod)
    planned.context = mod.context
    return HIPBackend._ttgir_metadata(planned, metadata)


def make_layout_suffix(mod, metadata, options):
    validate_layout_search_options(options)
    hcu.layout.prepare_in_place(mod)
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    hcu.passes.ttgpuir.add_optimize_dot_operands(pm, options.arch)
    hcu.passes.ttgpuir.add_mls_encoding_insertion(pm)
    passes.common.add_canonicalizer(pm)
    use_block_pingpong = HIPBackend._schedule_ttgir_loops(pm, options)
    hcu.passes.ttgpuir.add_mls_lowering_pass(pm)

    passes.ttgpuir.add_reduce_data_duplication(pm)
    hcu.passes.ttgpuir.add_reorder_instructions(pm)
    if use_block_pingpong and options.num_stages > 1:
        hcu.passes.ttgpuir.add_block_pingpong(pm, options.num_stages)
    HIPBackend._add_buffer_ops(pm, options)
    hcu.passes.ttgpuir.add_fold_true_cmpi(pm)
    passes.common.add_canonicalizer(pm)
    passes.common.add_symbol_dce(pm)
    hcu.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
    # Packet ownership is fixed after dot and loop scheduling. Keep the
    # conversion arithmetic visible to the TTGIR scorer and anchor audit.
    hcu.layout.add_fp8_conversions(pm)
    pm.run(mod, "hcu_layout_selected_suffix")
    hcu.layout.cse_in_place(mod)
    return HIPBackend._ttgir_metadata(mod, metadata)

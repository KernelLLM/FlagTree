"""HCU extensions registered by triton._flagtree_spec."""


def triton_extend_globals(namespace):
    import os
    from triton import knobs
    from .runtime._layout_tune import layout_tune, layout_tune_op, LayoutTuneError
    knobs.enable_layout_tuning = os.environ.get("TRITON_HCU_ENABLE_LAYOUT_TUNING") == "1"
    if knobs.enable_layout_tuning:
        from triton.runtime import _layout_region, jit
        jit._layout = _layout_region
        if _layout_region.launches:
            from triton.compiler import CompiledKernel
            CompiledKernel._bind_runner = _layout_region.direct_runner
    namespace.update(layout_tune=layout_tune, layout_tune_op=layout_tune_op,
                     LayoutTuneError=LayoutTuneError)

"""HCU extensions registered by triton._flagtree_spec."""


def triton_extend_globals(namespace):
    from .runtime._layout_tune import layout_tune, layout_tune_op, LayoutTuneError
    namespace.update(layout_tune=layout_tune, layout_tune_op=layout_tune_op,
                     LayoutTuneError=LayoutTuneError)

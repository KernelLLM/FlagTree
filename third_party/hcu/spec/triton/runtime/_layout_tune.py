"""Public marking API. Compiler and device imports are deferred to first use."""
from collections import OrderedDict
from functools import wraps

from triton.runtime._layout_region import LayoutTuneError


def layout_tune():
    """Mark a JIT launch participating in an HCU operator."""
    from triton.runtime.jit import JITFunction

    def mark(kernel):
        if not isinstance(kernel, JITFunction):
            raise TypeError("@triton.layout_tune() must directly wrap @triton.jit")
        kernel._hcu_layout_tune = True
        return kernel

    return mark


def layout_tune_op():
    """Jointly tune all independent Triton launches in one operator."""
    from triton import knobs
    from triton.runtime._layout_region import active_layout_region, operator_boundary

    def decorate(function):
        cache = OrderedDict()

        @wraps(function)
        def invoke(*args, **kwargs):
            if not knobs.enable_layout_tuning:
                return function(*args, **kwargs)
            if operator_boundary.get() is not None or active_layout_region.get() is not None:
                raise LayoutTuneError(f"{function.__qualname__}: nested layout tuning boundary")
            from triton._common_ir import ENABLED
            if ENABLED:
                raise LayoutTuneError("Set FLAGTREE_COMMON_IR=0 and restart Python to tune HCU layouts")
            from triton.backends.hcu.layout_search.automatic import call_operator
            token = operator_boundary.set(function.__qualname__)
            try:
                return call_operator(function, args, kwargs, cache)
            finally:
                operator_boundary.reset(token)

        invoke._hcu_layout_operator = True
        return invoke

    return decorate

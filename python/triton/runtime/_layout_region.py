"""Inactive-by-default region dispatch hook; no backend/model/device imports.

Only an explicit backend operator API installs a dispatcher. Normal JIT and all
other backend pipelines continue unchanged when this ContextVar is unset.
"""
from contextvars import ContextVar
from contextlib import contextmanager

class LayoutTuneError(RuntimeError):
    """Invalid HCU operator boundary, launch marker, or tuning configuration."""


operator_boundary = ContextVar("hcu_operator_boundary", default=None)
internal_launch = ContextVar("hcu_internal_launch", default=False)
active_layout_region = ContextVar("triton_active_layout_region", default=None)


def require_marker(kernel, position):
    if not getattr(kernel, "_hcu_layout_tune", False):
        raise LayoutTuneError(
            f"{operator_boundary.get()}: unmarked kernel {kernel.__name__} at launch {position}"
        )


@contextmanager
def outside_layout_region():
    token = active_layout_region.set(None)
    internal = internal_launch.set(True)
    try:
        yield
    finally:
        internal_launch.reset(internal)
        active_layout_region.reset(token)

"""Inactive-by-default region dispatch hook; no backend/model/device imports.

Only an explicit backend operator API installs a dispatcher. Normal JIT and all
other backend pipelines continue unchanged when this ContextVar is unset.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import json
import os
from pathlib import Path


class LayoutTuneError(RuntimeError):
    """Invalid HCU operator boundary, launch marker, or tuning configuration."""


prepared_launch = ContextVar("hcu_prepared_launch", default=None)
launches = os.environ.get("TRITON_HCU_LAYOUT_LAUNCHES")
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


@lru_cache(maxsize=1)
def launch_filters():
    try:
        rules = json.loads(Path(launches).read_text())
    except (ValueError, OSError) as error:
        raise LayoutTuneError(f"Cannot read HCU launch filters: {error}") from error
    if not isinstance(rules, dict):
        raise LayoutTuneError("Expected a mapping of JIT kernel names to filters")
    return rules


def _matches(values, filters):
    for selector, allowed in filters.items():
        name, shape, axis = selector.partition('.shape.')
        value = values.get(name)
        if shape:
            import torch
            if not isinstance(value, torch.Tensor) or not axis.isdecimal() or int(axis) >= value.ndim:
                return False
            value = value.shape[int(axis)]
        if type(value) not in (int, str, float, bool) or not any(
                type(value) is type(item) and value == item for item in allowed):
            return False
    return True


def dispatch(jit, kernel, grid, values, kwargs, stream):
    if jit.pre_run_hooks or internal_launch.get():
        return False
    name = f"{jit.module}.{jit.__name__}"
    rules = launch_filters()
    if name not in rules:
        return False
    filters = rules[name]
    if not isinstance(filters, dict) or not filters or not all(
            isinstance(items, list) and items for items in filters.values()):
        raise LayoutTuneError(f"Invalid HCU launch filters for {name}")
    if not _matches(values, filters):
        return False
    from triton.backends.hcu.layout_search.serving import dispatch as serve
    return serve(jit, kernel, grid, values, kwargs, stream)

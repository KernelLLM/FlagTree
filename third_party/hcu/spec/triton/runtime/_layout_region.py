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
replay_index = os.environ.get("TRITON_HCU_LAYOUT_REPLAY_INDEX")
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
    for name, filters in rules.items():
        if not isinstance(filters, dict) or not filters or not all(
                isinstance(items, list) and items for items in filters.values()):
            raise LayoutTuneError(f"Invalid HCU launch filters for {name}")
    return rules


def _matches(values, filters, *, tensor_type=None):
    for selector, allowed in filters.items():
        name, shape, axis = selector.partition('.shape.')
        value = values.get(name)
        if shape:
            if tensor_type is None:
                import torch
                tensor_type = torch.Tensor
            if not isinstance(value, tensor_type) or not axis.isdecimal() or int(axis) >= len(value.shape):
                return False
            value = value.shape[int(axis)]
        if type(value) not in (int, str, float, bool) or not any(
                type(value) is type(item) and value == item for item in allowed):
            return False
    return True


def dispatch(jit, kernel, grid, values, kwargs, stream):
    if jit.pre_run_hooks or jit.launch_metadata or internal_launch.get():
        return False
    if hasattr(kernel, '_hcu_matcher'):
        match = kernel._hcu_matcher
        return match is not None and match(grid, tuple(values.values()), stream, kwargs)
    name = f"{jit.module}.{jit.__name__}"
    if name not in launch_filters():
        return False
    from triton.backends.hcu.layout_search.serving import dispatch as serve
    return serve(jit, kernel, grid, values, kwargs, stream)


def direct_runner(kernel, grid, ordinary):
    """Keep non-HCU kernels and internal IR launches outside serving."""
    if getattr(kernel, '_hcu_matcher', False) is None:
        return ordinary
    from triton.compiler import ASTSource
    if not isinstance(kernel.src, ASTSource):
        return ordinary
    target = kernel.metadata.target
    if (target.backend, target.arch, target.warp_size) != ('hip', 'gfx936', 64):
        return ordinary
    jit = kernel.src.fn
    if (not hasattr(jit, 'arg_names') or not hasattr(jit, 'module') or getattr(jit, '_hcu_layout_tune', False)
            or f'{jit.module}.{jit.__name__}' not in launch_filters()):
        return ordinary
    from triton.backends.hcu.layout_search.serving import direct_runner as bind
    return bind(kernel, grid, ordinary)

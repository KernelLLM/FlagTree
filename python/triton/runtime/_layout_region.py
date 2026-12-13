"""Inactive-by-default region dispatch hook; no backend/model/device imports.

Only an explicit backend operator API installs a dispatcher. Normal JIT and all
other backend pipelines continue unchanged when this ContextVar is unset.
"""
from contextvars import ContextVar
from contextlib import contextmanager

active_layout_region = ContextVar('triton_active_layout_region', default=None)


@contextmanager
def outside_layout_region():
    token = active_layout_region.set(None)
    try:
        yield
    finally:
        active_layout_region.reset(token)

"""Compatibility import for layout_opt.diagnostics.path_cost_breakdown."""

import sys

from .layout_opt.diagnostics import path_cost_breakdown as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

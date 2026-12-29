"""Compatibility import for layout_opt.analysis.heavy_load_order."""

import sys

from .layout_opt.analysis import heavy_load_order as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

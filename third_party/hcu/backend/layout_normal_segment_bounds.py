"""Compatibility import for layout_opt.analysis.segment_bounds."""

import sys

from .layout_opt.analysis import segment_bounds as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

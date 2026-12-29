"""Compatibility import for layout_opt.analysis.dynamic_work."""

import sys

from .layout_opt.analysis import dynamic_work as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

"""Compatibility import for layout_opt.analysis.sector_geometry."""

import sys

from .layout_opt.analysis import sector_geometry as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

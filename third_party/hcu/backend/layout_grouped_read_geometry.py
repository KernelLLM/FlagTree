"""Compatibility import for layout_opt.models.memory.grouped_read_geometry."""

import sys

from .layout_opt.models.memory import grouped_read_geometry as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

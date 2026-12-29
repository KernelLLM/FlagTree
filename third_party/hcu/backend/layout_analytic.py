"""Compatibility import for layout_opt.backend.search."""

import sys

from .layout_opt.backend import search as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

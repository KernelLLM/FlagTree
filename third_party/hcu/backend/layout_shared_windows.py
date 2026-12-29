"""Compatibility import for layout_opt.scheduling.shared_windows."""

import sys

from .layout_opt.scheduling import shared_windows as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

"""Compatibility import for layout_opt.analysis.control_pairing."""

import sys

from .layout_opt.analysis import control_pairing as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

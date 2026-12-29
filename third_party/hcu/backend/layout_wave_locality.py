"""Compatibility import for layout_opt.policy.lane_locality."""

import sys

from .layout_opt.policy import lane_locality as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

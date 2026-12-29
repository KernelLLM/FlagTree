"""Compatibility import for layout_opt.policy.risk."""

import sys

from .layout_opt.policy import risk as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

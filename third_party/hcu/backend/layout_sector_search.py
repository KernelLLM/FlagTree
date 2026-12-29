"""Compatibility import for layout_opt.policy.sector_search."""

import sys

from .layout_opt.policy import sector_search as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

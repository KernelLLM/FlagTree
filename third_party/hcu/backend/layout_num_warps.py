"""Compatibility import for layout_opt.config.width_domain."""

import sys

from .layout_opt.config import width_domain as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

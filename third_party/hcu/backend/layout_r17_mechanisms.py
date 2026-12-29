"""Compatibility import for layout_opt.models.r17_mechanisms."""

import sys

from .layout_opt.models import r17_mechanisms as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

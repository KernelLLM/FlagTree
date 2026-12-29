"""Compatibility import for layout_opt.models.control.scoped_estimate."""

import sys

from .layout_opt.models.control import scoped_estimate as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

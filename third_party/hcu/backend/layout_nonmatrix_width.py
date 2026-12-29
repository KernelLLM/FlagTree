"""Compatibility import for layout_opt.policy.nonmatrix_width."""

import sys

from .layout_opt.policy import nonmatrix_width as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

"""Compatibility import for layout_opt.models.matrix.cost."""

import sys

from .layout_opt.models.matrix import cost as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

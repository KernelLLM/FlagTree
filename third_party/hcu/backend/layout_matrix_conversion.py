"""Compatibility import for layout_opt.models.matrix.conversion."""

import sys

from .layout_opt.models.matrix import conversion as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

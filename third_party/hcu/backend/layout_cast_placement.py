"""Compatibility import for layout_opt.transforms.cast_placement."""

import sys

from .layout_opt.transforms import cast_placement as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

"""Compatibility import for layout_opt.models.matrix.mmac_ranking."""

import sys

from .layout_opt.models.matrix import mmac_ranking as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

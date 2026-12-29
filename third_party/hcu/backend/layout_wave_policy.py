"""Compatibility import for layout_opt.config.presets."""

import sys

from .layout_opt.config import presets as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

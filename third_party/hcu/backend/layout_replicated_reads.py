"""Compatibility import for layout_opt.models.memory.replicated_reads."""

import sys

from .layout_opt.models.memory import replicated_reads as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

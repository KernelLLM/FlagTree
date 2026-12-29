"""Compatibility import for layout_opt.models.exchange.shared_operand."""

import sys

from .layout_opt.models.exchange import shared_operand as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

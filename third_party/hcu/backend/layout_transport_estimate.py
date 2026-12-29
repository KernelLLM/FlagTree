"""Compatibility import for layout_opt.models.exchange.transport_estimate."""

import sys

from .layout_opt.models.exchange import transport_estimate as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

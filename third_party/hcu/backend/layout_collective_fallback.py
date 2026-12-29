"""Compatibility import for layout_opt.policy.collective_fallback."""

import sys

from .layout_opt.policy import collective_fallback as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

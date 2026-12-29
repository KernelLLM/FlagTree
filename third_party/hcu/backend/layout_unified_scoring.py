"""Compatibility import for layout_opt.scheduling.evaluator."""

import sys

from .layout_opt.scheduling import evaluator as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

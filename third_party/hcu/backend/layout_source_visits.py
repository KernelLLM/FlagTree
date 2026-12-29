"""Compatibility import for layout_opt.analysis.source_visits."""

import sys

from .layout_opt.analysis import source_visits as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

"""Compatibility import for layout_opt.analysis.wave_visits."""

import sys

from .layout_opt.analysis import wave_visits as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

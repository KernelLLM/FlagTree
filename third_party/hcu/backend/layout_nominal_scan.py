"""Compatibility import for layout_opt.calibration.nominal_scan."""

import sys

from .layout_opt.calibration import nominal_scan as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

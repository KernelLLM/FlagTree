"""Compatibility import for layout_opt.calibration.physical_tariffs."""

import sys

from .layout_opt.calibration import physical_tariffs as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

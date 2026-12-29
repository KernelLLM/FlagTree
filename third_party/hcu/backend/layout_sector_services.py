"""Compatibility import for layout_opt.calibration.sector_services."""

import sys

from .layout_opt.calibration import sector_services as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

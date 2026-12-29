"""Compatibility import for layout_opt.calibration.linked_matrix_price_data."""

import sys

from .layout_opt.calibration import linked_matrix_price_data as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

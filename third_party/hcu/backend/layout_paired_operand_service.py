"""Compatibility import for layout_opt.calibration.paired_operand_service."""

import sys

from .layout_opt.calibration import paired_operand_service as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

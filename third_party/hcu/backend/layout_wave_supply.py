"""Compatibility import for layout_opt.scheduling.issue_supply."""

import sys

from .layout_opt.scheduling import issue_supply as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

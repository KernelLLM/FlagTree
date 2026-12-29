"""Compatibility import for layout_opt.scheduling.issue_envelope."""

import sys

from .layout_opt.scheduling import issue_envelope as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

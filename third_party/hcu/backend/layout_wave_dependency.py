"""Compatibility import for layout_opt.scheduling.wave_dependency."""

import sys

if __package__:
    from .layout_opt.scheduling import wave_dependency as _impl
else:
    from layout_opt.scheduling import wave_dependency as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

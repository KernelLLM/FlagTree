"""Compatibility import for layout_opt.policy.resident_wave_pair."""

import sys

if __package__:
    from .layout_opt.policy import resident_wave_pair as _impl
else:
    from layout_opt.policy import resident_wave_pair as _impl


def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

"""Legacy entry for layout_opt.diagnostics.late_service."""

import sys

from .layout_opt.diagnostics import late_service as _impl


# Offline receipt readers may call exec_module without registering the wrapper.
def __getattr__(name):
    return getattr(_impl, name)


if __name__ in sys.modules:
    sys.modules[__name__] = _impl

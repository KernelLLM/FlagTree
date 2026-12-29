"""Legacy entry for layout_opt.backend.probe."""

import sys

from .layout_opt.backend import probe as _impl

sys.modules[__name__] = _impl

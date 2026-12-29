"""Legacy entry for layout_opt.diagnostics.shadow."""

import sys

from .layout_opt.diagnostics import shadow as _impl

sys.modules[__name__] = _impl

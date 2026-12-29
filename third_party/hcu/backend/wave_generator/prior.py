"""Legacy entry for layout_opt.generator.prior."""

import sys

if __package__:
    from ..layout_opt.generator import prior as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("prior")

sys.modules[__name__] = _impl

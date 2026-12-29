"""Legacy entry for layout_opt.generator.registered."""

import sys

if __package__:
    from ..layout_opt.generator import registered as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("registered")

sys.modules[__name__] = _impl

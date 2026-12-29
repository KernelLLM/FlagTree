"""Legacy entry for layout_opt.generator.settings."""

import sys

if __package__:
    from ..layout_opt.generator import settings as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("settings")

sys.modules[__name__] = _impl

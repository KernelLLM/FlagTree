"""Legacy entry for layout_opt.generator.mixed_layout."""

import sys

if __package__:
    from ..layout_opt.generator import mixed_layout as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("mixed_layout")

sys.modules[__name__] = _impl

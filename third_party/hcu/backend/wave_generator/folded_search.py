"""Legacy entry for layout_opt.generator.folded_search."""

import sys

if __package__:
    from ..layout_opt.generator import folded_search as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("folded_search")

sys.modules[__name__] = _impl

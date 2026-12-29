"""Legacy entry for layout_opt.generator.component_rank_search."""

import sys

if __package__:
    from ..layout_opt.generator import component_rank_search as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("component_rank_search")

sys.modules[__name__] = _impl

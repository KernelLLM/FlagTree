"""Legacy entry for layout_opt.generator.ranked_frontier_cache."""

import sys

if __package__:
    from ..layout_opt.generator import ranked_frontier_cache as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("ranked_frontier_cache")

sys.modules[__name__] = _impl

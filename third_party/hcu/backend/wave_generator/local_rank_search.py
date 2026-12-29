"""Legacy entry for layout_opt.generator.local_rank_search."""

import sys

if __package__:
    from ..layout_opt.generator import local_rank_search as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("local_rank_search")

sys.modules[__name__] = _impl

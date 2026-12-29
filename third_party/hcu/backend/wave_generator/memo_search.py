"""Legacy entry for layout_opt.generator.memo_search."""

import sys

if __package__:
    from ..layout_opt.generator import memo_search as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("memo_search")

sys.modules[__name__] = _impl

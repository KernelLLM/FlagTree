"""Legacy entry for layout_opt.generator.budgeted_search."""

import sys

if __package__:
    from ..layout_opt.generator import budgeted_search as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("budgeted_search")

sys.modules[__name__] = _impl

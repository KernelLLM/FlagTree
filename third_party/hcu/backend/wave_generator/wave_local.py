"""Legacy entry for layout_opt.generator.local_reduction."""

import sys

if __package__:
    from ..layout_opt.generator import local_reduction as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("local_reduction")

sys.modules[__name__] = _impl

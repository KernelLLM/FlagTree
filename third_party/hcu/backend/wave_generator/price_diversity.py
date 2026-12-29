"""Legacy entry for layout_opt.generator.price_diversity."""

import sys

if __package__:
    from ..layout_opt.generator import price_diversity as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("price_diversity")

sys.modules[__name__] = _impl

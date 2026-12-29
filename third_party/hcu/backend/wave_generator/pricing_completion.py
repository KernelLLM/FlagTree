"""Legacy entry for layout_opt.generator.pricing_completion."""

import sys

if __package__:
    from ..layout_opt.generator import pricing_completion as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("pricing_completion")

sys.modules[__name__] = _impl

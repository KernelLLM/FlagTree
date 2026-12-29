"""Legacy entry for layout_opt.generator.region_lower_bound."""

import sys

if __package__:
    from ..layout_opt.generator import region_lower_bound as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("region_lower_bound")

sys.modules[__name__] = _impl

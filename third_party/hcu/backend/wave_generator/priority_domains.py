"""Legacy entry for layout_opt.generator.priority_domains."""

import sys

if __package__:
    from ..layout_opt.generator import priority_domains as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("priority_domains")

sys.modules[__name__] = _impl

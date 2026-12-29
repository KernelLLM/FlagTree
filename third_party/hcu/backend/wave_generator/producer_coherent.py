"""Legacy entry for layout_opt.generator.producer_coherent."""

import sys

if __package__:
    from ..layout_opt.generator import producer_coherent as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("producer_coherent")

sys.modules[__name__] = _impl

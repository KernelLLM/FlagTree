"""Legacy entry for layout_opt.generator.ranked_conversion_factorization."""

import sys

if __package__:
    from ..layout_opt.generator import ranked_conversion_factorization as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("ranked_conversion_factorization")

sys.modules[__name__] = _impl

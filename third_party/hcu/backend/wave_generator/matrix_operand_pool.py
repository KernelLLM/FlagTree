"""Legacy entry for layout_opt.generator.matrix_operand_pool."""

import sys

if __package__:
    from ..layout_opt.generator import matrix_operand_pool as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("matrix_operand_pool")

sys.modules[__name__] = _impl

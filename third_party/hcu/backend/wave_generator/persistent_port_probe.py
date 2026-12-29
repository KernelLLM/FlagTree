"""Legacy entry for layout_opt.generator.persistent_port_probe."""

import sys

if __package__:
    from ..layout_opt.generator import persistent_port_probe as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("persistent_port_probe")

sys.modules[__name__] = _impl

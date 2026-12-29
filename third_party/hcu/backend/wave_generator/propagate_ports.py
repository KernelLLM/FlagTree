"""Legacy entry for layout_opt.generator.propagate_ports."""

import sys

if __package__:
    from ..layout_opt.generator import propagate_ports as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("propagate_ports")

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl

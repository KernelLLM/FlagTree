"""Legacy entry for layout_opt.generator.verify_port_writeback."""

import sys

if __package__:
    from ..layout_opt.generator import verify_port_writeback as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("verify_port_writeback")

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl

"""Legacy entry for layout_opt.generator.live_widths."""

import sys

if __package__:
    from ..layout_opt.generator import live_widths as _impl
else:
    from _layout_generator_compat import standalone
    _impl = standalone("live_widths")

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl

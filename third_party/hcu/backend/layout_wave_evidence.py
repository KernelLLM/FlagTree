"""Legacy entry for layout_opt.diagnostics.evidence."""

import sys

from .layout_opt.diagnostics import evidence as _impl

if __name__ == "__main__":
    _impl.main()
else:
    sys.modules[__name__] = _impl

"""Compatibility alias for the canonical layout optimizer model."""

import sys

from .layout_opt.models import grouped_read_price as _model

sys.modules[__name__] = _model

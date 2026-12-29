"""Compatibility alias for the canonical layout optimizer model."""

import sys

from .layout_opt.models import matrix_pressure as _model

sys.modules[__name__] = _model

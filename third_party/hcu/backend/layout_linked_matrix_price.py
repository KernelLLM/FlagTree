"""Compatibility alias for the canonical layout optimizer model."""

import sys

from .layout_opt.models import linked_matrix_price as _model

sys.modules[__name__] = _model

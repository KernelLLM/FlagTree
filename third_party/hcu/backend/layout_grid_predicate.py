"""Compatibility alias for the canonical layout optimizer model."""

import sys

from .layout_opt.models import grid_predicate_direction as _model

sys.modules[__name__] = _model

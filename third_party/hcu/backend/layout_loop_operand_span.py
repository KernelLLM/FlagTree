"""Compatibility alias for the canonical layout optimizer model."""

import sys

from .layout_opt.models import loop_operand_span as _model

sys.modules[__name__] = _model

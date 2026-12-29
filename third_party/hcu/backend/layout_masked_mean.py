"""Compatibility alias for the canonical layout optimizer model."""

import sys

from .layout_opt.models import masked_mean as _model

sys.modules[__name__] = _model

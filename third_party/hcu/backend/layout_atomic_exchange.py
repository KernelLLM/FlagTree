"""Compatibility alias for the canonical layout optimizer model."""

import sys

from .layout_opt.models import atomic_exchange as _model

sys.modules[__name__] = _model

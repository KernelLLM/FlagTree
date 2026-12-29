"""Compatibility alias for the canonical layout optimizer model."""

import sys

from .layout_opt.models import keyed_workload as _model

sys.modules[__name__] = _model

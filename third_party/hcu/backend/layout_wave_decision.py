"""Compatibility facade for deployment policies and backend validation."""

from hashlib import sha256

from .layout_opt.core.identity import ordinary_event_identity, same_scored_layout
from .layout_opt.backend.validation import validate_backend
from .layout_opt.policy.dispatch import (
    WaveProposal, resolve_secondary, resolve_wave, secondary_event_keys, secondary_request,
)
from .layout_opt.policy.specialists import propose_special

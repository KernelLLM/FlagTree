"""Bind the public release to the existing TTGIR preset and price catalog."""

import os

from ..generator.settings import TTGIR_PASS, V1_PASS
from ..registry import MODELS

WAVE_PASSES = ("wave-unified", TTGIR_PASS, V1_PASS)
_PRESET = {model.setting: model.preset for model in MODELS.values()}


def selected_release():
    if os.getenv("FLAGTREE_LAYOUT_TUNING_PASS") == V1_PASS:
        return V1_PASS
    return ""


def pricing_experiment():
    """Resolve before context capture and both cache lookups. Never mutate the environment."""
    explicit = os.getenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT", "")
    if not selected_release():
        return explicit
    from .experiment import VNEXT_EXPERIMENT
    if explicit and explicit != VNEXT_EXPERIMENT:
        raise ValueError(f"{V1_PASS} requires {VNEXT_EXPERIMENT}, got {explicit!r}")
    return VNEXT_EXPERIMENT


def policy_setting(key):
    if os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS") in (TTGIR_PASS, V1_PASS):
        return _PRESET[key]
    return os.environ.get(key)

"""Resolve the TTGIR research preset consistently for scoring and cache keys."""

import os


from .wave_generator.wave_policy import TTGIR_PASS

WAVE_PASSES = ("wave-unified", TTGIR_PASS)
_PRESET = {
    "FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE": "local-lds-all-widths",
    "FLAGTREE_EARLY_ANALYTIC_MASKED_MEAN": "1",
    "FLAGTREE_EARLY_ANALYTIC_ATOMIC_EXCHANGE": "1",
    "FLAGTREE_WAVE_LOOP_OPERAND_SPAN": "1",
    "FLAGTREE_WAVE_GRID_PREDICATE_DIRECTION": "1",
    "FLAGTREE_WAVE_KEYED_WORKLOAD": "joint",
    "FLAGTREE_WAVE_GROUPED_READ_PRICE": "1",
    "FLAGTREE_WAVE_DUAL_RECURRENCE_PRICE": "1",
    "FLAGTREE_WAVE_DUAL_PAGED_PRICE": "1",
    "FLAGTREE_WAVE_LINKED_MATRIX_PRICE": "1",
}


def policy_setting(key):
    if os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS") == TTGIR_PASS:
        return _PRESET[key]
    return os.environ.get(key)

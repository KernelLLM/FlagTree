"""Shared defaults for the registered and live Wave generators."""

import os


TTGIR_PASS = "wave-unified-ttgir"
V1_PASS = "layout-opt-v1"

# solve_seconds is shared by all price-ranked solutions at a width.
GENERATOR = dict(k=16, x=12, diverse=True, rank2_expansion=1, producer_coherent=True,
                 complete_prices=True, component_order=True, eliminate_leaves=True,
                 wave_equivalent_memory=True, keep_going=True, solve_seconds=15.0)


ONLINE_WIDTH_SECONDS = 45.0
PREFIX_RANK_STATES = 262_144


DEFAULT_WAVE_BUDGET = (5, 5)  # K local seeds, X alternatives per searched width.


def online_wave_pass():
    """Resolve the default for a compilation already routed to Wave."""
    name = os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS", TTGIR_PASS)
    return TTGIR_PASS if name == V1_PASS else name


def register_reduction_pool_enabled(pass_name=None):
    if pass_name is None:
        pass_name = os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS")
    return pass_name in (TTGIR_PASS, V1_PASS)


def generation_timeout(seconds, pass_name=None):
    return None if register_reduction_pool_enabled(pass_name) else seconds


def effective_wave_budget(pass_name=None, *, wave_budget=()):
    if register_reduction_pool_enabled(pass_name):
        budget = tuple(wave_budget) or DEFAULT_WAVE_BUDGET
        if len(budget) != 2 or any(type(value) is not int or value < 1 for value in budget):
            raise ValueError("expected positive integer budgets (K, X)")
        return budget
    return ()


def generator_config(pass_name=None, *, wave_budget=()):
    budget = effective_wave_budget(pass_name, wave_budget=wave_budget)
    if budget:
        k, x = budget
        return dict(GENERATOR, k=k, x=x)
    return GENERATOR


def generator_arguments():
    args = []
    for name, value in generator_config().items():
        flag = "--" + name.replace("_", "-")
        args.extend([flag] if value is True else [flag, str(value)])
    return args

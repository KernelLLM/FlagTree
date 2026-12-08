"""Shared defaults for the registered and live Wave generators."""

import os


TTGIR_PASS = "wave-unified-ttgir"

# solve_seconds is shared by all price-ranked solutions at a width.
GENERATOR = dict(k=16, x=12, diverse=True, rank2_expansion=1, producer_coherent=True,
                 complete_prices=True, component_order=True, eliminate_leaves=True,
                 wave_equivalent_memory=True, keep_going=True, solve_seconds=15.0)


ONLINE_WIDTH_SECONDS = 45.0
ONLINE_RANK_STATES = 10_000


def online_wave_pass():
    """Resolve the default once a compilation is already routed to Wave."""
    return os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS", TTGIR_PASS)


def register_reduction_pool_enabled(pass_name=None):
    if pass_name is None:
        pass_name = os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS")
    return pass_name == TTGIR_PASS


def generation_timeout(seconds, pass_name=None):
    return None if register_reduction_pool_enabled(pass_name) else seconds


def rank_state_budget(pass_name=None):
    return ONLINE_RANK_STATES if register_reduction_pool_enabled(pass_name) else None


def generator_defaults():
    if online_wave_pass() == TTGIR_PASS:
        return dict(GENERATOR, k=1, x=4)
    return GENERATOR


def _budget_option(name, explicit, default):
    env = "FLAGTREE_WAVE_" + name.upper()
    if explicit is None:
        value = os.environ.get(env, str(default))
        try:
            explicit = int(value)
        except ValueError as error:
            raise ValueError(f"{env} must be a positive integer") from error
    if type(explicit) is not int or explicit <= 0:
        raise ValueError(f"layout_wave_{name} ({env}) must be a positive integer")
    return explicit


def generator_config(*, k=None, x=None):
    defaults = generator_defaults()
    return dict(defaults, k=_budget_option("k", k, defaults["k"]), x=_budget_option("x", x, defaults["x"]))


def generator_arguments():
    args = []
    for name, value in generator_config().items():
        flag = "--" + name.replace("_", "-")
        args.extend([flag] if value is True else [flag, str(value)])
    return args

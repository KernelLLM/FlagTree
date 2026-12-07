"""Shared defaults for the registered and live Wave generators."""

import os


TTGIR_PASS = "wave-unified-ttgir"

# solve_seconds is shared by all price-ranked solutions at a width.
GENERATOR = dict(k=16, x=12, diverse=True, rank2_expansion=1, producer_coherent=True,
                 complete_prices=True, component_order=True, eliminate_leaves=True,
                 wave_equivalent_memory=True, keep_going=True, solve_seconds=15.0)


ONLINE_WIDTH_SECONDS = 45.0


def register_reduction_pool_enabled():
    return os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS") == TTGIR_PASS


def generator_config():
    if os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS") == TTGIR_PASS:
        return dict(GENERATOR, k=4, x=4)
    return GENERATOR


def generator_arguments():
    args = []
    for name, value in generator_config().items():
        flag = "--" + name.replace("_", "-")
        args.extend([flag] if value is True else [flag, str(value)])
    return args

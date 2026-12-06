"""Shared defaults for the registered and live Wave generators."""

# solve_seconds is shared by all price-ranked solutions at a width.
GENERATOR = dict(k=16, x=12, diverse=True, rank2_expansion=1, producer_coherent=True,
                 complete_prices=True, component_order=True, eliminate_leaves=True,
                 wave_equivalent_memory=True, keep_going=True, solve_seconds=15.0)


def generator_arguments():
    args = []
    for name, value in GENERATOR.items():
        flag = "--" + name.replace("_", "-")
        args.extend([flag] if value is True else [flag, str(value)])
    return args

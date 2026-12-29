"""Service exposed on an issue partition by a dependency chain."""
from math import isfinite


def exposed_wait(latency, independent, waves, partitions):
    if not (isfinite(latency) and isfinite(independent) and min(latency, independent) >= 0
            and type(waves) is int and type(partitions) is int and min(waves, partitions) > 0):
        raise ValueError("invalid issue supply")
    others = max(0, waves // partitions - 1)
    return max(0., latency - others * independent)


def lost_overlap(before, after, partitions, latency):
    # At most one read latency is unhidden. Only credit fully supplied
    # alternate waves, never potential residency on an unfilled grid.
    return max(0., exposed_wait(latency, latency, after, partitions)
               - exposed_wait(latency, latency, before, partitions))

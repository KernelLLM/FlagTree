"""One absolute monotonic deadline, shared by every stage of a search."""
import math
import time


def remaining(deadline):
    if not math.isfinite(deadline):
        raise ValueError('Search deadline must be finite')
    value = deadline - time.monotonic()
    if value <= 0:
        raise TimeoutError('Whole-search deadline expired')
    return value


def check_deadline(deadline):
    remaining(deadline)

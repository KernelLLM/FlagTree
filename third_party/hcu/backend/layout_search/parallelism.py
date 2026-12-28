"""CPU budgets for one HCU search. Discovery and scoring share the same cores."""
import os
from pathlib import Path


MAX_NATIVE_JOBS = 8
MAX_SCORING_JOBS = 16


def cpu_budget():
    """Respect both CPU placement and a container's CFS bandwidth limit."""
    try:
        cores = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cores = os.cpu_count() or 1
    root = Path('/sys/fs/cgroup')
    try:
        quota, period = (root / 'cpu.max').read_text().split()
    except (OSError, ValueError):
        try:
            quota, period = ((root / 'cpu' / ('cpu.cfs_' + field + '_us')).read_text()
                             for field in ('quota', 'period'))
        except OSError:
            return max(1, cores)
    try:
        if int(quota) > 0 and int(period) > 0:
            cores = min(cores, int(quota) // int(period))
    except ValueError:
        pass  # cgroup v2 uses "max" for an unconstrained CPU set.
    return max(1, cores)


def verification_jobs():
    # Each persistent MLIR context has a private snapshot cache. Leave room
    # for the Python planner, and for the first reference score during startup.
    return min(MAX_NATIVE_JOBS, max(1, cpu_budget() // 2))


def scoring_jobs():
    return min(MAX_SCORING_JOBS, cpu_budget())

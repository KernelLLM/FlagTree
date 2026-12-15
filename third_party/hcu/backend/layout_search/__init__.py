"""HCU layout planning infrastructure (gfx936/Wave64 only).

Import is CPU-only and does not initialize the cost model or query a device.
Set TRITON_HCU_LAYOUT_SEARCH=1 before starting Python to use these entry points.
Explicit preparation can compare the TTGIR model winner against
ordinary JIT using a private fixture, or use ``all-candidates`` to emit
every lowered executable plan in the complete pool. Ordinary JIT and importing this package never
start search or a device.
"""


def _require_enabled():
    from triton import knobs

    if not knobs._HCU_LAYOUT_SEARCH_ENABLED:
        raise RuntimeError("HCU layout search is disabled; set TRITON_HCU_LAYOUT_SEARCH=1 before starting Python.")


def prepare_operator(*args, **kwargs):
    """Opt-in gfx936 whole-operator preparation; lazy native/backend imports."""
    _require_enabled()
    from .operator import prepare_operator as prepare
    return prepare(*args, **kwargs)


def save_prepared_operator(*args, **kwargs):
    """Explicitly seal an already committed operator for verified reload."""
    _require_enabled()
    from .prepared_cache import save_prepared_operator as save
    return save(*args, **kwargs)


def load_prepared_operator(*args, **kwargs):
    """Validate real inputs with official JIT and reload a winner without search."""
    _require_enabled()
    from .prepared_cache import load_prepared_operator as load
    return load(*args, **kwargs)


def load_prepared_operator_isolated(*args, **kwargs):
    """Verify a saved winner using private validation_inputs instead of live inputs."""
    _require_enabled()
    from .prepared_cache import load_prepared_operator_isolated as load
    return load(*args, **kwargs)


def generate_layout_candidates(graph, sources, directory, limits=None, *, deadline=None):
    """Collect all distinct verified assignments for this static policy."""
    _require_enabled()
    from .candidates import generate_layout_candidates as generate
    return generate(graph, sources, directory, limits,deadline=deadline)


def __getattr__(name):
    if name in ('BenchmarkConfig', 'BenchmarkFixture'):
        from . import benchmark
        return getattr(benchmark, name)
    if name == 'CandidateLimits':
        from .candidates import CandidateLimits
        return CandidateLimits
    if name == 'KernelSource':
        from .sources import KernelSource
        return KernelSource
    raise AttributeError(name)

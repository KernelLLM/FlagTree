import pytest


compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")
from triton.backends.compiler import GPUTarget
from triton.backends.hcu import layout_atomic_exchange, layout_grid_predicate, layout_keyed_workload
from triton.backends.hcu import layout_loop_operand_span, layout_masked_mean, layout_matrix_pressure


def test_unified_ttgir_pass_binds_all_policies_before_cache_lookup(monkeypatch):
    explicit = {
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
    for key in (*explicit, "FLAGTREE_LAYOUT_TUNING", "FLAGTREE_NICETREE_DP"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(compiler.HIPBackend, "path_to_rocm_clang", staticmethod(lambda: "clang"))
    monkeypatch.setattr(compiler.subprocess, "check_output", lambda *args, **kwargs: "test-compiler")

    backend = compiler.HIPBackend(GPUTarget("hip", "gfx936", 64))
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    production = backend.hash()
    for key, value in explicit.items():
        monkeypatch.setenv(key, value)
    manual = backend.hash()
    assert manual != production

    for key in explicit:
        monkeypatch.setenv(key, "0")
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    assert backend.uses_default_layout({})
    assert compiler._layout_tuning_pass_kind() is None
    assert layout_matrix_pressure.selected_policy() == layout_matrix_pressure.SYMMETRIC_LOCAL_LDS_POLICY
    assert layout_masked_mean.selected_policy() and layout_atomic_exchange.selected_policy()
    assert layout_loop_operand_span.enabled() and layout_grid_predicate.selected_policy()
    assert layout_keyed_workload.selected_policy() == "keyed-paired-operand-service-v1"
    assert "-k16-x12-" in manual
    assert backend.hash() == manual.replace("-k16-x12-", "-k4-x4-") + "-register-reduction-pool-v1"

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING", "0")
    assert not backend.uses_default_layout({})
    assert backend.hash() != manual

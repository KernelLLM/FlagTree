from hashlib import sha256

import pytest


compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")
from triton.backends.compiler import GPUTarget
from triton.backends.hcu import layout_atomic_exchange, layout_grid_predicate, layout_keyed_workload
from triton.backends.hcu import layout_normal_physical_tariffs
from triton.backends.hcu import layout_loop_operand_span, layout_masked_mean, layout_matrix_pressure, layout_wave_probe
from triton.backends.hcu.layout_unified_scoring import UNIFIED_COST_POLICY
from triton.backends.hcu.wave_generator.wave_policy import PREFIX_RANK_STATES


def test_unified_ttgir_pass_binds_all_policies_before_cache_lookup(monkeypatch, tmp_path):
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
    probe = tmp_path / "triton-layout-wave-probe"
    probe_contents = b"first frozen test probe"
    probe.write_bytes(probe_contents)
    probe.chmod(0o755)
    monkeypatch.setattr(layout_wave_probe, "packaged_probe", lambda: probe)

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
    preset = backend.hash()
    assert f"-{UNIFIED_COST_POLICY}-" in preset
    prefix = (manual.replace("-k16-x12-", "-k5-x5-")
              + f"-register-reduction-pool-v1-direct-rank-v1-states{PREFIX_RANK_STATES}-component-v1"
              + "-matrix-endpoints-v2-structural-demand-v1-frozen-pool-v1-wave-probe-v1-")
    payload = layout_normal_physical_tariffs._lds8_price_bytes()
    assert payload is not None
    suffix = "-lds8-burst-v1-" + sha256(payload).hexdigest() + "-gfx936-shared-wave64-v1"
    assert preset == prefix + sha256(probe_contents).hexdigest() + suffix

    new_probe_contents = b"replacement test probe with different executable bytes"
    probe.write_bytes(new_probe_contents)
    assert backend.hash() == prefix + sha256(new_probe_contents).hexdigest() + suffix
    replacement = b"intentionally mismatched replacement ticket"
    monkeypatch.setattr(layout_normal_physical_tariffs, "_lds8_price_bytes", lambda: replacement)
    changed = "-lds8-burst-v1-" + sha256(replacement).hexdigest() + "-gfx936-shared-wave64-v1"
    assert backend.hash() == prefix + sha256(new_probe_contents).hexdigest() + changed
    assert not layout_normal_physical_tariffs._lds8_burst_tariffs(replacement)

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING", "0")
    assert not backend.uses_default_layout({})
    assert backend.hash() != manual


def test_standalone_analytic_cache_binds_physical_version_and_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(compiler, "_layout_tuning_pass_kind", lambda: "early-analytic")
    monkeypatch.setattr(compiler.HIPBackend, "path_to_rocm_clang", staticmethod(lambda: "clang"))
    monkeypatch.setattr(compiler.subprocess, "check_output", lambda *args, **kwargs: "test-compiler")
    monkeypatch.setenv("FLAGTREE_WAVE_LINKED_MATRIX_PRICE", "0")
    profile = tmp_path / "profile.json"
    monkeypatch.setenv("FLAGTREE_EARLY_ANALYTIC_PROFILE", str(profile))
    backend = compiler.HIPBackend(GPUTarget("hip", "gfx936", 64))
    profile.write_bytes(b"{}")
    first = backend.hash()
    assert "-layout-early-analytic-v6.8-" in first
    profile.write_bytes(b"{ }")
    assert backend.hash() != first

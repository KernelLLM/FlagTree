from types import SimpleNamespace

import pytest


pressure = pytest.importorskip("triton.backends.hcu.layout_matrix_pressure")
compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")


def score(*, overflow=(376, 1008), lds=16384, work=(100.0, 100.0), matrix=("same",)):
    return dict(overflow=overflow, lds_bytes=lds, work_ns=work, matrix=matrix)


def test_overflow_is_cta_work_and_requires_both_packing_scenarios():
    def facts(packed, unpacked):
        return {"encoded_register_pressure": dict(available=True, packed_peak_words_per_thread=packed,
                                                   unpacked_peak_words_per_thread=unpacked)}

    baseline = pressure.overflow(facts(350, 508), 4)
    supported = pressure.overflow(facts(227, 346), 8)
    conflicting = pressure.overflow(facts(260, 390), 8)
    assert baseline == [376, 1008]
    assert supported == [0, 720]
    assert pressure.compare(score(overflow=baseline), score(overflow=supported)) is None
    assert pressure.compare(score(overflow=baseline), score(overflow=conflicting)) == (
        "live-register-overflow-reduction-below-minimum")


def test_physical_replica_excludes_matrix_even_with_equal_logical_tile():
    dot = dict(available=True, service="f16_f32_16x16x16", lhs_shape=[16, 32], rhs_shape=[32, 32],
               result_shape=[16, 32], services_per_cta=4)
    assert pressure.matrix_signature(dict(complete=True, dots=[dot]))
    dot["replicated_wave_work"] = dict(logical_services_per_cta=4, unpredicated_services_per_cta=8)
    assert pressure.matrix_signature(dict(complete=True, dots=[dot])) is None
    assert pressure.compare(score(), score(overflow=(0, 720), matrix=("different",))) == (
        "different-or-unproven-matrix-issue")


@pytest.mark.parametrize("changes, reason", [
    ({"lds": 32768}, "larger-cta-shared-allocation"),
    ({"work": (98.0, 112.0)}, "higher-projected-service-demand"),
])
def test_more_lds_or_projected_work_preserves_reference(changes, reason):
    assert pressure.compare(score(), score(overflow=(0, 720), **changes)) == reason


def test_default_cache_namespace_and_opt_in_key(monkeypatch):
    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING", raising=False)
    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING_PASS", raising=False)
    monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE", raising=False)
    monkeypatch.setattr(compiler.HIPBackend, "path_to_rocm_clang", staticmethod(lambda: "clang"))
    monkeypatch.setattr(compiler.subprocess, "check_output", lambda *args, **kwargs: "test compiler")
    wave = SimpleNamespace(target="gfx936", uses_default_layout=lambda _options: True)
    off = SimpleNamespace(target="gfx936", uses_default_layout=lambda _options: False)
    ordinary = compiler.HIPBackend.hash(wave)
    assert not pressure.enabled()
    assert pressure.POLICY not in ordinary
    monkeypatch.setenv("FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE", "0")
    assert compiler.HIPBackend.hash(wave) == ordinary
    monkeypatch.setenv("FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE", "1")
    assert pressure.enabled()
    opted_in = compiler.HIPBackend.hash(wave)
    assert f"-{pressure.POLICY}-" in opted_in
    assert opted_in.replace(f"-{pressure.POLICY}", "", 1) == ordinary
    monkeypatch.setenv("FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE", "local-lds")
    assert pressure.enabled()
    assert pressure.selected_policy() == pressure.LOCAL_LDS_POLICY
    opted_in = compiler.HIPBackend.hash(wave)
    assert f"-{pressure.LOCAL_LDS_POLICY}-" in opted_in
    assert opted_in.replace(f"-{pressure.LOCAL_LDS_POLICY}", "", 1) == ordinary
    assert compiler.HIPBackend.hash(off) == "test compiler-gfx936"


def test_fit_requires_crossing_the_packed_hardware_limit():
    assert pressure.compare(score(overflow=(400, 800)), score(overflow=(100, 600))) == (
        "packed-register-demand-still-exceeds-capacity")
    assert pressure.compare(score(overflow=(400, 800)), score(overflow=(0, 600))) is None

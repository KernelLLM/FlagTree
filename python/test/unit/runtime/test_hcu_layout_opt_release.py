"""Public V1 route, cache isolation and generation-time recovery."""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")
from triton.backends.compiler import GPUTarget
from triton.backends.hcu.layout_opt import pipeline
from triton.backends.hcu.layout_opt.config.presets import pricing_experiment, policy_setting
from triton.backends.hcu.layout_opt.diagnostics.summary import decision_summary
from triton.backends.hcu.layout_opt.generator.settings import generator_config, online_wave_pass
from triton.backends.hcu.layout_opt.registry import MODELS
from triton.backends.hcu.layout_opt.report import publish_report


@pytest.fixture
def release(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(("FLAGTREE_LAYOUT_", "FLAGTREE_EARLY_ANALYTIC_", "FLAGTREE_WAVE_", "FLAGTREE_NICETREE")):
            monkeypatch.delenv(name)
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "layout-opt-v1")
    return compiler.HIPBackend(GPUTarget("hip", "gfx936", 64))


def test_v1_binds_the_same_physical_model_before_both_cache_lookups(release, monkeypatch):
    options = {"num_warps": 4, "layout_execution_context": "bound-at-launch"}
    assert release.uses_default_layout(options)
    assert release.uses_layout_reinterpret_views(options)
    assert compiler._layout_tuning_pass_kind() is None
    assert pricing_experiment() == "gfx936-joint-v2"
    assert all(policy_setting(s.setting) == s.preset for s in MODELS.values())
    assert online_wave_pass() == "wave-unified-ttgir"
    assert generator_config() == generator_config("wave-unified-ttgir")
    bound = release.bind_layout_num_warps(options)
    assert bound["layout_analytic_release"] == "layout-opt-v1"
    assert bound["layout_analytic_deployment"] == "unified"
    assert len(bound["layout_analytic_comparison_profiles"]) == 5
    assert (bound | release.bind_layout_num_warps(options | bound)) == bound
    assert "FLAGTREE_LAYOUT_OPT_EXPERIMENT" not in os.environ
    assert release.bind_layout_num_warps({}) == {}
    monkeypatch.setenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT", "gfx936-joint-v2")
    assert release.bind_layout_num_warps(options) == bound
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    historical = release.bind_layout_num_warps(options)
    assert historical | {"layout_analytic_release": "layout-opt-v1"} == bound
    with pytest.raises(ValueError, match="release differs"):
        release.bind_layout_num_warps(options | bound)
    legacy = compiler.HIPOptions(arch="gfx936", **historical)
    assert legacy.hash() != replace(legacy, layout_analytic_release="layout-opt-v1").hash()


def test_v1_opt_in_respects_support_and_disabled_routes(release, monkeypatch):
    assert not release.uses_default_layout({"num_ctas": 2})
    assert not release.uses_default_layout({"wasp_enabled": True})
    assert not compiler.HIPBackend(GPUTarget("hip", "gfx942", 64)).uses_default_layout({})
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING", "0")
    assert not release.uses_default_layout({})
    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING")
    monkeypatch.setenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT", "gfx936-joint-v1")
    with pytest.raises(ValueError, match="requires gfx936-joint-v2"):
        release.bind_layout_num_warps({"layout_execution_context": "ctx"})
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "off")
    assert not release.uses_default_layout({})
    assert not release.bind_layout_num_warps({})


@dataclass(frozen=True)
class Options:
    num_warps: int = 4
    num_ctas: int = 1
    warp_size: int = 64
    arch: str = "gfx936"
    layout_wave_budget: tuple = ()
    layout_num_warps: tuple = ()
    layout_analytic_release: str = ""
    layout_analytic_profile: str = ""
    layout_execution_context: str = ""


class Ordinary:
    def __init__(self, target):
        pass

    @staticmethod
    def make_ttgir_layout_prefix(*args, **kwargs):
        pass

    @staticmethod
    def make_ttgir(source, metadata, options):
        assert options == Options()
        assert metadata == {"num_warps": 4}
        return source


@pytest.mark.parametrize("failure", ["missing", "worker", "invalid-json"])
def test_v1_discards_incomplete_search_before_falling_back(release, failure, monkeypatch, tmp_path):
    from triton._C.libtriton import ir

    source = SimpleNamespace(context=None)
    metadata, validated = {"num_warps": 4}, {}
    options = Options(layout_analytic_release="layout-opt-v1", layout_analytic_profile="enabled",
                      layout_wave_budget=(5, 5), layout_num_warps=(4,))
    monkeypatch.setattr(pipeline, "packaged_probe", lambda: tmp_path / "missing" if failure == "missing"
                        else Path(sys.executable))
    monkeypatch.setattr(ir, "parse_mlir_module",
                        lambda *args: SimpleNamespace(verify=lambda: True, get_int_attr=lambda key: 4))

    def fail(cmd, **kwargs):
        if failure == "worker":
            return SimpleNamespace(returncode=1)
        assert failure == "invalid-json"
        (Path(cmd[2]) / cmd[cmd.index("--result") + 1]).write_text("broken")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pipeline.subprocess, "run", fail)
    path = tmp_path / "dump" / "report.json"
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_DUMP", str(path))
    assert pipeline.compile_wave(source, metadata, options, Ordinary, validated) is source
    report = metadata["layout_analytic_search"]
    assert not validated and json.loads(path.read_text()) == report
    assert report["layout_opt_release"] == "layout-opt-v1"
    assert report["fallback_reason"] == ("layout-probe-unavailable" if failure == "missing"
                                          else "layout-generation-failed")
    assert report["deployed_num_warps"] == 4
    assert decision_summary(report)["outcome"] == "generation-fallback"


def test_legacy_and_ordinary_compile_failures_still_surface(release, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "packaged_probe", lambda: tmp_path / "missing")
    with pytest.raises(RuntimeError, match="packaged layout probe"):
        pipeline.compile_wave(None, {}, Options(), Ordinary, {})

    def fail(*args):
        raise RuntimeError("ordinary compiler failed")

    monkeypatch.setattr(Ordinary, "make_ttgir", staticmethod(fail))
    metadata = {}
    with pytest.raises(RuntimeError, match="ordinary compiler failed"):
        pipeline.compile_wave(None, metadata, Options(layout_analytic_release="layout-opt-v1"), Ordinary, {})
    assert not metadata


def test_unwritable_v1_dump_preserves_decision_and_legacy_behavior(tmp_path):
    report = dict(deployment_action="analytic-layout", selected_num_warps=2, selected_trial=0)
    metadata = {}
    publish_report(metadata, report, Options(layout_analytic_release="layout-opt-v1"), tmp_path)
    assert metadata["layout_analytic_search"] is report
    assert report["diagnostic_error"]["stage"] == "dump"
    assert decision_summary(report)["deployment"] == dict(num_warps=2, trial=0)
    with pytest.raises(OSError):
        publish_report({}, {}, Options(), tmp_path)

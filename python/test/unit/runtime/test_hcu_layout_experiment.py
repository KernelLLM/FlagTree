"""Current calibration is opt-in, reproducible and scoped to the active toolchain."""

import json
from types import SimpleNamespace

import pytest

from triton.backends.compiler import GPUTarget
from triton.backends.hcu.compiler import HIPBackend
from triton.backends.hcu.layout_opt.config import experiment as e
from triton.backends.hcu.layout_opt.core.profiles import bundled_layout_price


def _domain(**changes):
    data = e._catalog(bundled_layout_price(e.CATALOG))
    args = dict(compiler_sha256=data["compiler_sha256"], ocml_sha256=data["ocml_sha256"], ordinary=True, feedback=True)
    return e.InstructionDomain(**(args | changes))


def test_exact_serving_payloads_match_frozen_independent_recipes():
    results = e.describe(_domain())
    assert results["skipped"] == {} and not results["target_timings_used"]
    assert [p["sha256"] for p in results["profiles"]] == [
        "09ceedfad8bcb1e5fea6b7e2aec37d9dd2b843a489fb95287a2238ed6d694fd7",
        "bce994cfcbb5d675a3898feb08fbfccecc5b4d036ea5c1bc0cd81a1985c838a6",
        "b17d9a326c437d86d461709a69723127d60926c71278ff1cc53f7189e50b5e9e",
        "31ebacc705ebf6f111faee07656416d8859cfa20fb4455fb762c48f0da335673",
        "9c7aa3b27717797a3e61dc5e987540857e26999bc65dc06e6cf35f8d5a5dbfb5",
        "7fc67b7a7886a3b2085b369a2e0d70cff66d001c4e85ffef8126aad2a34e8344",
    ]
    base = json.loads(bundled_layout_price("nominal.json"))
    assert not base.keys() & e.FEATURES.keys()
    for payload in e.profiles(_domain()):
        current = json.loads(payload)["semantic_services"]
        assert len(current) == len(base["semantic_services"]) + 6
        assert all(current[k] == price for k, price in base["semantic_services"].items())


@pytest.mark.parametrize("changes,kept", [
    (dict(compiler_sha256=None), 0), (dict(ordinary=False), 0), (dict(ocml_sha256=None), 3),
    (dict(feedback=False), 1), ({}, 6),
])
def test_unsupported_compilation_removes_only_dependent_services(changes, kept):
    data = e._catalog(bundled_layout_price(e.CATALOG))
    added, skipped = e._services(data, _domain(**changes), {})
    assert len(added) == kept and set(added) | set(skipped) == set(data["semantic"])
    assert not added.keys() & skipped.keys()
    if kept == 1:
        assert next(iter(added)).startswith("math.ceil|")


def test_do_not_override_an_exact_price_or_change_units():
    data = e._catalog(bundled_layout_price(e.CATALOG))
    key = next(iter(data["semantic"]))
    added, skipped = e._services(data, _domain(), {key: object()})
    assert key not in added and skipped == {key: "preexisting-typed-service"}
    data["semantic_units"]["rate_elements_per_ns_cu"] = "waves/ns"
    with pytest.raises(ValueError, match="unverified"):
        e._catalog(json.dumps(data))


@pytest.mark.parametrize("bad", [{"num_ctas": 2}, {"arch": "gfx942"}])
def test_foreign_target_may_not_read_experiment_quotes(bad):
    knobs = SimpleNamespace(runtime=SimpleNamespace(override_arch=None))
    with pytest.raises(ValueError, match="requires gfx936"):
        e.instruction_domain(SimpleNamespace(target=GPUTarget("hip", "gfx936", 64)), bad, knobs)


def test_consistent_options_and_no_profile_override(monkeypatch):
    for suffix in ("PROFILE", "COMPARISON_PROFILES"):
        monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_" + suffix, raising=False)
    monkeypatch.setattr(e, "instruction_domain", lambda *args: _domain())
    bound = dict(layout_analytic_deployment="unified", layout_analytic_allow_assumptions=True)
    ready = e.bind(e.EXPERIMENT, None, {}, bound, None)
    assert len(ready["layout_analytic_comparison_profiles"]) == 5
    assert e.bind(e.EXPERIMENT, None, ready, bound, None) == ready
    assert "layout_analytic_profile" not in bound
    with pytest.raises(ValueError, match="previously bound"):
        e.bind(e.EXPERIMENT, None, dict(layout_analytic_profile="{}"), bound, None)
    with pytest.raises(ValueError, match="unknown"):
        e.bind("wrong", None, {}, bound, None)
    with pytest.raises(ValueError, match="assumptions"):
        e.bind(e.EXPERIMENT, None, {}, dict(bound, layout_analytic_allow_assumptions=False), None)
    monkeypatch.setenv("FLAGTREE_EARLY_ANALYTIC_PROFILE", "external.json")
    with pytest.raises(ValueError, match="profile files"):
        e.bind(e.EXPERIMENT, None, {}, bound, None)


def test_before_cache_and_rollback(monkeypatch):
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING", "1")
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    for suffix in ("PROFILE", "COMPARISON_PROFILES", "ALLOW_ASSUMPTIONS"):
        monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_" + suffix, raising=False)
    monkeypatch.delenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT", raising=False)
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    opts = dict(num_warps=4, layout_execution_context='{"grid":[64,1,1]}')
    regular = backend.bind_layout_num_warps(opts)
    monkeypatch.setenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT", e.EXPERIMENT)
    monkeypatch.setattr(e, "instruction_domain", lambda *args: _domain())
    experiment = backend.bind_layout_num_warps(opts)
    assert experiment["layout_analytic_profile"] != regular["layout_analytic_profile"]
    assert experiment["layout_analytic_comparison_profiles"] == e.profiles(_domain())[1:]
    assert backend.bind_layout_num_warps(opts | experiment)["layout_analytic_profile"] == experiment["layout_analytic_profile"]
    monkeypatch.delenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT")
    assert backend.bind_layout_num_warps(opts) == regular


@pytest.mark.parametrize("changes", [dict(feedback=False), dict(ordinary=False), dict(ocml_sha256=None)])
def test_skipped_calibration_does_not_invalidate_native_prices(tmp_path, changes):
    from triton._C.libtriton import hcu, ir
    from triton.backends.hcu.layout_opt.core.profiles import STAGE

    domain = _domain(**changes)
    skipped = e.describe(domain)["skipped"]
    assert skipped
    # A real native lookup must still reach the ordinary scalar services.
    path = tmp_path / "scoped.ttgir"
    path.write_text("""
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel(%x: i32) {
    %pid = tt.get_program_id x : i32
    %add = arith.addi %x, %pid : i32
    tt.return
  }
}
""")
    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    binding = dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                   grid=[3, 1, 1], launch_arity=3,
                   arguments=[dict(index=0, path=[0], kind="integer", value=7, bits=32, unsigned=False)])
    for payload in e.profiles(domain):
        data = json.loads(payload)
        assert not data["semantic_services"].keys() & skipped.keys()
        assert "layout_calibration_exclusions" not in data
        output = json.loads(hcu.score_early_layout(module, json.dumps(binding), STAGE, payload, [3, 1, 1], True))
        assert output["profile_payload_sha256"] == e._digest(payload)
        assert output.get("score_available"), output.get("failure")

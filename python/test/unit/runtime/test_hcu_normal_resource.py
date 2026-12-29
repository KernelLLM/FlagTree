"""Normal resource migration retains physical evidence and frozen deployment identity."""
import json
from types import SimpleNamespace

import pytest

from triton._C.libtriton import hcu
from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.models.control import cfg_resource_cost
from triton.backends.hcu.layout_opt.policy import guards, sector_search
from triton.backends.hcu.layout_opt.scheduling import evaluator


class Module:
    def __init__(self, text, warps, ops=()):
        self.text = text
        self.warps = warps
        self.ops = ops

    def str_nodebug(self):
        return self.text

    def verify(self):
        return True

    def get_int_attr(self, name):
        assert name == "ttg.num-warps"
        return self.warps

    def walk(self, visitor):
        result = SimpleNamespace(get_type=lambda: "tensor<64xf32>")
        for name in self.ops:
            visitor(SimpleNamespace(get_name=lambda: name, get_result=lambda _: result))


def candidate(trial, normal, warps=4):
    return dict(num_warps=warps, trial=trial, materialized_input_sha256=f"materialized-{trial}",
                input_sha256=normal, physical_input_sha256=normal)


def unavailable(*args, **kwargs):
    raise AssertionError("unexpected early projection, rebuild, or native probe")


def structural_service(module, context, profile, grid):
    return json.dumps(dict(available=True, deployment_eligible=False, aggregate_execution_available=True,
                           service_demand_ns=4.0, eight_trip_demand_ns=4.0,
                           profile_payload_sha256=digest(profile), execution_context_sha256=digest(context)))


def test_resource_physically_binds_native_cost_and_deploys_original_materialization(monkeypatch):
    baseline = candidate(0, digest("baseline-normal"))
    alternative = candidate(1, digest("alternative-normal"), warps=2)
    missing = candidate(2, None)
    event = dict(unified_baseline=baseline, unified_rows=[baseline, alternative, missing])
    options = SimpleNamespace(layout_execution_context="context", layout_analytic_resource_fallback_profile="{}")
    modules = {0: Module("baseline-normal", 4), 1: Module("alternative-normal", 2)}
    native = SimpleNamespace(projected_structural_service=structural_service, run_early_layout_search=unavailable,
                             early_wave_supply_resources=lambda m: json.dumps(
                                 dict(input_sha256=digest(m.text), pressure_available=True)))

    def freeze(branches, initial, grid, profile, inspect, **kwargs):
        for branch, expected in zip(branches, (baseline, alternative, missing), strict=True):
            point, = branch["report"]["trials"]
            score = point["structural_score"]
            if expected is missing:
                assert score == {"available": False, "failure": "missing frozen Normal resource TTGIR"}
            else:
                assert score["input_sha256"] == inspect(expected["num_warps"], expected["trial"])["input_sha256"]
                assert score["input_sha256"] == expected["physical_input_sha256"]
        proposal = dict(num_warps=2, trial=1, materialized_input_sha256=alternative["physical_input_sha256"])
        return {"traffic-tie-issue": proposal}, {"traffic-tie-issue": dict(admitted=[dict(proposal)])}

    monkeypatch.setattr(evaluator, "freeze_native_supply", freeze)
    report = evaluator.score_resource_fallback(event, options, [1, 1, 1], native, "fixed",
                                               lambda row: modules[row["trial"]], unavailable,
                                               candidate_keys={(2, 1), (4, 2)})
    assert report["seed_replays"] == 0 and report["normal_scores"] == 2
    assert report["baseline_physical_input_sha256"] == baseline["physical_input_sha256"]
    assert report["proposal"] == report["admitted"][0]
    for record in [report["proposal"], report["scores"][1]]:
        assert record["materialized_input_sha256"] == alternative["materialized_input_sha256"]
        assert record["physical_input_sha256"] == alternative["physical_input_sha256"]


def test_r17_guard_pool_reads_only_normal_and_keeps_original_legacy_projection():
    module = Module("normal", 4, ("hcug.buffer_load",))
    options = SimpleNamespace(num_warps=4, layout_execution_context="context")
    row = candidate(7, digest(module.text))
    native = SimpleNamespace(projected_structural_service=structural_service)
    pool = guards._ProjectedPool((4, 7), [1, 1, 1], "profile", lambda *args: (module, options),
                                 native, unavailable, unavailable)
    record = pool.record(row)
    assert record["projected"] == row["physical_input_sha256"]
    assert pool.buffer(record, unavailable)
    assert pool.work(record)["service_demand_ns"] == 4.0
    assert pool.projection_calls == 0
    with pytest.raises(ValueError, match="frozen Normal TTGIR identity"):
        pool.record(candidate(8, None))
    with pytest.raises(ValueError, match="frozen Normal TTGIR identity"):
        pool.record(candidate(9, digest("different-normal")))
    assert pool.projection_calls == 0

    def legacy_project(mod, _):
        mod.text = "projected-legacy"

    legacy_row = dict(num_warps=4, trial=0, materialized_input_sha256=digest(module.text))
    assert sector_search.prepare_physical(module, options, legacy_row, check_early=True,
                                          project_early=legacy_project) == digest("projected-legacy")


def test_sector_uses_existing_buffer_mapping_and_no_pass(monkeypatch):
    modules = {key: Module(str(key), key[0], ("hcug.buffer_load",)) for key in ((4, 0), (2, 1))}
    rows = [candidate(key[1], digest(module.text), key[0]) for key, module in modules.items()]
    options = SimpleNamespace(layout_execution_context="context")
    profile = json.dumps(dict(hardware_profile={}))
    monkeypatch.setattr(sector_search, "project", unavailable)
    monkeypatch.setattr(sector_search, "geometry", lambda *args: dict(in_scope=True, scenes={}))
    monkeypatch.setattr(sector_search, "evaluate", lambda *args: dict(
        minimum_predicted_speedup=1.5, predicted_speedup=1.5, minimum_cu_service_speedup=1.5))
    monkeypatch.setattr(sector_search, "stripe_improvement", lambda *args: True)
    monkeypatch.setattr(hcu, "projected_structural_service", structural_service)
    picked, evidence = sector_search.choose(
        rows, 4, [1, 1, 1], profile, {}, lambda *key: (modules[key], options),
        require_buffer_mapping=True, reference_trial=0, collect_admission=True, admission_keys={(2, 1)},
        check_buffer=unavailable)
    assert picked is rows[1]
    assert evidence["verified_buffer_layouts"] == 2
    assert evidence["admission"][0]["materialized_input_sha256"] == picked["materialized_input_sha256"]
    assert evidence["admission"][0]["physical_input_sha256"] == picked["physical_input_sha256"]


def test_normal_cfg_with_explicit_lds_reports_missing_native_path_cost():
    module = Module("normal-cfg", 4, ("ttg.local_load",))
    row = candidate(0, digest(module.text))
    options = SimpleNamespace(layout_execution_context="context", layout_analytic_resource_fallback_profile="profile")
    native = SimpleNamespace(early_cfg_path_service_demand=unavailable)
    with pytest.raises(ValueError, match="lacks explicit LDS path costs"):
        cfg_resource_cost._bound_arm(native, module, row, options, [1, 1, 1], {})


def test_native_resource_prices_frozen_normal_buffer_store(tmp_path, monkeypatch):
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import bundled_layout_price

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    binding = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
        grid=[1, 1, 1], launch_arity=3, arguments=[
            dict(index=0, path=[0], kind="pointer", tensor=dict(element_bytes=4, shape=[256], strides=[1]))]))
    options = SimpleNamespace(layout_execution_context=binding,
                              layout_analytic_resource_fallback_profile=bundled_layout_price("PROFILE.json"))
    modules = {}
    rows = []
    for trial, waves in enumerate((4, 2)):
        path = tmp_path / f"normal-{waves}.ttgir"
        path.write_text(f'''
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]}}>
module attributes {{"ttg.num-warps" = {waves} : i32, "ttg.num-ctas" = 1 : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @normal(%ptr: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}) {{
    %ix = tt.make_range {{start = 0 : i32, end = 256 : i32}} : tensor<256xi32, #blocked>
    %value = arith.constant dense<0.0> : tensor<256xf32, #blocked>
    hcug.buffer_store %value, %ptr[%ix] : tensor<256xf32, #blocked>
    tt.return
  }}
}}''')
        module = ir.parse_mlir_module(str(path), context)
        module.context = context
        modules[trial] = module
        rows.append(candidate(trial, digest(module.str_nodebug()), waves))
    monkeypatch.setattr(hcu, "run_early_layout_search", unavailable)
    result = evaluator.score_resource_fallback(
        dict(unified_baseline=rows[0], unified_rows=rows), options, [1, 1, 1], hcu,
        "fixed", lambda row: modules[row["trial"]], lambda row: modules[row["trial"]],
        candidate_keys={(2, 1)})
    assert result["normal_scores"] == 2 and result["seed_replays"] == 0
    assert len(result["evidence"]["candidate_admission"]) == 1
    for score, row in zip(result["scores"], rows, strict=True):
        assert score["failure"] is None
        assert score["aggregate_execution_available"] is True
        assert score["service_demand_ns"] > 0
        assert score["physical_input_sha256"] == row["physical_input_sha256"]
        assert digest(modules[row["trial"]].str_nodebug()) == row["physical_input_sha256"]

"""CPU-only tests for opt-in region scratch and register-forwarding proofs."""
import copy
import json

import pytest

MODE = "gfx936-wave64-v1"


@pytest.fixture
def run(tmp_path):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    nominal = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    assert "layout_region_pricing" not in nominal

    def score(layouts, body, *, waves=1, mode=MODE, services=(), assumptions=True):
        module = f'''{layouts}
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
    tt.func public @kernel() {{
        {body}
        tt.return
    }}
}}'''
        path = tmp_path / "region.ttgir"
        path.write_text(module)
        parsed = ir.parse_mlir_module(str(path), context)
        assert parsed.verify()
        profile = copy.deepcopy(nominal)
        profile["store_consumer_waves"] = False
        for key in list(services) + ["tt.make_range|->tensor:i32", "arith.sitofp|tensor:i32->tensor:f32",
                                     "arith.addf|tensor:f32,tensor:f32->tensor:f32"]:
            profile["semantic_services"][key] = dict(pipeline="valu", latency_ns=2.,
                rate_elements_per_ns_cu=16., status="measured", source="synthetic region contract test")
        if mode is not None:
            profile["layout_region_pricing"] = mode
        binding = dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                       grid=[1, 1, 1], launch_arity=3, arguments=[])
        result = json.loads(hcu.score_early_layout(parsed, json.dumps(binding), STAGE,
            json.dumps(profile, separators=(",", ":")), [1, 1, 1], assumptions, include_trace=True))
        assert not result.get("target_candidate_timings_used")
        return result

    return score


def part_layouts(waves):
    return f'''#part = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64],
                                    warpsPerCTA = [{waves}], order = [0]}}>
#combined = #ttg.blocked<{{sizePerThread = [1, 2], threadsPerWarp = [64, 1],
                          warpsPerCTA = [{waves}, 1], order = [1, 0]}}>'''


@pytest.mark.parametrize("waves", [1, 2, 4])
def test_register_join_split_capacity_and_forwarding(run, waves):
    n = 64 * waves
    part, combined = f"tensor<{n}xf32, #part>", f"tensor<{n}x2xf32, #combined>"
    body = f'''%r = tt.make_range {{start = 0 : i32, end = {n} : i32}} : tensor<{n}xi32, #part>
    %f = arith.sitofp %r : tensor<{n}xi32, #part> to {part}
    %g = arith.addf %f, %f : {part}
    %j = tt.join %f, %g : {part} -> {combined}
    %l, %h = tt.split %j : {combined} -> {part}
    %out = arith.addf %l, %h : {part}'''
    baseline = run(part_layouts(waves), body, waves=waves, mode=None)
    assert not baseline.get("score_available")
    assert "explicit conditional shared strategy report" in baseline.get("failure", "")
    assert "layout_region_pricing" not in baseline
    actual = run(part_layouts(waves), body, waves=waves)
    assert actual.get("score_available"), actual.get("failure")
    proof = actual["layout_region_pricing"]
    assert proof["shared_plan_recovered"]
    assert not proof["extern_scratch_proofs"] and not proof["matrix_operand_regions"]
    rows = proof["register_forwarding"]
    assert {row["kind"] for row in rows} == {"tt.join", "tt.split"}
    assert all(row["register_bit"] == 0 and row["combined_register_slots"] == 2 and
               row["part_register_slots"] == 1 and row["new_scratch_bytes"] == 0 and
               not row["cross_lane_or_wave_work"] for row in rows)
    assert actual["capacity"]["scenarios"]["unpacked:current_attributes"]["shared_bytes_per_cta"] == 0
    coverage = actual["semantic_coverage"]
    assert any(k.startswith("tt.join|") for k in coverage)
    assert any(k.startswith("tt.split|") for k in coverage)


@pytest.mark.parametrize("symbol,arity", [("__ocml_exp_f32", 1), ("__triton_hip_fast_fdividef", 2)])
def test_known_extern_proves_only_scratch_until_explicit_price(run, symbol, arity):
    part = "tensor<64xf32, #part>"
    args = ", ".join(["%f"] * arity)
    types = ", ".join([part] * arity)
    body = f'''%r = tt.make_range {{start = 0 : i32, end = 64 : i32}} : tensor<64xi32, #part>
    %f = arith.sitofp %r : tensor<64xi32, #part> to {part}
    %g = tt.extern_elementwise {args} {{libname = "", libpath = "", pure = true, symbol = "{symbol}"}} : ({types}) -> {part}
    %out = arith.addf %g, %f : {part}'''
    key = "tt.extern_elementwise|" + ",".join(["tensor:f32"] * arity) + "->tensor:f32|symbol=" + symbol
    missing = run(part_layouts(1), body)
    assert not missing.get("score_available")
    assert missing["layout_region_pricing"]["shared_plan_recovered"]
    assert missing["layout_region_pricing"]["extern_scratch_proofs"][0]["typed_compute_price_required"]
    assert key in missing.get("failure", "")
    actual = run(part_layouts(1), body, services=[key])
    assert actual.get("score_available"), actual.get("failure")
    assert actual["semantic_coverage"][key] == 1
    assert actual["capacity"]["scenarios"]["unpacked:current_attributes"]["shared_bytes_per_cta"] == 0


def test_unrecognized_extern_remains_unpriced(run):
    body = '''%f = arith.constant dense<1.0> : tensor<64xf32, #part>
    %g = tt.extern_elementwise %f {libname = "", libpath = "", pure = true, symbol = "unverified_float_symbol"} : (tensor<64xf32, #part>) -> tensor<64xf32, #part>'''
    result = run(part_layouts(1), body)
    assert not result.get("score_available")
    assert not result["layout_region_pricing"]["extern_scratch_proofs"]
    assert not result["layout_region_pricing"]["shared_plan_recovered"]


def test_dot_operand_region_keeps_unselected_matrix_price_missing(run):
    layouts = '''#base = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [4, 16], warpsPerCTA = [2, 1], order = [1, 0]}>'''
    body = '''%a = arith.constant dense<1.0> : tensor<16x64xbf16, #base>
    %b = arith.constant dense<1.0> : tensor<64x16xbf16, #base>
    %c = arith.constant dense<0.0> : tensor<16x16xf32, #base>
    %x = ttg.convert_layout %a : tensor<16x64xbf16, #base> -> tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #base}>>
    %y = ttg.convert_layout %b : tensor<64x16xbf16, #base> -> tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #base}>>
    %z = tt.dot %x, %y, %c : tensor<16x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #base}>> * tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #base}>> -> tensor<16x16xf32, #base>'''
    actual = run(layouts, body, waves=2)
    assert not actual.get("score_available")
    assert "nonlocal layout conversion" in actual.get("failure", "")
    rows = actual["layout_region_pricing"]["matrix_operand_regions"]
    assert {row["operand"] for row in rows} == {0, 1}
    assert all(row["exclusive_consumer_and_parent_proved"] and row["source_physical_waves"] == 2 and
               row["scratch_bytes"] is None and not row["matrix_region_price_available"] and
               not row["destination_ownership_available"] for row in rows)


def test_unit_numerator_requires_reciprocal_specific_price(run):
    part = "tensor<64xf32, #part>"
    base_key = "tt.extern_elementwise|tensor:f32,tensor:f32->tensor:f32|symbol=__triton_hip_fast_fdividef"
    reciprocal_key = base_key + "|lowering=reciprocal"
    body = f'''%r = tt.make_range {{start = 0 : i32, end = 64 : i32}} : tensor<64xi32, #part>
    %f = arith.sitofp %r : tensor<64xi32, #part> to {part}
    %one = arith.constant dense<1.0> : {part}
    %g = tt.extern_elementwise %one, %f {{libname = "", libpath = "", pure = true, symbol = "__triton_hip_fast_fdividef"}} : ({part}, {part}) -> {part}
    %out = arith.addf %g, %f : {part}'''
    missing = run(part_layouts(1), body, services=[base_key])
    assert not missing.get("score_available")
    assert reciprocal_key in missing.get("failure", "")
    assert not missing["layout_region_pricing"]["extern_price_quotes"]
    actual = run(part_layouts(1), body, services=[reciprocal_key])
    assert actual.get("score_available"), actual.get("failure")
    quote, = actual["layout_region_pricing"]["extern_price_quotes"]
    assert quote["key"] == reciprocal_key
    assert quote["source"] == "synthetic region contract test"
    assert quote["ordinary_llvm_pipeline"] and not quote["target_candidate_timings_used"]
    assert actual["semantic_coverage"][reciprocal_key] == 1

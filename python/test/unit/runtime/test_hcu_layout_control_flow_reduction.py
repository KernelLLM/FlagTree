"""CPU-only contracts for opt-in native HCU local reduction pricing."""
import json
from copy import deepcopy

import pytest

MODE = "gfx936-wave64-v1"
MISSING_WAVE = "wave.reduce.arith.addf|f32|lanes=4|stride=8|masked=0"
TUPLE_LAYOUT = "#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>"
ROW_LAYOUT = "#blocked = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>"
SLICE_LAYOUT = """#parent = #ttg.blocked<{sizePerThread = [1, 8], threadsPerWarp = [1, 64], warpsPerCTA = [8, 1], order = [1, 0]}>
#slice = #ttg.slice<{dim = 1, parent = #parent}>"""

TUPLE = '''    %v = arith.constant dense<2.0> : tensor<256xf32, #blocked>
    %i = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %r:2 = "tt.reduce"(%v, %i) <{axis = 0 : i32}> ({
    ^bb0(%v0: f32, %i0: i32, %v1: f32, %i1: i32):
      %equal = arith.cmpf oeq, %v0, %v1 : f32
      %less_i = arith.cmpi slt, %i0, %i1 : i32
      %tie = arith.andi %equal, %less_i : i1
      %greater = arith.cmpf ogt, %v0, %v1 : f32
      %better = arith.ori %greater, %tie : i1
      %value = arith.select %better, %v0, %v1 : f32
      %idx = arith.select %better, %i0, %i1 : i32
      tt.reduce.return %value, %idx : f32, i32
    }) : (tensor<256xf32, #blocked>, tensor<256xi32, #blocked>) -> (f32, i32)'''

ROW = '''    %v = arith.constant dense<2.0> : tensor<4x8xf32, #blocked>
    %r = "tt.reduce"(%v) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (tensor<4x8xf32, #blocked>) -> tensor<8xf32, #ttg.slice<{dim = 0, parent = #blocked}>>'''

SLICE = '''    %v = arith.constant dense<2.0> : tensor<8xf32, #slice>
    %r = "tt.reduce"(%v) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (tensor<8xf32, #slice>) -> f32'''


@pytest.fixture
def score(tmp_path):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    nominal = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))

    def run(body, layout, *, waves=1, mode=MODE, edit=None, inventory=False):
        profile = deepcopy(nominal)
        profile["store_consumer_waves"] = False
        if mode is not None:
            profile["reduction_local_pricing"] = mode
        if edit:
            edit(profile)
        source = f'''{layout}
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
  ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @reduction() {{
{body}
    tt.return
  }}
}}'''
        path = tmp_path / "reduce.ttgir"
        path.write_text(source)
        binding = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                                  grid=[1, 1, 1], launch_arity=3, arguments=[]))
        result = json.loads(hcu.score_early_layout(ir.parse_mlir_module(str(path), context),
            binding, STAGE, json.dumps(profile, separators=(",", ":")), [1, 1, 1],
            True, include_trace=not inventory, collect_price_keys=inventory))
        return result

    return run


def local_receipt(result):
    assert result["score_available"], result.get("failure")
    row, = result["reduction_implementations"]
    return row["local_reduction_pricing"]


def test_tuple_exact_combiner_and_physical_word_stages(score):
    old = score(TUPLE, TUPLE_LAYOUT, mode=None)
    assert not old["score_available"]
    assert old["failure"] == "reduction requires a single input/result and combiner block"
    result = score(TUPLE, TUPLE_LAYOUT)
    local = local_receipt(result)
    assert local["route"] == "argmax-f32-i32-warp-tuple"
    assert local["fold_combines_per_packet"] == 3
    assert local["fields_per_group"] == 2
    assert len(local["combine_dag"]) == 7
    assert all(x["anchor_source"] and x["anchor_status"] for x in local["combine_dag"])
    assert [row["xor"] for row in local["xor_steps"]] == [32, 16, 8, 4, 2, 1]
    assert [len(row["components_per_word"]) for row in local["xor_steps"]] == [3, 1, 2, 2, 1, 1]
    assert all(component["anchor_source"] for row in local["xor_steps"]
               for component in row["components_per_word"])
    labels = [row["label"] for row in result["service_graph"]["tasks"]]
    assert sum(":field" in label and label.endswith(":ds_bpermute") for label in labels) == 2
    assert sum(":field" in label and label.endswith(":dpp") for label in labels) == 12
    assert result.get("deployment_ineligible_reason")


def test_tuple_mismatched_semantics_rejects(score):
    changed = TUPLE.replace("arith.cmpi slt, %i0, %i1", "arith.cmpi sgt, %i0, %i1")
    result = score(changed, TUPLE_LAYOUT)
    assert not result["score_available"]
    assert "single input/result" in result["failure"]


def test_tuple_missing_component_does_not_invent_price(score):
    def remove(profile):
        del profile["semantic_services"]["arith.cmpf|tensor:f32,tensor:f32->tensor:i1|predicate=oeq"]
    result = score(TUPLE, TUPLE_LAYOUT, edit=remove)
    assert not result["score_available"]
    assert "missing typed reduction component" in result["failure"]


def test_missing_interleaved_reduce_uses_proved_xor_steps(score):
    def remove(profile):
        profile["semantic_services"].pop(MISSING_WAVE, None)
    old = score(ROW, ROW_LAYOUT, mode=None, edit=remove)
    assert not old["score_available"] and MISSING_WAVE in old["failure"]
    result = score(ROW, ROW_LAYOUT, edit=remove)
    local = local_receipt(result)
    assert local["route"] == "missing-f32-add-wave-service-components"
    assert (local["lanes"], local["lane_stride"]) == (4, 8)
    assert [row["xor"] for row in local["xor_steps"]] == [16, 8]
    assert [len(row["components_per_word"]) for row in local["xor_steps"]] == [1, 2]
    assert local["fields_per_group"] == 1


def test_existing_composite_reduction_price_has_precedence(score):
    def exact(profile):
        profile["semantic_services"][MISSING_WAVE] = dict(
            latency_ns=5., rate_elements_per_ns_cu=10., pipeline="valu",
            source="synthetic exact service test", status="measured")
    result = score(ROW, ROW_LAYOUT, edit=exact)
    assert result["score_available"], result.get("failure")
    row, = result["reduction_implementations"]
    assert "local_reduction_pricing" not in row
    assert MISSING_WAVE in row["services"]


def test_slice_scalar_cross_wave_uses_canonical_partials(score):
    old = score(SLICE, SLICE_LAYOUT, waves=8, mode=None)
    assert not old["score_available"] and "blocked encoding" in old["failure"]
    result = score(SLICE, SLICE_LAYOUT, waves=8)
    local = local_receipt(result)
    assert local["route"] == "slice-canonical-scalar-cross-wave"
    assert local["partial_words"] == 8 and local["scratch_bytes"] == 32
    assert local["lanes_replicated"] == 64 and local["physical_waves"] == 8
    assert local["masked_merge_service"]["anchor_source"]
    assert local["masked_merge_service"]["key"].endswith("lanes=8|stride=1|masked=1")

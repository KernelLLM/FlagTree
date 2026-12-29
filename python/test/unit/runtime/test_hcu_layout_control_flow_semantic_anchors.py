"""Native proof and price provenance tests for the two scoped C3 semantic gaps."""
import json
from copy import deepcopy

import pytest

MODE = "gfx936-wave64-v1"
ADD_PTR_ANCHOR = "tt.addptr|scalar:!tt.ptr<bf16>,scalar:i64->scalar:!tt.ptr<bf16>"
MIN_ANCHOR = "arith.minsi|tensor:i32,tensor:i32->tensor:i32"
MINUI = "arith.minui|tensor:i32,tensor:i32->tensor:i32"


def addptr_key(pointee):
    return f"tt.addptr|scalar:!tt.ptr<{pointee}>,scalar:i64->scalar:!tt.ptr<{pointee}>"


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

    def score(body, types=(), *, local=MODE, control=False, edit=None, inventory=False):
        args = ", ".join(f"%arg{i}: {ty}" for i, ty in enumerate(types))
        bindings = []
        for i, ty in enumerate(types):
            if ty.startswith("!tt.ptr"):
                inner = ty.removeprefix("!tt.ptr<").removesuffix(">")
                bindings.append(dict(index=i, path=[i], kind="pointer", tensor=dict(
                    element_bytes=int(inner[1:]) // 8, shape=[1024], strides=[1])))
            else:
                bindings.append(dict(index=i, path=[i], kind="integer",
                    bits=int(ty[1:]), unsigned=False, value=7))
        source = f'''#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
  ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test({args}) {{
{body}
    tt.return
  }}
}}'''
        path = tmp_path / "semantic.ttgir"
        path.write_text(source)
        binding = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                                  grid=[4, 1, 1], launch_arity=3, arguments=bindings))
        profile = deepcopy(nominal)
        profile["store_consumer_waves"] = False
        if local is not None:
            profile["semantic_local_pricing"] = local
        if control:
            profile["control_flow_scenarios"] = "cta-static-v1"
        if edit:
            edit(profile)
        result = json.loads(hcu.score_early_layout(ir.parse_mlir_module(str(path), context),
            binding, STAGE, json.dumps(profile, separators=(",", ":")), [4, 1, 1], True,
            include_trace=not inventory, collect_price_keys=inventory))
        return result, profile
    return score


def quote(result, key):
    rows = result.get("semantic_local_pricing", {}).get("quotes", [])
    return [row for row in rows if row["key"] == key]


@pytest.mark.parametrize("pointee", ["i32", "i64"])
def test_scalar_global_gep_uses_typed_measured_anchor(run, pointee):
    body = f'''    %pid = tt.get_program_id x : i32
    %wide = arith.extsi %pid : i32 to i64
    %stride = arith.constant 20 : i64
    %offset = arith.muli %wide, %stride : i64
    %ptr = tt.addptr %arg0, %offset : !tt.ptr<{pointee}>, i64'''
    key = addptr_key(pointee)
    def omit(profile):
        profile["semantic_services"].pop(key, None)
    old, _ = run(body, (f"!tt.ptr<{pointee}>",), local=None, edit=omit)
    assert not old["score_available"] and key in old["failure"]
    result, profile = run(body, (f"!tt.ptr<{pointee}>",), edit=omit)
    assert result["score_available"], result.get("failure")
    row, = quote(result, key)
    assert row["anchor_keys"] == [ADD_PTR_ANCHOR]
    assert row["pipeline"] == "scalar_alu" and row["anchor_status"] == ["measured"]
    assert row["latency_ns"] == profile["semantic_services"][ADD_PTR_ANCHOR]["latency_ns"]
    selected = [task for task in result["service_graph"]["tasks"] if task["label"].endswith(":tt.addptr")]
    assert len(selected) == 4


def test_load_derived_gep_index_cannot_borrow_scalar_price(run):
    body = '''    %offset = tt.load %arg1 : !tt.ptr<i64>
    %ptr = tt.addptr %arg0, %offset : !tt.ptr<i32>, i64'''
    key = addptr_key("i32")
    def omit(profile):
        profile["semantic_services"].pop(key, None)
    result, _ = run(body, ("!tt.ptr<i32>", "!tt.ptr<i64>"), edit=omit, inventory=True)
    assert not quote(result, key)
    entries = result["price_key_inventory"]["lookups"]
    assert any(row["missing"] and key in row["keys"] for row in entries)


def test_unsigned_min_dword_price_does_not_change_signed_semantics(run):
    body = '''    %index = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #blocked>
    %cap = arith.constant dense<3> : tensor<64xi32, #blocked>
    %out = arith.minui %index, %cap : tensor<64xi32, #blocked>'''
    def omit(profile):
        profile["semantic_services"].pop(MINUI, None)
    old, _ = run(body, local=None, edit=omit)
    assert not old["score_available"] and "arith.minui" in old["failure"]
    result, profile = run(body, edit=omit)
    assert result["score_available"], result.get("failure")
    row, = quote(result, MINUI)
    assert row["anchor_keys"] == [MIN_ANCHOR]
    assert row["pipeline"] == "valu" and row["anchor_status"] == ["measured"]
    assert row["latency_ns"] == profile["semantic_services"][MIN_ANCHOR]["latency_ns"]
    labels = [task["label"] for task in result["service_graph"]["tasks"]]
    assert sum(label.endswith(":arith.minui") for label in labels) == 4
    assert not any(label.endswith(":arith.minsi") for label in labels)


def test_control_alias_anchor_and_pipeline_validation(run):
    body = '''    %pid = tt.get_program_id x : i32
    %two = arith.constant 2 : i32
    %cond = arith.cmpi slt, %pid, %two : i32
    scf.if %cond {
      %sum = arith.addi %pid, %two : i32
    }'''
    result, profile = run(body, control=True)
    assert result["score_available"], result.get("failure")
    anchors = result["control_flow_scenarios"]["control_lowering"]["used_anchors"]
    counts = {row["semantic"]: row["cta_occurrences"] for row in anchors}
    assert counts == {"scf.if.enter": 4, "scf.if.exit": 2}
    for row in anchors:
        anchor = profile["semantic_services"][row["profile_key"]]
        assert row["scalar_pipeline_compatible"] and row["pipeline"] == "scalar_alu"
        assert row["anchor_source"] == anchor["source"]
        assert row["anchor_status"] == anchor["status"]
        assert row["physical_wave_occurrences"] == row["cta_occurrences"]
    def wrong(profile):
        profile["semantic_services"]["cf.br|->"]["pipeline"] = "valu"
    wrong_result, _ = run(body, control=True, edit=wrong)
    assert not wrong_result["score_available"]
    assert "cf.br|->" in wrong_result["failure"]
    bad, = [row for row in wrong_result["control_flow_scenarios"]["control_lowering"]["used_anchors"]
            if row["semantic"] == "scf.if.exit"]
    assert not bad["scalar_pipeline_compatible"]

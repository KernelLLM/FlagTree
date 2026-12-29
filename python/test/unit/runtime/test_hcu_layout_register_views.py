"""Cloned SSA views preserve facts. Work stays in the issuing pipeline."""

import pytest

from test_hcu_instruction_pricing import MASK, unified
from test_hcu_layout_semantic_services import MODE, native, run
from test_hcu_layout_control_flow_semantic_anchors import run as pointer_run


def select_after_view(waves, registers, uniform=False):
    count = 64 * waves * registers
    index = f"tensor<{count}xi32, #blocked>"
    data = f"tensor<{count}xi16, #blocked>"
    fp = f"tensor<{count}xf32, #blocked>"
    mask = f"tensor<{count}xi1, #blocked>"
    source = (f"tt.splat %a0 : i32 -> {index}" if uniform else
              f"tt.make_range {{start = 0 : i32, end = {count} : i32}} : {index}")
    return f"""
    %r = {source}
    %cast = tt.bitcast %r : {index} -> {fp}
    %lane = tt.bitcast %cast : {fp} -> {index}
    %bound = arith.constant dense<13> : {index}
    %pred = arith.cmpi slt, %lane, %bound : {index}
    %a = arith.constant dense<11> : {data}
    %b = arith.constant dense<4> : {data}
    %result = arith.select %pred, %a, %b : {mask}, {data}
    """


@pytest.mark.parametrize("waves,registers", [(1, 1), (2, 4), (4, 8), (8, 1), (16, 2)])
def test_view_carries_a_lane_predicate_without_charging_for_the_cast(run, waves, registers):
    result, _ = run(select_after_view(waves, registers), mode=MODE, edit=unified, waves=waves)
    assert result["score_available"], result.get("failure")
    term, = result["semantic_local_pricing"]["quotes"]
    assert term["register_work"]["family"] == "select"
    assert term["anchor_keys"] == [MASK]
    assert term["latency_factor"] == term["issue_factor"] == 1


def test_reinterpreting_a_broadcast_does_not_prove_a_lane_source(run):
    result, _ = run(select_after_view(1, 1, True), ("i32",), mode=MODE, edit=unified)
    assert not result["score_available"] and "arith.select" in result["failure"]


EXP = "math.exp2|tensor:f32->tensor:f32"
BYTE = "tt.addptr|scalar:!tt.ptr<i1>,scalar:i32->scalar:!tt.ptr<i1>"


def with_rounding(profile):
    unified(profile)
    table = profile["semantic_services"]
    table["math.ceil|tensor:f32->tensor:f32"] = dict(table[MASK], status="measured", source="rounding fixture")


@pytest.mark.parametrize("waves", [1, 2, 4, 8])
def test_exp2_after_a_vector_issued_rounding_is_one_wave_group(run, waves):
    from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog
    result, profile = run("""
    %x = math.ceil %a0 : f32
    %v = math.exp2 %x : f32
    """, ("f32",), mode=MODE, edit=with_rounding, waves=waves)
    assert result["score_available"], result.get("failure")
    term, = [q for q in result["semantic_local_pricing"]["quotes"] if q["key"].startswith("math.exp2|")]
    assert term["register_work"]["family"] == "exp2-f32"
    assert term["pipeline"] == "valu" and term["anchor_keys"] == [EXP]
    assert ServiceCatalog(profile).local_price(term["key"], term).latency_ns == profile["semantic_services"][EXP]["latency_ns"]


@pytest.mark.parametrize("source,args", [("%x = arith.constant 2.0 : f32", ()), ("", ("f32",))])
def test_constant_or_unclassified_scalar_does_not_borrow_vector_price(run, source, args):
    operand = "%a0" if args else "%x"
    result, _ = run(source + f"\n %y = math.exp2 {operand} : f32", args, mode=MODE, edit=unified)
    assert not result["score_available"] and "math.exp2" in result["failure"]


@pytest.mark.parametrize("element,eligible", [("i8", True), ("i16", False), ("i32", False)])
def test_byte_index_uses_a_whole_gep_price_once(pointer_run, element, eligible):
    ptr = f"!tt.ptr<{element}>"
    key = f"tt.addptr|scalar:{ptr},scalar:i32->scalar:{ptr}"

    def remove_specific(profile):
        unified(profile)
        profile["semantic_services"].pop(key, None)

    result, profile = pointer_run(f"""
    %pid = tt.get_program_id x : i32
    %sum = arith.addi %pid, %arg1 : i32
    %ptr = tt.addptr %arg0, %sum : {ptr}, i32
    """, (ptr, "i32"), edit=remove_specific)
    assert bool(result["score_available"]) == eligible, result.get("failure")
    if eligible:
        q, = result["semantic_local_pricing"]["quotes"]
        assert q["anchor_keys"] == [BYTE] and q["pipeline"] == "scalar_alu"
        assert q["issue_factor"] == q["latency_factor"] == 1
        assert q["latency_ns"] == profile["semantic_services"][BYTE]["latency_ns"]
    else:
        assert key in result["failure"]

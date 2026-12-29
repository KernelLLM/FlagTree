"""Per-invocation VMEM inventory and native register-broadcast semantics."""

import json
from pathlib import Path

import pytest

from triton.backends.hcu.layout_opt.models.memory.region_memory import normal_memory, region_memory


def projection(*rows):
    return {"projected_memory_request_bounds": {
        "schema": "hcu-early-region-memory-request-bounds-v1", "operations": rows}}


def access(op, masked=False):
    return dict(operation=op, kind="load", bound_available=True, control_region="body",
                charged_wave_packets=2, charged_payload_bytes=32, maximum_wave_issue_slots=8,
                maximum_aligned_segment_requests=12, segment_bytes=16, has_ssa_mask=masked)


def test_separate_issue_payload_segments_and_unknown_wait():
    work = {"body": dict(global_wave_packets=4, global_payload_bytes=64)}
    data = projection(access(0), access(1, True))
    inventory = region_memory(data, work)["body"]
    assert inventory.issue_packets == 4
    assert inventory.segment_requests_upper == 24
    assert inventory.traffic_bytes_upper == 384
    assert inventory.exposed_wait_ns is None
    assert normal_memory(data, work)["body"] == {
        "nominal": (4, 64), "masked-empty": (2, 32), "segment-upper": (16, 384)}
    data["projected_memory_request_bounds"]["operations"][0]["maximum_aligned_segment_requests"] *= 2
    changed = region_memory(data, work)["body"]
    assert changed.issue_packets == inventory.issue_packets
    assert changed.traffic_bytes_upper == 576 and changed.exposed_wait_ns is None


@pytest.mark.parametrize("change", [dict(operation=0), dict(has_ssa_mask=1), dict(segment_bytes=0),
                                    dict(maximum_wave_issue_slots=1), dict(maximum_aligned_segment_requests=-1),
                                    dict(kind="atomic"), dict(bound_available=False), dict(charged_payload_bytes=3)])
def test_invalid_or_inconsistent_receipts_fail_closed(change):
    with pytest.raises(ValueError):
        normal_memory(projection(access(0), access(1) | change),
                      {"body": dict(global_wave_packets=4, global_payload_bytes=64)})


@pytest.mark.parametrize("size,logical,effective", [(1, 4, 1), (2, 4, 2), (16, 4, 4), (512, 4, 4)])
def test_native_loads_keep_wave_replicas_and_side_effects(tmp_path, size, logical, effective):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    root = Path(__file__).resolve().parents[4]
    profile = (root / "third_party/hcu/backend/layout_prices/PROFILE.json").read_text()
    grid = [1, 1, 1]
    launch = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                             launch_arity=1, grid=grid, arguments=[dict(index=0, kind="pointer", path=[0],
                             tensor=dict(element_bytes=4, shape=[size], strides=[1]))]))
    path = tmp_path / "load.ttgir"
    ptr = f"tensor<{size}x!tt.ptr<i32>, #blk>"
    idx = f"tensor<{size}xi32, #blk>"
    path.write_text(f"""
#blk = #ttg.blocked<{{sizePerThread=[4], threadsPerWarp=[64], warpsPerCTA=[2], order=[0]}}>
module attributes {{"ttg.num-ctas"=1:i32,"ttg.num-warps"=2:i32,
                   ttg.target="hip:gfx936","ttg.threads-per-warp"=64:i32}} {{
  tt.func public @kernel(%p: !tt.ptr<i32> {{tt.divisibility=16:i32}}) {{
    %r = tt.make_range {{start=0:i32,end={size}:i32}} : {idx}
    %s = tt.splat %p : !tt.ptr<i32> -> {ptr}
    %ptr = tt.addptr %s, %r : {ptr}, {idx}
    %x = tt.load %ptr : {ptr}
    %pred = arith.cmpi slt, %x, %r : {idx}
    %y = tt.load %ptr, %pred, %x : {ptr}
    %a = tt.atomic_rmw add, relaxed, gpu, %ptr, %x : ({ptr}, {idx}) -> {idx}
    %z = tt.load %ptr {{isVolatile = true}} : {ptr}
    tt.store %ptr, %y : {ptr}
    tt.return
  }}
}}
""")
    module = ir.parse_mlir_module(str(path), context)
    assert module.verify()
    original = module.str_nodebug()
    data = json.loads(hcu.projected_structural_service(module, launch, profile, grid))
    assert module.str_nodebug() == original
    first, masked, atomic, volatile, store = data["projected_memory_request_bounds"]["operations"]
    for row in (first, masked):
        assert row["logical_register_slots"] == logical
        assert row["effective_register_slots"] == effective
        assert row["maximum_wave_issue_slots"] == 2 * effective
        assert row["charged_wave_packets"] == 2 * effective / row["vector_elements"]
    if size == 2:
        assert first["vector_elements"] == 2
    assert atomic["kind"] == "atomic" and atomic["effective_register_slots"] == logical
    assert store["effective_register_slots"] == volatile["effective_register_slots"] == logical
    dynamic, = data["dynamic_control"]["memory_operations"]
    assert dynamic["possible_issued_wave_packets"] == masked["charged_wave_packets"]

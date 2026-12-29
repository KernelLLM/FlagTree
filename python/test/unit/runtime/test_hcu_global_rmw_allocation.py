"""CPU-only coverage of early LDS allocation for typed global RMW."""

import json

import pytest


compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")


def footprint(tmp_path, *, operation="plain", address_space=1, use_return=False, local_allocation=False):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.layout_analytic import STAGE

    data = "tensor<128xi32, #blocked>"
    mask = "tensor<128xi1, #blocked>"
    pointer = "!tt.ptr<i32>" if address_space == 1 else f"!tt.ptr<i32, {address_space}>"
    pointers = f"tensor<128x{pointer}, #blocked>"
    shared = "!ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable>"
    operations = {
        "plain": f"""
    %base = tt.splat %ptr : {pointer} -> {pointers}
    %offset = tt.addptr %base, %idx : {pointers}, {data}
    %old = tt.atomic_rmw add, acq_rel, gpu, %offset, %ones, %mask : ({pointers}, {data}, {mask}) -> {data}
""",
        "buffer": f"""
    %old = hcug.buffer_atomic_rmw add, acq_rel, gpu, %ones, %ptr[%idx], %mask : {data}
""",
        "cas": f"""
    %base = tt.splat %ptr : {pointer} -> {pointers}
    %offset = tt.addptr %base, %idx : {pointers}, {data}
    %old = tt.atomic_cas acq_rel, gpu, %offset, %ones, %ones : ({pointers}, {data}, {data}) -> {data}
""",
        "none": "",
    }
    use = f"hcug.buffer_store %old, %out[%idx], %mask : {data}" if use_return else ""
    local = f"ttg.local_dealloc %allocation : {shared}" if local_allocation else ""
    allocate = f"%allocation = ttg.local_alloc %ones : ({data}) -> {shared}" if local_allocation else ""
    text = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}}>
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @allocation_contract(%ptr: {pointer}, %out: !tt.ptr<i32>) {{
    %idx = tt.make_range {{end = 128 : i32, start = 0 : i32}} : {data}
    %ones = arith.constant dense<1> : {data}
    %mask = arith.constant dense<true> : {mask}
    {allocate}
    {operations[operation]}
    {use}
    {local}
    tt.return
  }}
}}
"""
    path = tmp_path/"atomic-allocation.ttgir"
    path.write_text(text)
    context = ir.context()
    ir.load_dialects(context)
    compiler.HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    assert module.verify()
    original = module.str_nodebug()
    supply = json.loads(hcu.early_wave_supply_resources(module))
    report = json.loads(hcu.analyze_early_layout(module, "", STAGE))
    assert module.str_nodebug() == original and report["passes_executed"] == 0
    assert supply["pressure_available"]
    return supply["shared_candidates"], report["resources"]["shared_plan"]


@pytest.mark.parametrize("operation", ["plain", "buffer"])
def test_global_rmw_with_unused_result_has_a_real_zero_allocation(tmp_path, operation):
    available, plan = footprint(tmp_path, operation=operation)
    assert plan["available"] and available == {"current_attributes": 0}


@pytest.mark.parametrize("operation", ["plain", "buffer"])
def test_using_global_rmw_result_preserves_unsupported_allocation(tmp_path, operation):
    reserved, plan = footprint(tmp_path, operation=operation, use_return=True)
    assert not reserved and not plan["available"] and plan["unsupported"]


def test_local_or_unknown_pointer_does_not_get_a_global_contract(tmp_path):
    available, plan = footprint(tmp_path, address_space=3)
    assert not available and not plan["available"]
    assert any(row["reason"] == "no supported LDS atomic scratch contract" for row in plan["unsupported"])


def test_cas_keeps_existing_limits_even_when_unused(tmp_path):
    available, plan = footprint(tmp_path, operation="cas")
    assert not available and not plan["available"]


@pytest.mark.parametrize("operation", ["plain", "buffer"])
def test_an_unrelated_live_lds_allocation_is_still_counted(tmp_path, operation):
    baseline, _ = footprint(tmp_path, operation="none", local_allocation=True)
    candidate, plan = footprint(tmp_path, operation=operation, local_allocation=True)
    assert plan["available"] and candidate == baseline == {"current_attributes": 512}

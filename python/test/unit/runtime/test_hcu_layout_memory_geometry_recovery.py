"""The native geometry fallback must preserve every physical packet and mask."""

import json

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.profiles import STAGE
from triton.backends.hcu.layout_opt.models.memory_obligations import verify_regular_phase_batches


@pytest.fixture
def geometry_module(tmp_path):
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)

    def make(*, waves=1, stripe=1, phase=1, store=False, mask="none", stride=1, collision=False,
             reverse_packets=False, aligned=True):
        alignment = " {tt.divisibility = 16 : i32}" if aligned else ""
        extra_arg = ", %maskptr: !tt.ptr<i32> {tt.divisibility = 16 : i32}" if mask == "runtime" else ""
        arguments = [dict(index=0, path=[0], kind="pointer", tensor=dict(element_bytes=2, shape=[4096], strides=[1]))]
        if extra_arg:
            arguments.append(dict(index=1, path=[1], kind="pointer", tensor=dict(element_bytes=4, shape=[256], strides=[1])))
        lines = ["%ix = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>"]
        mask_operand = ""
        if mask is not None and mask != "none":
            if mask == "runtime":
                lines.extend(("%data = hcug.buffer_load %maskptr[%ix] : tensor<256xi32, #blocked>",
                              "%zero = arith.constant dense<0> : tensor<256xi32, #blocked>",
                              "%mask = arith.cmpi ne, %data, %zero : tensor<256xi32, #blocked>"))
            else:
                period, bound = (64, 32) if mask == "prefix32" else (128, 64)
                lines.extend((f"%period = arith.constant dense<{period}> : tensor<256xi32, #blocked>",
                              f"%limit = arith.constant dense<{bound}> : tensor<256xi32, #blocked>",
                              "%mod = arith.remui %ix, %period : tensor<256xi32, #blocked>",
                              "%mask = arith.cmpi ult, %mod, %limit : tensor<256xi32, #blocked>"))
            mask_operand = ", %mask"
        offset = "%ix"
        if reverse_packets:
            lines.extend(("%bit = arith.constant dense<128> : tensor<256xi32, #blocked>",
                          "%reverse = arith.xori %ix, %bit : tensor<256xi32, #blocked>"))
            offset = "%reverse"
        if collision:
            lines.extend(("%cycle = arith.constant dense<64> : tensor<256xi32, #blocked>",
                          f"%alias = arith.remui {offset}, %cycle : tensor<256xi32, #blocked>"))
            offset = "%alias"
        if stride != 1:
            lines.extend((f"%step = arith.constant dense<{stride}> : tensor<256xi32, #blocked>",
                          f"%sparse = arith.muli {offset}, %step : tensor<256xi32, #blocked>"))
            offset = "%sparse"
        if phase:
            lines.extend((f"%phase = arith.constant dense<{phase}> : tensor<256xi32, #blocked>",
                          f"%phased = arith.addi {offset}, %phase : tensor<256xi32, #blocked>"))
            offset = "%phased"
        if store:
            lines.extend(("%val = arith.constant dense<0.0> : tensor<256xbf16, #blocked>",
                          f"hcug.buffer_store %val, %ptr[{offset}]{mask_operand} : tensor<256xbf16, #blocked>"))
        else:
            lines.append(f"%val = hcug.buffer_load %ptr[{offset}]{mask_operand} : tensor<256xbf16, #blocked>")
        body = "\n".join(lines)
        text = f"""#blocked = #ttg.blocked<{{sizePerThread = [{stripe}], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]}}>
        module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
          tt.func public @memory(%ptr: !tt.ptr<bf16>{alignment}{extra_arg}) {{
            {body}
            tt.return
          }}
        }}"""
        path = tmp_path / "module.ttgir"
        path.write_text(text)
        module = ir.parse_mlir_module(str(path), ctx)
        module.context = ctx
        assert module.verify()
        context = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid", grid=[1, 1, 1],
                                  launch_arity=3, arguments=arguments), sort_keys=True, separators=(",", ":"))
        scene = json.dumps(dict(schema="early-layout-scenario-v1", program_id=[0, 0, 0], loop_iterations=[], report_wave_stride=True))
        fingerprint = digest(module.str_nodebug())
        report = json.loads(hcu.analyze_early_layout(module, context, STAGE, 65536, 16, 2, scene))
        assert report["available"] and report["input_sha256"] == fingerprint == digest(module.str_nodebug())
        return report["memory_accesses"][-1]

    return make


@pytest.mark.parametrize("waves,stripe", [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2)])
def test_regular_nonzero_phase_is_exact_in_physical_packet_order(geometry_module, waves, stripe):
    access = geometry_module(waves=waves, stripe=stripe)
    physical = verify_regular_phase_batches(access, waves)
    geometry = access["buffer_batch_geometry"]
    basis = geometry["regular_phase_basis"]
    assert geometry["packets_per_wave"] == physical["packets"] and physical["packets_per_stripe"] == stripe
    assert geometry["first_relative_byte"] == basis["first_relative_byte"] == 2
    assert "address_basis" not in geometry
    for axis in ("lane_basis_bytes", "wave_basis_bytes", "packet_basis_bytes"):
        assert basis[axis] == physical["address_basis"][axis]


def test_aligned_or_reverse_packet_order_never_claim_regular_phase_fallback(geometry_module):
    normal = geometry_module(phase=0)["buffer_batch_geometry"]
    assert "regular_phase_basis" not in normal
    reverse = geometry_module(waves=2, reverse_packets=True)["buffer_batch_geometry"]
    assert "packet_order" not in reverse and "regular_phase_basis" not in reverse
    assert reverse["address_basis"]["packet_basis_bytes"] == [-256]


def test_partial_store_offsets_preserve_packet_masks_and_unique_destinations(geometry_module):
    access = geometry_module(phase=0, store=True, mask="prefix32", stride=8)
    geometry = access["buffer_batch_geometry"]
    assert geometry["lane_pattern"] == "prefix32" and "packet_order" not in geometry
    offsets = geometry["nonordinary_static_packet_offsets"]
    assert len(offsets) == 256 and offsets[:32] == list(range(0, 512, 16)) and offsets[32:64] == [-1] * 32
    assert offsets[64:96] == list(range(1024, 1536, 16))
    assert len({offset for offset in offsets if offset >= 0}) == access["active_element_slots"] == 128
    collision = geometry_module(phase=0, store=True, mask="prefix32", stride=8, collision=True)["buffer_batch_geometry"]
    assert "nonordinary_static_packet_offsets" not in collision and "static_packet_offsets" not in collision


def test_partial_nonzero_phase_is_exact_but_known_ordinary_mask_unchanged(geometry_module):
    unaligned = geometry_module(store=True, mask="prefix32")["buffer_batch_geometry"]
    assert unaligned["first_relative_byte"] == 2 and unaligned["lane_pattern"] == "prefix32"
    assert unaligned["nonordinary_static_packet_offsets"][:32] == list(range(2, 66, 2))
    ordinary = geometry_module(waves=2, phase=0, store=True, mask="alternate-waves")["buffer_batch_geometry"]
    assert ordinary["lane_pattern"] == "alternate-waves" and "packet_order" in ordinary
    assert "nonordinary_static_packet_offsets" not in ordinary


def test_unknown_alignment_and_runtime_masks_never_activate_exact_fallback(geometry_module):
    for kwargs in (dict(aligned=False), dict(mask="runtime")):
        access = geometry_module(**kwargs)
        assert access["available"] is False
        geometry = access.get("buffer_batch_geometry", {})
        assert "regular_phase_basis" not in geometry and "nonordinary_static_packet_offsets" not in geometry

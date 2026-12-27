"""Bitwise checks of the layout-only software conversions against ordinary HCU."""
import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv('HCU_LAYOUT_NATIVE_TESTS') != '1', reason='requires HCU bindings')


def program(src, dst, size=256):
    def width(dtype):
        return {'f8E4M3FN': 8, 'f8E4M3FNUZ': 8, 'f8E5M2': 8, 'f16': 16, 'f32': 32}[dtype]

    x, y = f'i{width(src)}', f'i{width(dst)}'
    rounding = ', rounding = rtne' if width(src) > width(dst) else ''
    return f"""
#b = #ttg.blocked<{{sizePerThread = [{size // 64}], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx936",
                   "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @packet(%in: !tt.ptr<{x}>, %out: !tt.ptr<{y}>) {{
    %pid = tt.get_program_id x : i32
    %n = arith.constant {size} : i32
    %start = arith.muli %pid, %n : i32
    %base = tt.splat %start : i32 -> tensor<{size}xi32, #b>
    %i = tt.make_range {{start = 0 : i32, end = {size} : i32}} : tensor<{size}xi32, #b>
    %j = arith.addi %i, %base : tensor<{size}xi32, #b>
    %a = tt.splat %in : !tt.ptr<{x}> -> tensor<{size}x!tt.ptr<{x}>, #b>
    %b = tt.splat %out : !tt.ptr<{y}> -> tensor<{size}x!tt.ptr<{y}>, #b>
    %p = tt.addptr %a, %j : tensor<{size}x!tt.ptr<{x}>, #b>, tensor<{size}xi32, #b>
    %q = tt.addptr %b, %j : tensor<{size}x!tt.ptr<{y}>, #b>, tensor<{size}xi32, #b>
    %raw = tt.load %p : tensor<{size}x!tt.ptr<{x}>, #b>
    %x = tt.bitcast %raw : tensor<{size}x{x}, #b> -> tensor<{size}x{src}, #b>
    %v = tt.fp_to_fp %x{rounding} : tensor<{size}x{src}, #b> -> tensor<{size}x{dst}, #b>
    %bits = tt.bitcast %v : tensor<{size}x{dst}, #b> -> tensor<{size}x{y}, #b>
    tt.store %q, %bits : tensor<{size}x!tt.ptr<{y}>, #b>
    tt.return
  }}
}}
"""


def expand(tmp_path, source):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    path = tmp_path / 'original.ttgir'
    path.write_text(source)
    module = ir.parse_mlir_module(str(path), ctx)
    module.context = ctx
    pm = ir.pass_manager(ctx)
    hcu.layout.add_fp8_conversions(pm)
    pm.run(module, 'layout_fp8_conversions')
    return module.str()


@pytest.mark.parametrize('src,dst,size,changed', [
    ('f8E4M3FN', 'f32', 256, True), ('f16', 'f8E4M3FN', 256, True),
    ('f8E4M3FN', 'f16', 64, False), ('f8E4M3FNUZ', 'f16', 256, False),
    ('f32', 'f8E5M2', 256, False),
])
def test_packet_scope(tmp_path, src, dst, size, changed):
    text = expand(tmp_path, program(src, dst, size))
    assert ('tt.fp_to_fp' not in text) == changed
    assert 'ttg.convert_layout' not in text


def inputs(src):
    import torch
    if src == 'f8E4M3FN':
        return torch.arange(256).to(torch.uint8)
    if src == 'f16':
        return torch.arange(65536).to(torch.int16)

    # For each finite magnitude, test the midpoint to its successor and
    # the adjacent binary32 values on either side. Include signed specials.
    def decode(code):
        exponent, mantissa = divmod(code, 8)
        return (mantissa if not exponent else (8 + mantissa) << (exponent - 1)) / 512

    mid = torch.tensor([(decode(i) + decode(i + 1)) / 2 for i in range(126)], dtype=torch.float32)
    m = mid.view(torch.int32)
    specials = torch.tensor([0, 1, 0x007fffff, 0x00800000, 0x43e00000, 0x43e80000,
                             0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff], dtype=torch.int32)
    values = torch.cat((m - 1, m, m + 1, specials))
    return torch.cat((values, values | -0x80000000))


@pytest.mark.skipif(os.getenv('HCU_LAYOUT_GPU_TESTS') != '1', reason='requires gfx936')
@pytest.mark.parametrize('src,dst', [('f8E4M3FN', 'f16'), ('f8E4M3FN', 'f32'),
                                     ('f16', 'f8E4M3FN'), ('f32', 'f8E4M3FN')])
def test_packet_bits(tmp_path, src, dst):
    import torch
    import triton

    data = inputs(src)
    x = torch.nn.functional.pad(data, (0, -data.numel() % 256)).cuda()
    dtype = {'f8E4M3FN': torch.uint8, 'f16': torch.int16, 'f32': torch.int32}[dst]
    original = program(src, dst)
    candidate = expand(tmp_path, original)
    assert 'tt.fp_to_fp' not in candidate
    results = []
    for label, text in [('official', original), ('candidate', candidate)]:
        path = tmp_path / f'{label}.ttgir'
        path.write_text(text)
        kernel = triton.compile(str(path))
        out = torch.empty_like(x, dtype=dtype)
        kernel[(x.numel() // 256, 1, 1)](x, out)
        results.append(out.cpu())
    torch.testing.assert_close(*results, rtol=0, atol=0)

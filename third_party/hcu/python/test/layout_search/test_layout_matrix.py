"""Native matrix contracts across scheduling and interface edits."""
import os

import pytest
from test_native_heuristics import MATMUL

pytestmark = pytest.mark.skipif(os.getenv('HCU_LAYOUT_NATIVE_TESTS') != '1', reason='requires HCU bindings')


def chain(reduce):
    text = MATMUL.replace('16384', '2048')
    start = text.index("    %flat = ")
    end = text.index("    tt.store", start)
    merge = """
    %v = "tt.reduce"(%dot) <{axis = 1 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y : f32
      tt.reduce.return %s : f32
    }) : (tensor<128x128xf32>) -> tensor<128xf32>
    %e = tt.expand_dims %v {axis = 1 : i32} : tensor<128xf32> -> tensor<128x1xf32>
    %r = tt.broadcast %e : tensor<128x1xf32> -> tensor<128x128xf32>
    %mid = arith.subf %dot, %r : tensor<128x128xf32>
""" if reduce else ''
    tail = """
    %half = arith.truncf %mid : tensor<128x128xf32> to tensor<128x128xf16>
    %zero = arith.constant dense<0.0> : tensor<128x16xf32>
    %result = tt.dot %half, %lhs, %zero : tensor<128x128xf16> * tensor<128x16xf16> -> tensor<128x16xf32>
    %flat = tt.reshape %result : tensor<128x16xf32> -> tensor<2048xf32>
"""
    return text[:start] + merge + (tail if reduce else tail.replace('%mid', '%dot')) + text[end:]


def mls_operands():
    return """
    %c128 = arith.constant 128 : i32
    %c32 = arith.constant 32 : i32
    %zero = arith.constant 0 : i32
    %s = arith.constant 32 : i64
    %one = arith.constant 1 : i64
    %lhs = tt.matrix_load %a, shape = [%c128, %c32], strides = [%s, %one], tensorShape = [128, 32], indices = [%zero, %zero] : !tt.ptr<f16> -> tensor<128x32xf16>
    %rhs = tt.matrix_load %b, shape = [%c32, %c128], strides = [%one, %s], tensorShape = [32, 128], indices = [%zero, %zero] : !tt.ptr<f16> -> tensor<32x128xf16>
"""


def test_encoded_matrix_load(tmp_path):
    from triton._C.libtriton import hcu, ir, passes
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.compiler import GPUTarget
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    backend.load_dialects(ctx)
    operands = mls_operands()
    operands = operands.replace('128x32xf16>', '128x32xf16, #out>').replace('32x128xf16>', '32x128xf16, #out>')
    text = """
#out = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 64], warpsPerCTA = [4, 1], order = [1, 0]}>
#a = #ttg.dot_op<{opIdx = 0, parent = #out}>
#b = #ttg.dot_op<{opIdx = 1, parent = #out}>
module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                   "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
  tt.func public @mm(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %c: !tt.ptr<f32>) {
""" + operands + """
    %acc = arith.constant dense<0.0> : tensor<128x128xf32, #out>
    %left = ttg.convert_layout %lhs : tensor<128x32xf16, #out> -> tensor<128x32xf16, #a>
    %right = ttg.convert_layout %rhs : tensor<32x128xf16, #out> -> tensor<32x128xf16, #b>
    %dot = tt.dot %left, %right, %acc : tensor<128x32xf16, #a> * tensor<32x128xf16, #b> -> tensor<128x128xf32, #out>
    %p = tt.splat %c : !tt.ptr<f32> -> tensor<128x128x!tt.ptr<f32>, #out>
    tt.store %p, %dot : tensor<128x128x!tt.ptr<f32>, #out>
    tt.return
  }
}
"""
    path = tmp_path / 'mls.ttgir'
    path.write_text(text)
    module = ir.parse_mlir_module(str(path), ctx)
    module.context = ctx
    pm = ir.pass_manager(ctx)
    hcu.passes.ttgpuir.add_accelerate_matmul(pm, 'gfx936', 16, 1, -1)
    passes.common.add_canonicalizer(pm)
    pm.run(module, 'mls_candidate')
    assert module.verify()
    assert 'amd_mfma' in module.str()
    pm = ir.pass_manager(ctx)
    hcu.passes.ttgpuir.add_optimize_dot_operands(pm, 'gfx936')
    hcu.passes.ttgpuir.add_mls_encoding_insertion(pm)
    pm.run(module, 'mls_encoding')
    assert module.verify()
    assert module.str().count('MlsEncoding = #hcug<MlsEncoding') == 2
    assert 'opIdx = 0, mlsTile = [16, 32]' in module.str()
    assert 'opIdx = 1, mlsTile = [32, 16]' in module.str()
    assert 'warpsPerCTA = [2, 2]' in module.str()
    pm = ir.pass_manager(ctx)
    hcu.passes.ttgpuir.add_mls_lowering_pass(pm)
    pm.run(module, 'mls_lowering')
    assert module.verify()
    assert module.str().count('matrix_load_to_local') == 2


@pytest.mark.parametrize('case', ['chain', 'attention', 'interfaces', 'kpack'])
def test_matrix_snapshot_and_suffix(case, tmp_path):
    from triton.backends.hcu.layout_search.compiler import KernelCompiler
    from triton.backends.hcu.layout_search.native import baseline_materialization

    source = tmp_path / (case + '.ttir')
    linked = case in ('chain', 'attention')
    source.write_text(chain(case == 'attention') if linked else MATMUL)
    options = dict(num_warps=4, num_stages=1, matrix_instr_nonkdim=16, kpack=2 if case == 'kpack' else 1)
    compiler = KernelCompiler(source, options)
    interfaces = compiler.scheduled_interfaces if case == 'interfaces' else None
    catalog = interfaces.catalog if interfaces else compiler.catalog
    dots = [op for op in catalog['operations'] if op['name'] == 'tt.dot']
    assert len(dots) == (2 if linked else 1)
    if linked:
        assert dots[0]['results'][0]['matrix_geometry']['warps_per_cta'] == [4, 1]
    from unittest.mock import patch
    from contextlib import nullcontext
    from triton.backends.hcu.layout_search import pipeline
    guard = patch.object(pipeline, 'make_layout_suffix', side_effect=AssertionError("duplicate suffix"))
    with guard if case == 'interfaces' else nullcontext():
        result = compiler.prepare_selected_ir(baseline_materialization(catalog), interfaces=interfaces)
    assert result['certificate']['passed']
    assert 'hcu.layout.frozen' not in result['final_ir']

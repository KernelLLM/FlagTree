"""Carry a payload through the original reduction's index decisions."""
import os

import pytest
from _native_ttir import native, parse_kernel


INDEXED_SUM = """
module {
  tt.func public @select(%src: !tt.ptr<f32>, %dst: !tt.ptr<f32>) {
    %i = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %base = tt.splat %src : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
    %p = tt.addptr %base, %i : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
    %values = tt.load %p : tensor<128x!tt.ptr<f32>>
    %bias = arith.constant dense<0.0> : tensor<128xf32>
    %zero = arith.constant dense<0> : tensor<128xi32>
    %winner = "tt.reduce"(%i) <{axis = 0 : i32}> ({
    ^bb0(%left: i32, %right: i32):
      %use_left = arith.cmpi sgt, %left, %right : i32
      %chosen = arith.select %use_left, %left, %right : i32
      tt.reduce.return %chosen : i32
    }) : (tensor<128xi32>) -> i32
    %broadcast = tt.splat %winner : i32 -> tensor<128xi32>
    %match = arith.cmpi eq, %i, %broadcast : tensor<128xi32>
    %one = arith.select %match, %values, %bias : tensor<128xi1>, tensor<128xf32>
    %result = "tt.reduce"(%one) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (tensor<128xf32>) -> f32
    tt.store %dst, %result : !tt.ptr<f32>
    tt.return
  }
}
"""


@native
@pytest.mark.parametrize('change, replacement, eligible', [
    ('%left, %right : i32', '%right, %left : i32', True),
    ('sgt', 'slt', True),
    ('dense<0.0>', 'dense<1.0>', False),
    ('eq, %i', 'eq, %zero', False),
    ('%left, %right : i32', '%left, %left : i32', False),
    ('arith.addf', 'arith.mulf', False),
])
def test_only_unique_selection_can_transport_a_payload(tmp_path, change, replacement, eligible):
    source = INDEXED_SUM.replace(change, replacement)
    layout, mod, pm = parse_kernel(tmp_path, source)
    layout.add_reduction_payload(pm)
    pm.run(mod, 'reduction_payload')
    assert mod.verify()
    assert mod.str().count('"tt.reduce"') == (1 if eligible else 2)
    if eligible:
        assert '-> (i32, f32)' in mod.str()
        assert 'arith.addf' in mod.str()


@native
@pytest.mark.skipif(os.environ.get('HCU_LAYOUT_GPU_TESTS') != '1', reason='gfx936 numerical check')
def test_indexed_payload_matches_original_sum(tmp_path):
    import torch
    import triton

    layout, mod, pm = parse_kernel(tmp_path, INDEXED_SUM)
    layout.add_reduction_payload(pm)
    pm.run(mod, 'reduction_payload')
    assert mod.str().count('"tt.reduce"') == 1
    kernels = []
    for name, text in [('reference', INDEXED_SUM), ('payload', mod.str())]:
        path = tmp_path / (name + '.ttir')
        path.write_text(text)
        kernels.append(triton.compile(str(path), options={'num_warps': 2}))
    for selected in (-32.5, -0., float('inf'), float('nan')):
        data = torch.arange(128, device='cuda', dtype=torch.float32)
        data[-1] = selected
        outputs = [torch.empty(1, device='cuda') for _ in kernels]
        for kernel, out in zip(kernels, outputs):
            kernel[(1, 1, 1)](data, out)
        assert torch.equal(outputs[0].view(torch.int32), outputs[1].view(torch.int32))

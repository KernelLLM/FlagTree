"""Only reuse exact load expressions across phases with no global writes."""
import os

import pytest
from _native_ttir import native, parse_kernel


HEADER = """
#s = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
#smem = #ttg.shared_memory
module {
  tt.func public @phases(%src: !tt.ptr<i32>, %out: !tt.ptr<i32>, %limit: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c64 = arith.constant 64 : i32
    %all = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %items = ttg.local_alloc : () -> !ttg.memdesc<128xi32, #s, #smem, mutable>
    %row = "tle.local_pointers"(%items, %all) :
        (!ttg.memdesc<128xi32, #s, #smem, mutable>, tensor<128xi32>) -> tensor<128x!tt.ptr<i32, 3>>
"""
BODY = """
    scf.for %iv = %c0 to %c2 step %c1 : i32 {
      %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
      %start = arith.muli %iv, %c64 : i32
      %base = tt.splat %start : i32 -> tensor<64xi32>
      %off = arith.addi %base, %r : tensor<64xi32>
      %ptr = tt.splat %src : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
      %address = tt.addptr %ptr, %off : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
      %stop = tt.splat %limit : i32 -> tensor<64xi32>
      %mask = arith.cmpi slt, %off, %stop : tensor<64xi32>
      %zeros = arith.constant dense<0> : tensor<64xi32>
      %loaded = tt.load %address, %mask, %zeros : tensor<64x!tt.ptr<i32>>
      %dst = "tle.local_pointers"(%items, %off) :
          (!ttg.memdesc<128xi32, #s, #smem, mutable>, tensor<64xi32>) -> tensor<64x!tt.ptr<i32, 3>>
"""
FIRST = BODY + """
      tt.store %dst, %loaded : tensor<64x!tt.ptr<i32, 3>>
    }
"""
SECOND = BODY + """
      %old = tt.load %dst : tensor<64x!tt.ptr<i32, 3>>
      %sum = arith.addi %old, %loaded : tensor<64xi32>
      tt.store %dst, %sum : tensor<64x!tt.ptr<i32, 3>>
    }
"""
FOOTER = """
    %data = tt.load %row : tensor<128x!tt.ptr<i32, 3>>
    %out_p = tt.splat %out : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
    %p = tt.addptr %out_p, %all : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
    tt.store %p, %data : tensor<128x!tt.ptr<i32>>
    tt.return
  }
}
"""


def transform(tmp_path, text):
    layout, module, pm = parse_kernel(tmp_path, text)
    layout.add_repeated_reads(pm, 1)
    pm.run(module, 'repeated_reads')
    assert module.verify()
    return module.str()


@native
@pytest.mark.parametrize('gap,second,eligible', [
    ('', SECOND, True),
    ('    tt.store %out, %c1 : !tt.ptr<i32>\n', SECOND, False),
    ('', SECOND.replace('tt.splat %src', 'tt.splat %out'), False),
    ('', SECOND.replace('cmpi slt', 'cmpi sle'), False),
    ('', SECOND.replace('dense<0>', 'dense<1>'), False),
    ('', SECOND.replace('to %c2 step', 'to %c1 step'), False),
    ('', SECOND.replace('%ptr, %off', '%ptr, %r'), False),
])
def test_loop_input_identity_and_phase_effects(tmp_path, gap, second, eligible):
    text = transform(tmp_path, HEADER + FIRST + gap + second + FOOTER)
    assert text.count('scf.for') == (0 if eligible else 2)
    if eligible:
        assert text.count('tt.load ') == 5
        assert text.count('tt.store ') == 5


@native
@pytest.mark.skipif(os.environ.get('HCU_LAYOUT_GPU_TESTS') != '1', reason='gfx936 numerical check')
def test_shared_state_and_global_read_masks(tmp_path):
    import torch
    import triton
    src = torch.arange(11, 139, dtype=torch.int32, device='cuda')
    program = HEADER + FIRST + SECOND + FOOTER
    for name, code in [('unrolled', transform(tmp_path, program)), ('original', program)]:
        path = tmp_path / (name + '.ttir')
        path.write_text(code)
        kernel = triton.compile(str(path), options={'num_warps': 1})
        for n in (0, 1, 63, 64, 67, 128):
            out = torch.empty_like(src)
            kernel[(1, 1, 1)](src, out, n)
            expected = torch.zeros_like(src)
            expected[:n] = 2 * src[:n]
            assert torch.equal(out, expected)

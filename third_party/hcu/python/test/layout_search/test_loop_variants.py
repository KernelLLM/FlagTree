"""Guard structural alternatives at both TTIR and selected-kernel boundaries."""
import importlib
from types import SimpleNamespace

import pytest
from _native_ttir import native, parse_kernel
from _support import PACKAGE_NAME, load_package

load_package()
facts = importlib.import_module(PACKAGE_NAME + '.launch_facts')


def test_rate_preserves_work_per_iteration(monkeypatch):
    variants = importlib.import_module(PACKAGE_NAME + '.loop_variants')
    native = SimpleNamespace(plan_matrix_feed=lambda *args: 1, group_read_iterations=lambda *args: [],
                             active_program_prefix=lambda *args: [])
    options = SimpleNamespace(num_stages=3, num_warps=1, allow_flush_denorm=False)
    monkeypatch.setattr(variants, '_scheduling_allowed', lambda _: True)
    monkeypatch.setattr(variants.cta_partition, 'propose', lambda *args, **kwargs: {'tiles': 2})
    facts = {'grid': [1, 2, 1]}
    ordinary = set(variants.discover(native, object(), options, facts))
    assert ordinary == {variants.cta_partition.MODE, *variants.FEEDS}
    guarded = set(variants.discover(native, object(), options, dict(facts, preserve_iteration=True)))
    assert guarded == {'matrix-synchronous', 'matrix-single-buffer'}


def test_real_strips_are_disjoint_and_bound_to_unpartitioned_grids():
    cert = {'launch_facts': {'grid': [2, 1, 1]}, 'private_store_spans': [[0, 32], [1, 32]]}
    artifact = SimpleNamespace(certificate=cert)
    spans = facts.private_spans(artifact)

    def view(offset):
        storage = SimpleNamespace(data_ptr=lambda: 1024, nbytes=lambda: 64)
        return SimpleNamespace(untyped_storage=lambda: storage, data_ptr=lambda: 1024 + offset)

    facts.check_private_storage(spans, [view(0), view(32)])
    with pytest.raises(ValueError, match='overlap'):
        facts.check_private_storage(spans, [view(0), view(16)])
    with pytest.raises(ValueError, match='allocation'):
        facts.check_private_storage(spans, [view(0), view(36)])
    cert['layout_partition'] = {'tiles': 2}
    with pytest.raises(ValueError, match='footprint'):
        facts.private_spans(artifact)


@native
@pytest.mark.parametrize('steps,unrolled', [(4, True), (9, False)])
def test_read_stream_keeps_the_partial_final_mask(tmp_path, steps, unrolled):
    layout, module, pm = parse_kernel(tmp_path, """
module {
  tt.func public @stream(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>, %steps: i32, %n: i32) {
    %z = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %step = arith.constant 64 : i32
    %ids = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %zeros = arith.constant dense<0> : tensor<64xi32>
    %ptr = tt.splat %src : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %end = tt.splat %n : i32 -> tensor<64xi32>
    %r = scf.for %i = %z to %steps step %one iter_args(%acc = %zeros) -> (tensor<64xi32>) : i32 {
      %base = arith.muli %i, %step : i32
      %row = tt.splat %base : i32 -> tensor<64xi32>
      %idx = arith.addi %row, %ids : tensor<64xi32>
      %p = tt.addptr %ptr, %idx : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
      %valid = arith.cmpi slt, %idx, %end : tensor<64xi32>
      %v = tt.load %p, %valid, %zeros : tensor<64x!tt.ptr<i32>>
      %sum = arith.addi %acc, %v : tensor<64xi32>
      scf.yield %sum : tensor<64xi32>
    }
    %out = tt.splat %dst : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
    %addr = tt.addptr %out, %ids : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
    tt.store %addr, %r : tensor<64x!tt.ptr<i32>>
    tt.return
  }
}
""")
    layout.add_specialize_launch(pm, [1, 1, 1], [(2, steps), (3, steps * 64 - 1)])
    layout.add_repeated_reads(pm, 1)
    pm.run(module, 'stream')
    assert module.verify()
    text = module.str()
    assert ('scf.for' not in text) == unrolled
    assert text.count('tt.load ') == (steps if unrolled else 1)
    assert 'arith.cmpi' in text


@native
@pytest.mark.parametrize('stride,legal', [(3, False), (4, True), (8, False)])
def test_forward_induction_strip_only_with_unique_owners(tmp_path, stride, legal):
    layout, mod, _ = parse_kernel(tmp_path, """
module {
  tt.func public @strips(%p: !tt.ptr<i32>, %other: !tt.ptr<i32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %width = arith.constant 4 : i32
    %pitch = arith.constant STRIDE : i32
    %pid = tt.get_program_id x : i32
    %offset = arith.muli %pitch, %pid : i32
    %start = tt.addptr %p, %offset : !tt.ptr<i32>, i32
    %sum = scf.for %i = %zero to %width step %one iter_args(%v = %zero) -> (i32) : i32 {
      %addr = tt.addptr %start, %i : !tt.ptr<i32>, i32
      %j = arith.addi %offset, %i : i32
      %dst = tt.addptr %other, %j : !tt.ptr<i32>, i32
      %next = arith.addi %v, %j : i32
      tt.store %addr, %next : !tt.ptr<i32>
      tt.store %dst, %i : !tt.ptr<i32>
      scf.yield %next : i32
    }
    scf.for %i = %zero to %width step %one : i32 {
      %idx = arith.addi %i, %offset : i32
      %ptr = tt.addptr %p, %idx : !tt.ptr<i32>, i32
      %value = tt.load %ptr : !tt.ptr<i32>
      %out = arith.subi %sum, %value : i32
      tt.store %ptr, %out : !tt.ptr<i32>
    }
    tt.return
  }
}
""".replace('STRIDE', str(stride)))
    before = mod.str()
    assert not layout.forward_private_stores(mod, 1 << 30, False)
    spans = layout.forward_private_stores(mod, 8, False)
    assert bool(spans) == legal and mod.str() == before
    assert layout.forward_private_stores(mod, 8, True) == spans and mod.verify()
    if legal:
        assert sorted(spans) == [(0, 128), (1, 128)]
        assert 'tt.load' not in mod.str() and mod.str().count('tt.store') == 8
    else:
        assert mod.str() == before


@native
@pytest.mark.parametrize('count,step,legal', [(4, 16, True), (3, 16, False), (4, 32, False)])
def test_schedule_and_pairing_preserve_shared_range(tmp_path, count, step, legal):
    layout, module, _ = parse_kernel(tmp_path, """
module {
  tt.func public @paired(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %m: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %n = arith.constant COUNT : i32
    %inc = arith.constant dense<STEP> : tensor<16x16xi32>
    %zero = arith.constant dense<0.0> : tensor<16x16xf32>
    %k = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %limit = tt.splat %m : i32 -> tensor<16xi32>
    %live = arith.cmpi slt, %k, %limit : tensor<16xi32>
    %rows = tt.expand_dims %live {axis = 1 : i32} : tensor<16xi1> -> tensor<16x1xi1>
    %mask = tt.broadcast %rows : tensor<16x1xi1> -> tensor<16x16xi1>
    %x = tt.expand_dims %k {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %y = tt.expand_dims %k {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %dx = tt.broadcast %x : tensor<1x16xi32> -> tensor<16x16xi32>
    %dy = tt.broadcast %y : tensor<16x1xi32> -> tensor<16x16xi32>
    %a0 = tt.splat %a : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
    %b0 = tt.splat %b : !tt.ptr<bf16> -> tensor<16x16x!tt.ptr<bf16>>
    %pa = tt.addptr %a0, %dx : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xi32>
    %pb = tt.addptr %b0, %dy : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xi32>
    %r:3 = scf.for %i = %c0 to %n step %c1 iter_args(%p = %pa, %q = %pb, %acc = %zero)
        -> (tensor<16x16x!tt.ptr<bf16>>, tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xf32>) : i32 {
      %u = tt.load %p, %mask : tensor<16x16x!tt.ptr<bf16>>
      %v = tt.load %q : tensor<16x16x!tt.ptr<bf16>>
      %sum = tt.dot %u, %v, %acc : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
      %s = tt.addptr %p, %inc : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xi32>
      %t = tt.addptr %q, %inc : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xi32>
      scf.yield %s, %t, %sum : tensor<16x16x!tt.ptr<bf16>>, tensor<16x16x!tt.ptr<bf16>>, tensor<16x16xf32>
    }
    tt.return
  }
}
""".replace('COUNT', str(count)).replace('STEP', str(step)))
    before = module.str()
    assert layout.plan_matrix_feed(module, 3, 0, False) == 1
    assert bool(layout.plan_matrix_feed(module, 3, 0, True)) == legal
    assert module.str() == before
    assert bool(layout.plan_matrix_feed(module, 3, 1, True)) == legal
    if legal:
        text = module.str()
        assert 'tensor<16x32xbf16> * tensor<32x16xbf16>' in text and 'dense<32>' in text
        assert 'tensor<16xi1>' in text and 'tt.num_stages = 1' in text
    else:
        assert module.str() == before
        assert layout.plan_matrix_feed(module, 3, 2, False) == 1
    assert not layout.plan_matrix_feed(module, 3, 1, False)
    assert module.verify()


@native
@pytest.mark.parametrize('mask', ['%pred', '%uniform'])
def test_matrix_publication_after_register_only_view(tmp_path, mask):
    layout, module, _ = parse_kernel(tmp_path, """
#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [1, 2], instrShape = [16, 16, 16], isTransposed = false, mmacLayout = 1}>
#a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
#b = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>
module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 2 : i32, "ttg.threads-per-warp" = 64 : i32,
                   "ttg.num-ctas" = 1 : i32, "hcu.layout.candidate"} {
  tt.func public @write(%a: tensor<16x16xbf16, #a>, %b: tensor<16x32xbf16, #b>,
                        %p: tensor<16x32x!tt.ptr<f32>, #mma>, %pred: tensor<16x32xi1, #mma>, %flag: i1) {
    %z = arith.constant dense<0.0> : tensor<16x32xf32, #mma>
    %c = tt.dot %a, %b, %z : tensor<16x16xbf16, #a> * tensor<16x32xbf16, #b> -> tensor<16x32xf32, #mma>
    %val = ttg.convert_layout %c : tensor<16x32xf32, #mma> -> tensor<16x32xf32, #mma>
    %uniform = tt.splat %flag : i1 -> tensor<16x32xi1, #mma>
    tt.store %p, %val, MASK : tensor<16x32x!tt.ptr<f32>, #mma>
    tt.return
  }
}
""".replace('MASK', mask))
    assert module.verify()
    if mask == '%pred':
        with pytest.raises(ValueError, match='wave-cooperative MMAC'):
            layout.finish_candidate(module)
    else:
        layout.finish_candidate(module)

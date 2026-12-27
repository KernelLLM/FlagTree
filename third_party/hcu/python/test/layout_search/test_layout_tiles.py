"""Independent matrix projections and masked tile boundaries."""
import importlib
import json
import os
from types import SimpleNamespace

import pytest
from _support import PACKAGE_NAME, load_package
from _native_ttir import native, parse_kernel

load_package()
contracts = importlib.import_module(PACKAGE_NAME + '.contracts')
tiles = importlib.import_module(PACKAGE_NAME + '.cta_partition')


def test_partition_rebuilds_packets_and_boundaries_only_within_enabled_rules():
    candidates = importlib.import_module(PACKAGE_NAME + '.candidates')
    active = ('wave', 'memory', 'matrix', 'handoff', 'collective', 'shared')
    assert candidates._snapshot_rules(active, False, tiles.MODE) == ('memory', 'matrix', 'handoff')
    assert candidates._snapshot_rules(('matrix',), False, tiles.MODE) == ('matrix',)
    assert candidates._snapshot_rules(active, False, 'matrix-kpack') == ('matrix',)


def test_partition_validates_extent_and_real_allocation_overlap():
    proof = dict(grid_axis=2, tiles=4, logical_grid=[8, 1, 1], waves=1,
                 read_arguments=[0], write_arguments=[1])
    facts = {'grid': [8, 1, 1], 'distinct_arguments': [1]}
    artifact = SimpleNamespace(certificate={'layout_partition': proof, 'launch_facts': facts},
                               metadata={'num_warps': 1, 'layout_partition': proof})
    assert tiles.validated(artifact, (8, 1, 1)) == proof
    assert tiles.physical_grid(proof, (8,)) == (8, 1, 4)
    with pytest.raises(contracts.ContractError):
        tiles.physical_grid(proof, (7, 1, 1))
    with pytest.raises(contracts.ContractError):
        tiles.validated(artifact, (8, 1, 4))

    def tensor(ptr):
        storage = SimpleNamespace(data_ptr=lambda: ptr, nbytes=lambda: 64)
        return SimpleNamespace(untyped_storage=lambda: storage)

    tiles.check_storage(proof, [tensor(1024), tensor(1088)])
    with pytest.raises(contracts.ContractError):
        tiles.check_storage(proof, [tensor(1024), tensor(1080)])


PROJECTION = """
module {
  tt.func public @projection(%in: !tt.ptr<bf16>, %out: !tt.ptr<f32>) {
    %x = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %y = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %a = tt.expand_dims %x {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %b = tt.expand_dims %y {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
    %step = arith.constant dense<64> : tensor<16x1xi32>
    %offset = arith.muli %a, %step : tensor<16x1xi32>
    %r = tt.broadcast %offset : tensor<16x1xi32> -> tensor<16x64xi32>
    %c = tt.broadcast %b : tensor<1x64xi32> -> tensor<16x64xi32>
    %i = arith.addi %r, %c : tensor<16x64xi32>
    %p = tt.splat %in : !tt.ptr<bf16> -> tensor<16x64x!tt.ptr<bf16>>
    %q = tt.addptr %p, %i : tensor<16x64x!tt.ptr<bf16>>, tensor<16x64xi32>
    %v = tt.load %q : tensor<16x64x!tt.ptr<bf16>>
    %lhs = arith.constant dense<1.0> : tensor<16x16xbf16>
    %zero = arith.constant dense<0.0> : tensor<16x64xf32>
    %z = tt.dot %lhs, %v, %zero : tensor<16x16xbf16> * tensor<16x64xbf16> -> tensor<16x64xf32>
    %o = tt.splat %out : !tt.ptr<f32> -> tensor<16x64x!tt.ptr<f32>>
    %s = tt.addptr %o, %i : tensor<16x64x!tt.ptr<f32>>, tensor<16x64xi32>
    tt.store %s, %z : tensor<16x64x!tt.ptr<f32>>
    tt.return
  }
}
"""


@native
def test_partition_proof_preserves_k_and_is_not_an_in_place_write(tmp_path):
    for source, disjoint, valid in [(PROJECTION, [1], True), (PROJECTION, [0], False),
                                    (PROJECTION.replace('dense<64>', 'dense<32>'), [1], False)]:
        layout, module, _ = parse_kernel(tmp_path, source)
        initial = module.str()
        preview = json.loads(layout.partition_cta(module, 2, 8, 0, disjoint, 1, False))
        assert module.str() == initial
        assert bool(preview) == valid
        assert json.loads(layout.partition_cta(module, 2, 8, 0, disjoint, 1, True)) == preview
        if valid:
            assert preview['output_axis'] == 1 and preview['tiles'] == 4
            assert preview['waves'] == 1 and preview['read_arguments'] == [0]
            assert 'tt.get_program_id z' in module.str()
            assert 'tensor<16x16xbf16> * tensor<16x16xbf16>' in module.str()
            assert module.verify()
        else:
            assert module.str() == initial


@native
@pytest.mark.parametrize('bounded_read', [True, False])
def test_square_tile_keeps_the_unsliced_use_of_a_shared_range(tmp_path, bounded_read):
    layout, mod, pm = parse_kernel(tmp_path, """
    module {
      tt.func public @square(%x: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
        %i = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
        %x0 = tt.expand_dims %i {axis = 1 : i32} : tensor<64xi32> -> tensor<64x1xi32>
        %x1 = tt.expand_dims %i {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
        %step = arith.constant dense<64> : tensor<64x1xi32>
        %n = arith.constant dense<11> : tensor<1x64xi32>
        %b = arith.muli %x0, %step : tensor<64x1xi32>
        %row = tt.broadcast %b : tensor<64x1xi32> -> tensor<64x64xi32>
        %col = tt.broadcast %x1 : tensor<1x64xi32> -> tensor<64x64xi32>
        %valid = arith.cmpi slt, %x1, %n : tensor<1x64xi32>
        %mask = tt.broadcast %valid : tensor<1x64xi1> -> tensor<64x64xi1>
        %offset = arith.addi %row, %col : tensor<64x64xi32>
        %p = tt.splat %x : !tt.ptr<i32> -> tensor<64x64x!tt.ptr<i32>>
        %src = tt.addptr %p, %offset : tensor<64x64x!tt.ptr<i32>>, tensor<64x64xi32>
        %v = tt.load %src@mask@ : tensor<64x64x!tt.ptr<i32>>
        %q = tt.splat %out : !tt.ptr<i32> -> tensor<64x64x!tt.ptr<i32>>
        %dst = tt.addptr %q, %offset : tensor<64x64x!tt.ptr<i32>>, tensor<64x64xi32>
        tt.store %dst, %v, %mask : tensor<64x64x!tt.ptr<i32>>
        tt.return
      }
    }
    """.replace('@mask@', ', %mask' if bounded_read else ''))
    layout.add_active_tile(pm, 0)
    pm.run(mod, 'active_tile')
    assert mod.verify()
    text = mod.str()
    width = 16 if bounded_read else 64
    assert f'tensor<64x{width}x!tt.ptr<i32>>' in text
    assert 'tensor<64x1xi32>' in text and f'tensor<1x{width}xi32>' in text
    assert text.count('tt.make_range') == (2 if bounded_read else 1)

@native
@pytest.mark.parametrize('waves, factor', [(1, 4), (2, 2), (4, 0)])
def test_partition_chooses_one_granularity_per_wave_count(tmp_path, waves, factor):
    expr = """    %test = arith.constant true
    %chosen = scf.if %test -> (tensor<16x64xf32>) {
      scf.yield %z : tensor<16x64xf32>
    } else {
      scf.yield %zero : tensor<16x64xf32>
    }
    tt.store %s, %chosen"""
    text = PROJECTION.replace('    tt.store %s, %z', expr)
    text = text.replace('arith.addi %r, %c :', 'arith.addi %r, %c {tt.divisibility = dense<64> : tensor<2xi32>} :')
    layout, mod, _ = parse_kernel(tmp_path, text)
    proof = json.loads(layout.partition_cta(mod, 2, 8, 0, [1], waves, True))
    assert proof.get('tiles', 0) == factor
    assert mod.verify()
    if factor:
        assert f'-> (tensor<16x{64 // factor}xf32>)' in mod.str()
        assert 'tt.divisibility' not in mod.str()


def test_masked_matrix_publication_keeps_store_ownership_separate():
    probes = importlib.import_module(PACKAGE_NAME + '.matrix_probes')
    fragment = ('#ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], '
                'instrShape = [16, 16, 16], isTransposed = false, mmacLayout = 1}>')
    blocked = ('#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [16, 4], '
               'warpsPerCTA = [2, 2], order = [1, 0]}>')
    value = dict(tensor=True, shape=(32, 32), encoding=blocked)
    store = dict(id='write', name='tt.store', operands=[{}, value, {}],
                 semantic_roles={'store-value': [{'side': 'operand', 'index': 1}]})
    others = [dict(store, id='regular', operands=[{}, value]),
              dict(store, id='scratch', operands=[{'pointer_address_space': 3}, value, {}]),
              dict(store, id='buffer', name='hcug.buffer_store')]
    catalog = dict(source_ownership=dict(matrix_roots=['producer']), operations=[store, *others])
    requests = tuple(probes.masked_publications(catalog))
    assert requests == (('write', 'operand', 1, blocked),)
    spec = dict(operations=[dict(id='write', operands=[fragment] * 3)])
    assert probes.publication_repairs(spec, requests) == requests
    spec['operations'][0]['operands'] = [blocked] * 3
    assert probes.publication_repairs(spec, requests) == ()


@native
@pytest.mark.parametrize('stride,eligible', [(1024, True), (1025, False)])
def test_distributed_loop_outputs_require_invariant_column_residues(tmp_path, stride, eligible):
    source = PROJECTION.replace('%out: !tt.ptr<f32>', '%out: !tt.ptr<f32>, %state: !tt.ptr<f32>')
    source = source.replace('    tt.return', f'''
    %zero_i = arith.constant 0 : i32
    %count = arith.constant 3 : i32
    %one = arith.constant 1 : i32
    %next = arith.constant {stride} : i32
    scf.for %iv = %zero_i to %count step %one : i32 {{
      %inc = arith.muli %iv, %next : i32
      %start = tt.addptr %state, %inc : !tt.ptr<f32>, i32
      %base = tt.splat %start : !tt.ptr<f32> -> tensor<16x64x!tt.ptr<f32>>
      %addr = tt.addptr %base, %i : tensor<16x64x!tt.ptr<f32>>, tensor<16x64xi32>
      tt.store %addr, %z : tensor<16x64x!tt.ptr<f32>>
      scf.yield
    }}
    tt.return''')
    layout, mod, _ = parse_kernel(tmp_path, source)
    proof = json.loads(layout.partition_cta(mod, 2, 8, 0, [1, 2], 1, True))
    assert bool(proof) == eligible
    if eligible:
        assert proof['tiles'] == 4
        assert set(proof['write_arguments']) == {1, 2}
        assert mod.verify()


def test_distinct_handles_must_also_have_disjoint_addresses():
    def allocation(address):
        return SimpleNamespace(untyped_storage=lambda: SimpleNamespace(data_ptr=lambda: address, nbytes=lambda: 64))

    proof = dict(read_arguments=[0], write_arguments=[1, 2])
    tiles.check_storage(proof, list(map(allocation, (1024, 2048, 2112))))
    with pytest.raises(contracts.ContractError):
        tiles.check_storage(proof, list(map(allocation, (1024, 2048, 2100))))


@native
def test_partition_can_compare_one_wave_to_two_when_axis_is_limited(tmp_path):
    for waves in (1, 2):
        layout, mod, _ = parse_kernel(tmp_path, PROJECTION)
        proof = json.loads(layout.partition_cta(mod, 2, 2, 0, [1], waves, True))
        assert proof['waves'] == waves and proof['tiles'] == 2
        assert mod.verify()
        assert '-> tensor<16x32xf32>' in mod.str()


@native
@pytest.mark.parametrize('stride,valid', [(128, True), (96, False)])
def test_indirect_row_must_preserve_column_residue(tmp_path, stride, valid):
    code = PROJECTION.replace('    %offset = arith.muli %a, %step', '''    %low = arith.constant dense<7> : tensor<16x1xi32>
    %row = arith.xori %a, %low : tensor<16x1xi32>
    %offset = arith.muli %row, %step''').replace('dense<64>', f'dense<{stride}>')
    layout, mod, _ = parse_kernel(tmp_path, code)
    proof = json.loads(layout.partition_cta(mod, 2, 4, 0, [1], 1, True))
    assert bool(proof) == valid
    assert mod.verify()


@native
@pytest.mark.parametrize('join', [False, True])
def test_early_exit_is_allowed_only_without_transferred_block_values(tmp_path, join):
    branch = """    %id = tt.get_program_id x : i32
    %zero32 = arith.constant 0 : i32
    %stop = arith.cmpi eq, %id, %zero32 : i32
    cf.cond_br %stop, ^skip, ^body
  ^skip:
    tt.return
  ^body:
    %x = tt.make_range"""
    if join:
        branch = branch.replace('^skip, ^body', '^skip, ^body(%id : i32)').replace('^body:', '^body(%pass: i32):')
    layout, mod, _ = parse_kernel(tmp_path, PROJECTION.replace('    %x = tt.make_range', branch))
    proof = json.loads(layout.partition_cta(mod, 2, 4, 0, [1], 1, True))
    assert bool(proof) != join
    assert mod.verify()


@native
@pytest.mark.parametrize('bound,valid', [(47, True), (48, True), (49, False)])
def test_masked_tail_can_cross_the_public_stride_only_if_inactive(tmp_path, bound, valid):
    text = PROJECTION.replace('dense<64>', 'dense<48>').replace('    tt.store %s, %z :', f"""
    %limit = arith.constant dense<{bound}> : tensor<64xi32>
    %ok = arith.cmpi slt, %y, %limit : tensor<64xi32>
    %row = tt.expand_dims %ok {{axis = 0 : i32}} : tensor<64xi1> -> tensor<1x64xi1>
    %mask = tt.broadcast %row : tensor<1x64xi1> -> tensor<16x64xi1>
    tt.store %s, %z, %mask :""")
    layout, mod, _ = parse_kernel(tmp_path, text)
    proof = json.loads(layout.partition_cta(mod, 2, 4, 0, [1], 1, True))
    assert bool(proof) == valid
    assert mod.verify()
    if valid:
        assert 'arith.cmpi slt' in mod.str()
        assert 'tensor<16x16xi1>' in mod.str()


@native
@pytest.mark.skipif(os.environ.get('HCU_LAYOUT_GPU_TESTS') != '1', reason='gfx936 numerical check')
def test_projected_stores_leave_unwritten_columns_intact(tmp_path):
    import torch
    import triton

    # One dense and one padded output share the contraction. The last
    # physical tile has no active columns for the second output.
    text = PROJECTION.replace('%out: !tt.ptr<f32>', '%out: !tt.ptr<f32>, %other: !tt.ptr<f32>')
    text = text.replace('    %x = tt.make_range', """
    %pid = tt.get_program_id x : i32
    %skip = arith.constant 0 : i32
    %done = arith.cmpi eq, %pid, %skip : i32
    cf.cond_br %done, ^exit, ^body
  ^exit:
    tt.return
  ^body:
    %x = tt.make_range""")
    text = text.replace('    tt.return\n  }', """
    %width = arith.constant dense<48> : tensor<16x1xi32>
    %base = arith.muli %a, %width : tensor<16x1xi32>
    %line = tt.broadcast %base : tensor<16x1xi32> -> tensor<16x64xi32>
    %off = arith.addi %line, %c : tensor<16x64xi32>
    %ref = tt.splat %other : !tt.ptr<f32> -> tensor<16x64x!tt.ptr<f32>>
    %dst = tt.addptr %ref, %off : tensor<16x64x!tt.ptr<f32>>, tensor<16x64xi32>
    %limit = arith.constant dense<47> : tensor<16x64xi32>
    %on = arith.cmpi slt, %c, %limit : tensor<16x64xi32>
    tt.store %dst, %z, %on : tensor<16x64x!tt.ptr<f32>>
    tt.return
  }""")
    layout, module, _ = parse_kernel(tmp_path, text)
    proof = json.loads(layout.partition_cta(module, 2, 4, 0, [1, 2], 1, True))
    assert proof['tiles'] == 4 and module.verify()
    src = (torch.arange(1024, device='cuda') % 23).reshape(16, 64).bfloat16()
    expected = src.float().sum(dim=0).expand(16, 64)
    for code, count in [(text, 1), (module.str(), proof['tiles'])]:
        path = tmp_path / f'projection_{count}.ttir'
        path.write_text(code)
        kernel = triton.compile(str(path), options={'num_warps': 1})
        dense = torch.full_like(src, -1, dtype=torch.float32)
        partial = torch.full((16, 48), -1., device='cuda')
        kernel[(2, 1, count)](src, dense, partial)
        assert torch.equal(dense, expected)
        assert torch.equal(partial[:, :47], expected[:, :47])
        assert torch.all(partial[:, 47] == -1)

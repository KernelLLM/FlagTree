"""Guarded scalar specialization and its native compiler cache boundary."""
import importlib
import os
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from _support import PACKAGE_NAME, load_package
from _native_ttir import native, parse_kernel

load_package()
contracts = importlib.import_module(PACKAGE_NAME + '.contracts')
launch = importlib.import_module(PACKAGE_NAME + '.launch_facts')
worker = importlib.import_module(PACKAGE_NAME + '.candidate_worker')


def invocation(controls, grid, name):
    args = tuple(contracts.ArgumentBinding(i, scalar=c.name) for i, c in enumerate(controls))
    return contracts.KernelCall(name, 'kernel', (), grid, 'exported grid', arguments=args)


def control(name, value, origin=contracts.ControlOrigin.COMPILE_CONSTANT):
    return contracts.ControlBinding(name, value, origin, 'test binding')


def test_only_shared_integer_facts_survive_repeated_calls():
    one = (control('a', -8), control('x', 14), control('float', 5.), control('flag', True))
    two = (control('b', -8), control('y', 32), control('huge', 2**63), control('int', 1))
    calls = invocation(one, (4, 8, 1), 'first'), invocation(two, (4, 16, 1), 'second')
    graph = contracts.OperatorGraph('test', calls, (), ('first', 'second'), (), one + two)
    sources = {c.id: SimpleNamespace(id='same', stage='ttir') for c in calls}
    result = launch.common_launch_facts(graph, sources)
    assert result == {'same': {'grid': [4, 0, 1], 'integers': [[0, -8]]}}
    artifact = SimpleNamespace(certificate={'launch_facts': result['same']})
    controls = {c.name: c for c in graph.controls}
    for c in calls:
        launch.check_launch_facts(artifact, c, controls)
    with pytest.raises(contracts.ContractError):
        launch.check_launch_facts(artifact, invocation(one, (5, 8, 1), 'first'), controls)
    with pytest.raises(contracts.ContractError):
        launch.check_launch_facts(artifact, calls[1], dict(controls, b=control('b', -9)))


def test_never_derive_facts_from_prefix_or_encoded_ttgir():
    for origin, stage in [(contracts.ControlOrigin.COMMON_PREFIX, 'ttir'),
                          (contracts.ControlOrigin.METADATA, 'ttgir')]:
        controls = (control('x', 16, origin),)
        call = invocation(controls, (8, 1, 1), 'one')
        graph = contracts.OperatorGraph('test', (call,), (), ('one',), (), controls)
        assert launch.common_launch_facts(graph, {'one': SimpleNamespace(id='k', stage=stage)}) == {}


def test_worker_cache_and_shared_prefix_observe_identical_assumptions():
    session = worker.CompilerSession()
    base = dict(source='test', source_sha256='digest', options={}, launch_facts={'grid': [5, 1, 1], 'integers': []})
    with patch.object(worker, 'make_compiler', side_effect=lambda req, **kw: SimpleNamespace(**kw)):
        first = session.compiler(base)
        other = session.compiler(dict(base, launch_facts={'grid': [3, 1, 1], 'integers': []}))
        assert first is not other
        assert session.compiler(dict(base, structural_mode='scalar-views')).prefix is first
        assert session.compiler(base) is first
        assert session.compiler(base, original=True) is session.compiler(
            dict(base, launch_facts=None), original=True)


@native
@pytest.mark.parametrize('extent,divisor,fold', [(8, 8, True), (9, 8, False), (0, 8, False), (8, -1, False)])
def test_program_id_range_and_abi(tmp_path, extent, divisor, fold):
    layout, mod, pm = parse_kernel(tmp_path, """
    module {
      tt.func public @tile(%out: !tt.ptr<i32>, %d: i32) {
        %x = tt.get_program_id x : i32
        %y = tt.get_program_id y : i32
        %num = tt.get_num_programs y : i32
        %q = arith.divsi %x, %d : i32
        %r = arith.remsi %x, %d : i32
        %v = arith.addi %q, %r : i32
        %t = arith.addi %y, %num : i32
        %s = arith.addi %v, %t : i32
        tt.store %out, %s : !tt.ptr<i32>
        tt.return
      }
    }
    """)
    layout.add_specialize_launch(pm, [extent, 1, 1], [(1, divisor)])
    pm.run(mod, 'specialize_launch')
    text = mod.str()
    assert 'tt.get_program_id y' not in text and 'tt.get_num_programs' not in text
    assert ('arith.divsi' not in text and 'arith.divui' not in text) == fold
    assert ('arith.remsi' not in text and 'arith.remui' not in text) == fold
    if extent == 9 and divisor == 8:
        assert 'arith.divui' in text and 'arith.remui' in text
    if not extent or divisor < 0:
        assert 'arith.divsi' in text and 'arith.remsi' in text
    assert 'arith.constant ' + str(divisor) + ' : i32' in text
    assert [a['type'] for a in json.loads(layout.arguments(mod))] == ['!tt.ptr<i32>', 'i32']


@native
@pytest.mark.parametrize('load,store,width', [(5, 5, 8), (7, 10, 16), (64, 3, 64), (9, 64, 64)])
def test_all_access_masks_must_protect_the_removed_suffix(tmp_path, load, store, width):
    layout, mod, pm = parse_kernel(tmp_path, f"""
    module {{
      tt.func public @tile(%base: !tt.ptr<i32>, %out: !tt.ptr<i32>) {{
        %x = tt.make_range {{start = 0 : i32, end = 64 : i32}} : tensor<64xi32>
        %a = arith.constant dense<{load}> : tensor<64xi32>
        %b = arith.constant dense<{store}> : tensor<64xi32>
        %zero = arith.constant dense<0> : tensor<64xi32>
        %i = tt.splat %base : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
        %p = tt.addptr %i, %x : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
        %m = arith.cmpi slt, %x, %a : tensor<64xi32>
        %v = tt.load %p, %m, %zero : tensor<64x!tt.ptr<i32>>
        %j = tt.splat %out : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
        %q = tt.addptr %j, %x : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
        %n = arith.cmpi ult, %x, %b : tensor<64xi32>
        tt.store %q, %v, %n : tensor<64x!tt.ptr<i32>>
        tt.return
      }}
    }}
    """)
    layout.add_active_tile(pm, 0)
    pm.run(mod, 'active_tile')
    text = mod.str()
    assert f'end = {width} : i32' in text
    assert f'tensor<{width}x!tt.ptr<i32>>' in text
    assert f'tensor<{width}xi32>' in text
    assert ('tensor<64x' in text) == (width == 64)


@native
@pytest.mark.parametrize('extent,threshold,truth', [
    (8, 256, True), (8, 0, False), (9, 256, None), (0, 256, None), (8, 255, None)])
def test_mask_folding_requires_a_proof_for_every_pid_and_coordinate(tmp_path, extent, threshold, truth):
    layout, mod, pm = parse_kernel(tmp_path, """
    module {
      tt.func public @guard(%out: !tt.ptr<i32>, %n: i32) {
        %x = tt.get_program_id x : i32
        %c = arith.constant 32 : i32
        %k = arith.muli %x, %c : i32
        %base = tt.splat %k : i32 -> tensor<32xi32>
        %limit = tt.splat %n : i32 -> tensor<32xi32>
        %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %i = arith.addi %base, %r : tensor<32xi32>
        %on = arith.cmpi slt, %i, %limit : tensor<32xi32>
        %a = tt.splat %out : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
        %p = tt.addptr %a, %i : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
        tt.store %p, %i, %on : tensor<32x!tt.ptr<i32>>
        tt.return
      }
    }
    """)
    layout.add_specialize_launch(pm, [extent, 1, 1], [(1, threshold)])
    pm.run(mod, 'specialize_launch')
    text = mod.str()
    if truth is None:
        assert 'arith.cmpi' in text
    else:
        assert 'arith.cmpi' not in text
        assert f'dense<{str(truth).lower()}>' in text


@native
def test_pointer_reinterpretation_preserves_storage_owner(tmp_path):
    layout, mod, _ = parse_kernel(tmp_path, """
    module {
      tt.func public @view(%index: !tt.ptr<i32>, %storage: !tt.ptr<i8>) {
        %off = tt.load %index : !tt.ptr<i32>
        %p = tt.addptr %storage, %off : !tt.ptr<i8>, i32
        %dst = tt.bitcast %p : !tt.ptr<i8> -> !tt.ptr<i32>
        tt.store %dst, %off : !tt.ptr<i32>
        tt.return
      }
    }
    """)
    assert list(layout.written_arguments(mod)) == [1]


@native
def test_pointer_reconstruction_is_not_a_storage_proof(tmp_path):
    layout, mod, _ = parse_kernel(tmp_path, """
    module {
      tt.func public @address(%source: i64, %val: i32) {
        %p = tt.int_to_ptr %source : i64 -> !tt.ptr<i32>
        tt.store %p, %val : !tt.ptr<i32>
        tt.return
      }
    }
    """)
    with pytest.raises(ValueError, match='destination'):
        layout.written_arguments(mod)


@native
def test_local_scratch_writes_and_atomics_are_not_public_destinations(tmp_path):
    layout, mod, _ = parse_kernel(tmp_path, """
    #s = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}>
    #smem = #ttg.shared_memory
    module {
      tt.func public @ticket(%src: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
        %zero = arith.constant 0 : i32
        %value = tt.load %src : !tt.ptr<i32>
        %table = ttg.local_alloc : () -> !ttg.memdesc<1xi32, #s, #smem, mutable>
        %addr = "tle.local_pointers"(%table, %zero) :
            (!ttg.memdesc<1xi32, #s, #smem, mutable>, i32) -> !tt.ptr<i32, 3>
        tt.store %addr, %zero : !tt.ptr<i32, 3>
        %old = tt.atomic_rmw add, relaxed, cta, %addr, %value :
            (!tt.ptr<i32, 3>, i32) -> i32
        tt.store %out, %old : !tt.ptr<i32>
        tt.return
      }
    }
    """)
    assert list(layout.written_arguments(mod)) == [1]


@native
@pytest.mark.parametrize('extent,scale,expected', [
    (8, 268435456, 32), (9, 268435456, 64), (0, 268435456, 64),
    (9, -268435456, 32), (10, -268435456, 64),
])
def test_signed_gep_boundary_and_independent_wide_user(tmp_path, extent, scale, expected):
    layout, mod, pm = parse_kernel(tmp_path, """
    module {
      tt.func public @guard(%out: !tt.ptr<i64>, %stride: i64) {
        %id = tt.get_program_id x : i32
        %wide = arith.extsi %id : i32 to i64
        %base = arith.muli %wide, %stride : i64
        %p = tt.addptr %out, %base : !tt.ptr<i64>, i64
        tt.store %p, %base : !tt.ptr<i64>
        tt.return
      }
    }
    """)
    layout.add_specialize_launch(pm, [extent, 1, 1], [(1, scale)])
    pm.run(mod, 'specialize_launch')
    assert mod.verify()
    text = mod.str()
    assert f': !tt.ptr<i64>, i{expected}' in text
    assert 'arith.muli' in text and 'tt.store' in text
    assert [a['type'] for a in json.loads(layout.arguments(mod))] == ['!tt.ptr<i64>', 'i64']


@native
def test_vector_offsets_share_narrowed_nonnegative_division(tmp_path):
    layout, mod, pm = parse_kernel(tmp_path, """
    module {
      tt.func public @columns(%out: !tt.ptr<i32>) {
        %id = tt.get_program_id x : i32
        %i = arith.extsi %id : i32 to i64
        %k = arith.constant 5 : i64
        %row = arith.divsi %i, %k : i64
        %stride = arith.constant 64 : i64
        %base = arith.muli %row, %stride : i64
        %start = tt.splat %base : i64 -> tensor<64xi64>
        %col = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
        %c = arith.extsi %col : tensor<64xi32> to tensor<64xi64>
        %ix = arith.addi %start, %c : tensor<64xi64>
        %a = tt.splat %out : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
        %p = tt.addptr %a, %ix : tensor<64x!tt.ptr<i32>>, tensor<64xi64>
        tt.store %p, %col : tensor<64x!tt.ptr<i32>>
        tt.return
      }
    }
    """)
    layout.add_specialize_launch(pm, [8192, 1, 1], [])
    pm.run(mod, 'specialize_launch')
    assert mod.verify()
    text = mod.str()
    assert ': tensor<64x!tt.ptr<i32>>, tensor<64xi32>' in text
    assert text.count('arith.divui') == 1


def address_table(stride, divisor):
    return f"""
    module {{
      tt.func public @columns(%out: !tt.ptr<i64>) {{
        %id = tt.get_program_id x : i32
        %i = arith.extsi %id : i32 to i64
        %stride = arith.constant {stride} : i64
        %base = arith.muli %i, %stride : i64
        %start = tt.splat %base : i64 -> tensor<64xi64>
        %col = tt.make_range {{start = 0 : i32, end = 64 : i32}} : tensor<64xi32>
        %c = arith.extsi %col : tensor<64xi32> to tensor<64xi64>
        %ix = arith.addi %start, %c : tensor<64xi64>
        %d = arith.constant dense<{divisor}> : tensor<64xi64>
        %q = arith.divsi %ix, %d : tensor<64xi64>
        %r = arith.remsi %ix, %d : tensor<64xi64>
        %value = arith.addi %q, %r : tensor<64xi64>
        %extent = arith.constant dense<4096> : tensor<64xi64>
        %offset = arith.remsi %ix, %extent : tensor<64xi64>
        %a = tt.splat %out : !tt.ptr<i64> -> tensor<64x!tt.ptr<i64>>
        %p = tt.addptr %a, %offset : tensor<64x!tt.ptr<i64>>, tensor<64xi64>
        tt.store %p, %value : tensor<64x!tt.ptr<i64>>
        tt.return
      }}
    }}
    """


def optimized_addresses(path, stride, divisor, grid):
    layout, module, pm = parse_kernel(path, address_table(stride, divisor))
    layout.add_specialize_launch(pm, [grid, 1, 1], [])
    pm.run(module, 'specialize_launch')
    assert module.verify()
    return module.str()


@native
@pytest.mark.parametrize('stride,divisor,uniform', [
    (64, 320, True), (128, 64, True), (80, 320, False),
    (64, 80, False), (-64, 320, False), (64, 32, False)])
def test_tile_division_requires_one_quotient_and_keeps_proved_modulo_fold(tmp_path, stride, divisor, uniform):
    text = optimized_addresses(tmp_path, stride, divisor, 32)
    division = next(line for line in text.splitlines() if 'arith.div' in line)
    assert ('tensor<' not in division) == uniform
    if stride > 0:
        assert ': tensor<64x!tt.ptr<i64>>, tensor<64xi32>' in text
        assert all('tensor<64xi32>' not in line for line in text.splitlines() if 'arith.rem' in line)


@native
def test_unknown_launch_does_not_hoist_a_maybe_wrapped_quotient(tmp_path):
    text = optimized_addresses(tmp_path, 64, 320, 0)
    assert 'arith.divsi' in text and ': tensor<64x!tt.ptr<i64>>, tensor<64xi64>' in text


@native
@pytest.mark.skipif(os.environ.get('HCU_LAYOUT_GPU_TESTS') != '1', reason='gfx936 numerical check')
def test_quotient_and_remainder_device_values(tmp_path):
    import torch
    import triton

    for width in (64, 80, 320):
        path = tmp_path / f'tile_{width}.ttir'
        path.write_text(optimized_addresses(tmp_path, 64, width, 32))
        kernel = triton.compile(str(path), options={'num_warps': 1})
        out = torch.empty(2048, dtype=torch.int64, device='cuda')
        kernel[(32, 1, 1)](out)
        index = torch.arange(2048, dtype=torch.int64, device='cuda')
        assert torch.equal(out, index // width + index % width)


@native
@pytest.mark.parametrize('at_end', [True, False])
@pytest.mark.parametrize('swap', [True, False])
def test_loop_pointer_owner_requires_same_field_on_the_backedge(tmp_path, at_end, swap):
    source = """
    module {
      tt.func public @advance(%a: !tt.ptr<i32>, %b: !tt.ptr<i32>) {
        %start = arith.constant 0 : i32
        %step = arith.constant 1 : i32
        %end = arith.constant 2 : i32
        %p:2 = scf.for %i = %start to %end step %step
            iter_args(%x = %a, %y = %b) -> (!tt.ptr<i32>, !tt.ptr<i32>) : i32 {
          %u = tt.addptr %x, %step : !tt.ptr<i32>, i32
          %v = tt.addptr %y, %step : !tt.ptr<i32>, i32
          @body@
          scf.yield @pair@ : !tt.ptr<i32>, !tt.ptr<i32>
        }
        @after@
        tt.return
      }
    }
    """
    source = source.replace('@pair@', '%v, %u' if swap else '%u, %v')
    source = source.replace('@body@', '' if at_end else 'tt.store %u, %i : !tt.ptr<i32>')
    source = source.replace('@after@', 'tt.store %p#0, %end : !tt.ptr<i32>' if at_end else '')
    layout, mod, _ = parse_kernel(tmp_path, source)
    assert mod.verify()
    if swap:
        with pytest.raises(ValueError, match='destination'):
            layout.written_arguments(mod)
    else:
        assert list(layout.written_arguments(mod)) == [0]


def test_direct_launch_checks_folded_integer_slots_before_dispatch():
    facts = {'grid': [16, 0, 1], 'integers': [[1, 32], [2, 1]]}
    assert launch.native_grid(facts, (16, 4)) == (16, 4, 1)
    assert launch.native_grid(facts, [16]) == (16, 1, 1)
    for grid in [(), (15, 4), (16, 4, 2), (16, 4, 1, 1)]:
        with pytest.raises(contracts.ContractError):
            launch.native_grid(facts, grid)
    launch.check_native_integers(facts['integers'], (None, 32, 1))
    for args in [(None, 32), (None, 33, 1), (None, 32, True), (None, 32., 1)]:
        with pytest.raises(contracts.ContractError):
            launch.check_native_integers(facts['integers'], args)


@native
@pytest.mark.parametrize('origin,end,limit,complete', [
    (0, 4096, 4096, True), (0, 4095, 4095, False), (7, 391, 391, True),
    (7, 392, 392, False), (7, 391, 390, False), (7, 8, 135, True)])
def test_launch_proves_the_last_reachable_tile(tmp_path, origin, end, limit, complete):
    layout, mod, pm = parse_kernel(tmp_path, f"""
    module {{
      tt.func public @tiles(%out: !tt.ptr<i32>) {{
        %start = arith.constant {origin} : i32
        %end = arith.constant {end} : i32
        %step = arith.constant 128 : i32
        %limit = arith.constant dense<{limit}> : tensor<128xi32>
        %lane = tt.make_range {{start = 0 : i32, end = 128 : i32}} : tensor<128xi32>
        %a = tt.splat %out : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
        scf.for %iv = %start to %end step %step : i32 {{
          %base = tt.splat %iv : i32 -> tensor<128xi32>
          %offset = arith.addi %base, %lane : tensor<128xi32>
          %mask = arith.cmpi slt, %offset, %limit : tensor<128xi32>
          %p = tt.addptr %a, %offset : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
          tt.store %p, %offset, %mask : tensor<128x!tt.ptr<i32>>
        }}
        tt.return
      }}
    }}
    """)
    layout.add_specialize_launch(pm, [1, 1, 1], [])
    pm.run(mod, 'specialize_launch')
    assert mod.verify()
    assert ('arith.cmpi' not in mod.str()) == complete

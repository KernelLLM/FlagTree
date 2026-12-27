"""Structural launch contracts and conservative boundaries. No device work."""

from dataclasses import replace
from importlib import import_module
from math import prod
from types import SimpleNamespace

import pytest

from _native_ttir import native, parse_kernel
from _support import PACKAGE_NAME, load_package

load_package()
grid = import_module(PACKAGE_NAME + '.cta_partition')
contracts = import_module(PACKAGE_NAME + '.contracts')
probes = import_module(PACKAGE_NAME + '.matrix_probes')
trials = import_module(PACKAGE_NAME + '.stream_trials')
geometry = import_module(PACKAGE_NAME + '.trial_geometry')
frontier = import_module(PACKAGE_NAME + '.trial_frontier')


def artifact(proof, *, preserve=False):
    facts = dict(grid=proof['logical_grid'], distinct_arguments=[1], preserve_iteration=preserve)
    return SimpleNamespace(
        certificate=dict(layout_partition=proof, launch_facts=facts), metadata=dict(layout_partition=proof, num_warps=1)
    )


def group(**changes):
    return dict(
        dict(
            grid_axis=0,
            programs_per_cta=4,
            mapping='serial',
            logical_grid=[128, 1, 1],
            waves=1,
            read_arguments=[0],
            write_arguments=[1],
        ),
        **changes,
    )


@pytest.mark.parametrize(
    'extra',
    [
        dict(programs_per_cta=3),
        dict(programs_per_cta=0),
        dict(programs_per_cta=True),
        dict(logical_grid=[126, 1, 1]),
        dict(tiles=2),
        dict(active_extent=2),
        dict(grid_axis=3),
        dict(waves=2),
        dict(write_arguments=[0]),
        dict(write_arguments=[-1]),
        dict(read_arguments=[]),
        dict(read_arguments=[1]),
        dict(branched=True, mapping='rows'),
        dict(branched=True, mapping='paired'),
        dict(mapping='unknown'),
        dict(mapping='dense', shared_reads=3),
    ],
)
def test_reject_partial_groups_or_changed_bindings(extra):
    with pytest.raises(contracts.ContractError):
        grid.validated(artifact(group(**extra)), None)


def test_same_grid_on_model_and_checked_launch():
    proof = group()
    fields = {grid.AXIS: 0, grid.LOGICAL: 128, grid.PHYSICAL: 32}
    module = SimpleNamespace(get_int_attr=fields.get)
    supplied = artifact(proof)
    assert grid.validated(supplied, (128, 1, 1), module=module) == proof
    assert grid.physical_grid(proof, (128,)) == (32, 1, 1)
    assert grid.mapping(proof) == dict(axis=0, logical_extent=128, physical_extent=32)
    assert proof['logical_grid'] == [128, 1, 1]
    with pytest.raises(contracts.ContractError):
        grid.physical_grid(proof, (32,))
    with pytest.raises(contracts.ContractError):
        grid.validated(artifact(proof, preserve=True), None)
    fields[grid.TILES] = 4
    with pytest.raises(contracts.ContractError):
        grid.validated(supplied, None, module=module)
    del fields[grid.TILES]
    fields[grid.PHYSICAL] = 31
    with pytest.raises(contracts.ContractError):
        grid.validated(supplied, None, module=module)
    supplied.metadata['layout_partition'] = group(programs_per_cta=8)
    with pytest.raises(contracts.ContractError):
        grid.validated(supplied, None)


def test_inactive_prefix_has_no_extra_storage_requirement():
    proof = dict(
        grid_axis=0,
        logical_grid=[676, 1, 2],
        active_extent=104,
        waves=1,
        read_arguments=[],
        write_arguments=[],
        kind=grid.ACTIVE,
    )
    assert grid.validated(artifact(proof), (676, 1, 2)) == proof
    assert grid.mapping(proof) == dict(axis=0, logical_extent=676, physical_extent=104)
    for n in [0, -1, True, 676, 677]:
        with pytest.raises(contracts.ContractError):
            grid.validated(artifact(dict(proof, active_extent=n)), None)


def test_dot_packet_must_fit_the_real_k_of_every_contraction():
    def dot(k):
        return dict(
            name='tt.dot',
            operands=[dict(shape=(16, k), instruction_operand=dict(k_width=4))],
            results=[dict(matrix_geometry=dict(instruction_shape=(16, 16, 16)))],
        )

    catalog = dict(wave_size=64, operations=[dot(32), dot(64)])
    assert probes.can_change_kpack(catalog, 1)
    catalog['operations'].append(dot(16))
    assert not probes.can_change_kpack(catalog, 1)
    assert probes.can_change_kpack(catalog, 2)
    assert not probes.can_change_kpack(dict(operations=[dot(8)]), 2)
    assert not probes.can_change_kpack(dict(operations=[dot(48)]), 1)


def test_control_cover_counts_payload_movement_and_preserves_alternatives():
    def layout(n):
        return '#ttg.blocked<{sizePerThread = [%d], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>' % n

    def endpoint(role, grain):
        site = geometry.Site(role, (512,), 16, 0, 8, False, layout(4), (), False, contiguous=512)
        return geometry.Binding(site, layout(grain))

    def edit(grain, cut=True, baseline=False):
        moves = ((1, 2, 'lane', 8192),) if cut else ()
        g = geometry.Geometry((endpoint('load-value', grain), endpoint('store-value', 4)), (), (), (), boundaries=moves)
        return frontier.Edit(1, False, 'identity', g, 'memory', 64, 'test', baseline=baseline)

    edits = dict(
        control=edit(4, False, True),
        narrower=edit(2),
        wider=edit(8),
        coherent=edit(2, False),
        alternative=replace(edit(2), rule='natural'),
    )
    result = list(trials.control_trials(edits, edits, lambda: None))
    assert result == [('region:uniform-stream', {'control'}, {'narrower'})]
    del edits['control']
    assert not list(trials.control_trials(edits, edits, lambda: None))


REDUCE = """
module {
  tt.func public @row(%x: !tt.ptr<f16>, %out: !tt.ptr<f32>) {
    %scale = arith.constant 64 : i32
    %p = tt.get_program_id x : i32
    %i = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %o = arith.muli %p, %scale : i32
    %base = tt.addptr %x, %o : !tt.ptr<f16>, i32
    %ptr = tt.splat %base : !tt.ptr<f16> -> tensor<64x!tt.ptr<f16>>
    %src = tt.addptr %ptr, %i : tensor<64x!tt.ptr<f16>>, tensor<64xi32>
    %v = tt.load %src : tensor<64x!tt.ptr<f16>>
    %w = arith.extf %v : tensor<64xf16> to tensor<64xf32>
    %r = "tt.reduce"(%w) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %sum = arith.addf %a, %b : f32
      tt.reduce.return %sum : f32
    }) : (tensor<64xf32>) -> f32
    %dst = tt.addptr %out, %p : !tt.ptr<f32>, i32
    tt.store %dst, %r : !tt.ptr<f32>
    tt.return
  }
}
"""


@native
@pytest.mark.parametrize('kind', ['rows', 'serial', 'paired'])
def test_native_group_preserves_reduction_scope_and_probe_is_read_only(tmp_path, kind):
    layout, mod, _ = parse_kernel(tmp_path, REDUCE)
    before = mod.str()
    assert layout.group_programs(mod, 0, 128, 4, [1], kind, False) != '{}'
    assert layout.group_programs(mod, 0, 127, 4, [1], kind, True) == '{}'
    assert layout.group_programs(mod, 0, 128, 4, [0], kind, True) == '{}'
    assert mod.str() == before
    assert layout.group_programs(mod, 0, 128, 4, [1], kind, True) != '{}'
    assert mod.verify()
    after = mod.str()
    assert after.count('tt.get_program_id') == 1
    if kind == 'rows':
        assert 'tensor<4x64xf32>' in after and 'axis = 1 : i32' in after
        assert 'tensor<4x!tt.ptr<f32>>' in after
    else:
        assert 'scf.for' in after and 'axis = 0 : i32' in after
        assert after.count('tt.store') == (2 if kind == 'paired' else 1)


@native
@pytest.mark.parametrize('any_write', [False, True])
def test_trim_requires_all_stores_to_be_masked_for_the_whole_suffix(tmp_path, any_write):
    text = """
module {
  tt.func public @tail(%ptr: !tt.ptr<i32>) {
    %scale = arith.constant 16 : i32
    %p = tt.get_program_id x : i32
    %base = arith.muli %p, %scale : i32
    %i = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %v = tt.splat %base : i32 -> tensor<16xi32>
    %pos = arith.addi %v, %i : tensor<16xi32>
    %pitch = arith.constant dense<4> : tensor<16xi32>
    %height = arith.constant dense<26> : tensor<16xi32>
    %limit = arith.constant dense<16> : tensor<16xi32>
    %q = arith.divsi %pos, %pitch : tensor<16xi32>
    %batch = arith.divsi %q, %height : tensor<16xi32>
    %mask = arith.cmpi slt, %batch, %limit : tensor<16xi32>
    %out = tt.splat %ptr : !tt.ptr<i32> -> tensor<16x!tt.ptr<i32>>
    %dst = tt.addptr %out, %pos : tensor<16x!tt.ptr<i32>>, tensor<16xi32>
    tt.store %dst, %pos, %mask : tensor<16x!tt.ptr<i32>>
    tt.return
  }
}
"""
    if any_write:
        text = text.replace('    tt.return', '    tt.store %dst, %pos : tensor<16x!tt.ptr<i32>>\n    tt.return')
    layout, mod, _ = parse_kernel(tmp_path, text)
    before = mod.str()
    expected = [] if any_write else [0, 104]
    assert layout.active_program_prefix(mod, [676, 1, 2], False) == expected
    assert not layout.active_program_prefix(mod, [104, 1, 2], False)
    assert not layout.active_program_prefix(mod, [0, 1, 2], False)
    assert mod.str() == before
    assert layout.active_program_prefix(mod, [676, 1, 2], True) == expected
    assert mod.verify()


@native
@pytest.mark.parametrize('pitch,allowed', [(64, True), (32, False), (0, False)])
def test_iteration_tiles_prove_whole_store_footprint(tmp_path, pitch, allowed):
    text = """
module {
  tt.func public @tiles(%src: !tt.ptr<f32>, %out: !tt.ptr<f32>, %count: i32) {
    %worker = tt.get_program_id y : i32
    %step = arith.constant 1 : i32
    %pitch = arith.constant STRIDE : i32
    %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
    %ptr = tt.splat %src : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
    %addr = tt.addptr %ptr, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
    %value = tt.load %addr : tensor<64x!tt.ptr<f32>>
    scf.for %i = %worker to %count step %step : i32 {
      %start = arith.muli %i, %pitch : i32
      %dest = tt.addptr %out, %start : !tt.ptr<f32>, i32
      %row = tt.splat %dest : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>>
      %p = tt.addptr %row, %r : tensor<64x!tt.ptr<f32>>, tensor<64xi32>
      tt.store %p, %value : tensor<64x!tt.ptr<f32>>
    }
    tt.return
  }
}
""".replace('STRIDE', str(pitch))
    layout, mod, _ = parse_kernel(tmp_path, text)
    before = mod.str()
    assert (layout.partition_work(mod, 2, 4, [1], 1, False) != '{}') == allowed
    assert mod.str() == before
    assert (layout.partition_work(mod, 2, 4, [1], 1, True) != '{}') == allowed
    assert mod.verify()
    if allowed:
        assert 'tt.get_program_id z' in mod.str()
        assert 'arith.trunci' in mod.str()
    else:
        assert mod.str() == before


def test_grid_actions_require_active_wave_rule_and_valid_extent():
    variants = import_module(PACKAGE_NAME + '.loop_variants')
    modes = ('grid-transpose', 'grid-rotate', 'program-rows-4', 'work-tiles-4', 'read-group-2')
    assert list(variants.select(modes, ('wave',), 4, 4, False)) == list(modes[:-1])
    assert list(variants.select(modes, ('wave',), 1, 4, False)) == list(modes[2:4])
    assert list(variants.select(modes, ('memory',), 2, 4, False)) == ['read-group-2']
    assert not list(variants.select(modes, ('matrix',), 4, 4, False))
    assert not list(variants.select(modes, (), 4, 4, False))


@native
@pytest.mark.parametrize('rotate', [False, True])
def test_program_order_keeps_both_program_coordinates(tmp_path, rotate):
    text = REDUCE.replace(
        '%o = arith.muli %p, %scale : i32',
        """%y = tt.get_program_id y : i32
    %width = arith.constant 16 : i32
    %basey = arith.muli %y, %width : i32
    %pid = arith.addi %basey, %p : i32
    %o = arith.muli %pid, %scale : i32""",
    ).replace('tt.addptr %out, %p :', 'tt.addptr %out, %pid :')
    layout, mod, _ = parse_kernel(tmp_path, text)
    before = mod.str()
    assert not layout.remap_programs(mod, [16, 3, 1], 1, 2, rotate, True)
    assert not layout.remap_programs(mod, [1 << 24, 1024, 1], 0, 1, rotate, True)
    assert layout.remap_programs(mod, [16, 3, 1], 0, 1, rotate, False)
    assert mod.str() == before
    assert layout.remap_programs(mod, [16, 3, 1], 0, 1, rotate, True)
    assert mod.verify()
    changed = mod.str()
    assert changed.count('tt.get_program_id') == 2
    assert 'arith.remui' in changed
    assert ('arith.divui' in changed) != rotate


@pytest.mark.parametrize('shape,waves', [((64, 64), 8), ((2, 256), 2), ((256,), 2)])
def test_program_packet_choices_preserve_whole_owners(shape, waves):
    packets = import_module(PACKAGE_NAME + '.program_packets')
    owners = tuple(packets._owners(shape, 16, 8, waves, 64))
    assert owners and len(set(owners)) == len(owners)
    for spec in owners:
        assert spec.size_per_thread[-1] in (2, 4, 8)
        assert prod(spec.threads_per_warp) == 64
        assert prod(spec.warps_per_cta) == waves
        for n, s, t, w in zip(shape, spec.size_per_thread, spec.threads_per_warp, spec.warps_per_cta):
            assert n % (s * t * w) == 0
    assert not list(packets._owners(shape, 16, 1, waves, 64))


def test_full_tile_overcoverage_does_not_count_twice_as_much_useful_work():
    def layout(n):
        return '#ttg.blocked<{sizePerThread = [%d], threadsPerWarp = [64], warpsPerCTA = [2], order = [0]}>' % n

    def port(role, grain):
        site = geometry.Site(role, (512,), 16, 0, 8, False, layout(4), (), False, contiguous=512)
        return geometry.Binding(site, layout(grain))

    control = geometry.Geometry((port('load-value', 4), port('store-value', 4)), (), (), ())
    repeated = geometry.Geometry(
        (port('load-value', 8), port('store-value', 4)), (), (), (512,), boundaries=((1, 2, 'wave', 8192),)
    )
    base = frontier.Edit(2, False, 'identity', control, 'planning', 64, 'base', baseline=True)
    candidate = frontier.Edit(2, False, 'identity', repeated, 'memory', 64, 'candidate')
    assert trials._uniform_control(base)
    assert trials._adds_exchange(base, candidate)
    assert not trials._adds_exchange(base, replace(candidate, geometry=replace(repeated, boundaries=())))


def test_lane_order_is_fixed_only_along_the_actual_reduction():
    sums = import_module(PACKAGE_NAME + '.reduction_order')
    enc = import_module(PACKAGE_NAME + '.layout_encodings')
    layout = enc.BlockedSpec((1, 8), (4, 16), (1, 1), (1, 0))
    reference = enc.blocked_encoding(layout)

    def preserves(**kw):
        proposed = enc.blocked_encoding(replace(layout, **kw))
        return sums.same_row_fold((32, 128), 1, reference, proposed)

    assert preserves(size_per_thread=(4, 8))
    assert not preserves(size_per_thread=(2, 4))
    assert not preserves(size_per_thread=(16, 8))
    assert not preserves(order=(0, 1))
    assert not preserves(threads_per_warp=(2, 32))
    assert not sums.same_row_fold((32, 256), 1, reference, reference)


def test_vector_product_keeps_both_the_reference_and_full_packet_topologies():
    def make(waves):
        encoded = (
            '#ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [2, 32], '
            'warpsPerCTA = [%d, 1], order = [1, 0]}>' % waves
        )

        def bind(shape, role, bits):
            site = geometry.Site(role, shape, bits, len(shape) - 1, 8, False, encoded, (), False, contiguous=shape[-1])
            return geometry.Binding(site, encoded)

        memory = (bind((16, 128), 'load-value', 16), bind((128,), 'load-value', 16))
        reduction = bind((16, 128), 'reduce-input', 32)
        g = geometry.Geometry(memory, (reduction,), (), ())
        return frontier.Edit(waves, False, 'identity', g, 'collective', 64, 'stable', original_waves=2)

    assert trials._vector_product_pressure(make(1))
    assert not trials._vector_product_pressure(make(2))
    assert not trials._vector_product_pressure(make(4))
    assert trials._vector_product_pressure(make(8))
    sample = make(1)
    g = replace(sample.geometry, memory=sample.geometry.memory[:1])
    assert not trials._vector_product_pressure(replace(sample, geometry=g))


def test_program_rows_do_not_split_a_reduction_between_waves():
    packets = import_module(PACKAGE_NAME + '.program_packets')
    owners = tuple(packets._owners((64, 64), 16, 8, 4, 64, reduce_rows=True))
    assert owners
    assert all(layout.warps_per_cta == (4, 1) for layout in owners)
    assert any(layout.size_per_thread[0] > 1 for layout in owners)


def test_program_order_pairs_exclude_unit_axes_and_bound_the_search():
    loops = import_module(PACKAGE_NAME + '.loop_variants')

    def pairs(grid):
        facts = dict(grid=grid)
        native = SimpleNamespace(remap_programs=lambda *args: True)
        return {
            (v['fast'], v['slow'], v['rotate'])
            for order in loops.ORDERS.values()
            if (v := loops._order(native, None, facts, order, False))
        }

    assert not pairs([16, 1, 1])
    assert pairs([32, 1, 2]) == {(0, 2, False), (0, 2, True)}
    assert pairs([4, 96, 16]) == {(0, 1, False), (0, 1, True)}


def test_cross_wave_statistic_requires_the_shared_state_and_reduction_width():
    def view(role, shape, argument):
        s = geometry.Site(role, shape, 16, len(shape) - 1, 8, False, '', (), False, argument=argument)
        return geometry.Binding(s, '')

    def statistic(width=64, output=0, original=1):
        ports = (view('load-value', (32, 64), 0), view('store-value', (32, 64), output))
        folds = (view('reduce-input', (32, 64), None), view('reduce-input', (width,), None))
        g = geometry.Geometry(ports, folds, (), ())
        edit = frontier.Edit(4, False, 'identity', g, 'collective', 64, 'any', original_waves=original)
        return trials._shared_statistics(edit)

    assert statistic()
    assert not statistic(width=32)
    assert not statistic(output=1)
    assert not statistic(original=4)


def test_a_pinned_group_needs_a_verified_layout_and_matching_launch():
    g = geometry.Geometry((), (), (), ())
    change = frontier.Edit(1, False, 'chains', g, 'collective', 64, 'control')
    edits = {f't{i}': replace(change, order=str(i)) for i in range(6)}
    edits['packed'] = replace(change, mode=grid.BRANCH_PAIR)

    def run(verified=True, waves=1, proof=True):
        variants = [
            SimpleNamespace(
                plan=SimpleNamespace(id=k), native_verification=dict(final_layout_verified=(verified or k != 'packed'))
            )
            for k in edits
        ]
        proofs = {(grid.BRANCH_PAIR, waves): dict(programs_per_cta=2)} if proof else {}
        return trials.dispatch_controls(variants, edits, lambda: None, proofs)

    assert not run(verified=False)
    assert not run(proof=False)
    assert not run(waves=2)
    omitted = run()
    assert 'packed' not in omitted and 0 < len(omitted) < 6
    assert set(omitted.values()) == {'region:ungrouped-control'}


@native
@pytest.mark.parametrize('form,count', [('serial', 4), ('paired', 2)])
def test_multiblock_groups_route_every_exit_to_the_next_program(tmp_path, form, count):
    body = REDUCE.replace(
        '    %o = arith.muli',
        """    %flag = arith.cmpi slt, %p, %scale : i32
    cf.cond_br %flag, ^work, ^skip
  ^skip:
    tt.return
  ^work:
    %o = arith.muli""",
    )
    layout, mod, _ = parse_kernel(tmp_path, body)
    assert layout.group_programs(mod, 0, 128, count, [1], form, True) != '{}'
    assert mod.verify()
    text = mod.str()
    assert text.count('tt.get_program_id') == 1
    assert text.count('tt.store') == (1 if form == 'serial' else 2)
    assert text.count('tt.return') == (1 if form == 'serial' else 2)
    assert text.count('cf.cond_br') == 2


@native
@pytest.mark.parametrize('cross', [True, False])
def test_only_independent_index_reads_may_cross_a_store(tmp_path, cross):
    target = '%x : !tt.ptr<f16>' if cross else '%dst : !tt.ptr<f32>'
    source = REDUCE.replace('    tt.return', '    %late = tt.load ' + target + '\n    tt.return')
    layout, mod, _ = parse_kernel(tmp_path, source)
    original = mod.str()
    assert not layout.early_read_packets(mod, [], False)
    assert bool(layout.early_read_packets(mod, [1], False)) == cross
    assert mod.str() == original
    if cross:
        assert layout.early_read_packets(mod, [1], True) == [[0], [1]]
        assert mod.verify()
        assert mod.str().rfind('tt.load ') < mod.str().find('tt.reduce"')


@native
def test_single_index_is_broadcast_once_before_its_users(tmp_path):
    layout, mod, _ = parse_kernel(
        tmp_path,
        """
    module {
      tt.func public @stream(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
        %base = tt.splat %x : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
        %v = tt.load %base : tensor<64x!tt.ptr<i32>>
        %z = arith.constant 0 : i32
        tt.store %out, %z : !tt.ptr<i32>
        %addr = tt.splat %y : !tt.ptr<i32> -> tensor<1x!tt.ptr<i32>>
        %id = tt.load %addr : tensor<1x!tt.ptr<i32>>
        tt.return
      }
    }
    """,
    )
    assert not layout.schedule_index_packets(mod, [], True, False)
    assert layout.schedule_index_packets(mod, [2], True, True) == [[1], [2]]
    assert mod.verify()
    assert any(' = tt.load ' in line and ': !tt.ptr<i32>' in line for line in mod.str().splitlines())
    assert mod.str().rfind('tt.load ') < mod.str().index('tt.store ')


def test_index_read_reordering_requires_distinct_live_output_ports():
    launch = import_module(PACKAGE_NAME + '.launch_facts')
    cert = dict(index_packets=dict(read_arguments=[0], write_arguments=[1]), launch_facts=dict(distinct_arguments=[1]))
    artifact = SimpleNamespace(certificate=cert)
    assert launch.index_packets(artifact) == cert['index_packets']
    cert['launch_facts']['distinct_arguments'] = [0]
    with pytest.raises(contracts.ContractError):
        launch.index_packets(artifact)


@native
@pytest.mark.parametrize('kind,stores', [('dense', 2), ('segments', 3)])
def test_dense_tail_requires_one_common_exact_mask(tmp_path, kind, stores):
    body = """
    module {
      tt.func public @tile(%in: !tt.ptr<i32>, %out: !tt.ptr<i32>) {
        %y = tt.get_program_id y : i32
        %stride = arith.constant 64 : i32
        %stride_v = arith.muli %y, %stride : i32
        %base = tt.splat %stride_v : i32 -> tensor<64xi32>
        %i = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
        %pos = arith.addi %base, %i : tensor<64xi32>
        %n = arith.constant dense<160> : tensor<64xi32>
        %mask = arith.cmpi slt, %pos, %n : tensor<64xi32>
        %ptr = tt.splat %out : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>>
        %dst = tt.addptr %ptr, %pos : tensor<64x!tt.ptr<i32>>, tensor<64xi32>
        %x = tt.load %in : !tt.ptr<i32>
        %v = tt.splat %x : i32 -> tensor<64xi32>
        tt.store %dst, %v, %mask : tensor<64x!tt.ptr<i32>>
        tt.return
      }
    }
    """
    layout, mod, _ = parse_kernel(tmp_path, body)
    assert layout.group_programs(mod, 1, 3, 3, [1], kind, True) != '{}'
    assert mod.verify()
    after = mod.str()
    assert after.count('tt.store') == stores
    assert 'tensor<32x!tt.ptr<i32>>' in after
    assert after.count('tt.load') == 1
    for text in (body.replace('dense<160>', 'dense<161>'), body.replace(', %v, %mask :', ', %v :')):
        _, unsupported, _ = parse_kernel(tmp_path, text)
        assert layout.group_programs(unsupported, 1, 3, 3, [1], kind, False) == '{}'


@native
@pytest.mark.parametrize('displacement,legal', [(32, True), (48, True), (17, False), (64, False), (80, False)])
def test_two_outputs_in_one_allocation_must_fit_inside_each_row(tmp_path, displacement, legal):
    source = """
    module {
      tt.func public @fields(%x: !tt.ptr<i32>, %y: !tt.ptr<i32>) {
        %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
        %m = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
        %n = tt.expand_dims %r {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
        %width = arith.constant dense<80> : tensor<32x1xi32>
        %row = arith.muli %m, %width : tensor<32x1xi32>
        %gap = arith.constant dense<DELTA> : tensor<1x32xi32>
        %shift = arith.addi %n, %gap : tensor<1x32xi32>
        %rows = tt.broadcast %row : tensor<32x1xi32> -> tensor<32x32xi32>
        %left = tt.broadcast %n : tensor<1x32xi32> -> tensor<32x32xi32>
        %right = tt.broadcast %shift : tensor<1x32xi32> -> tensor<32x32xi32>
        %dst = tt.splat %y : !tt.ptr<i32> -> tensor<32x32x!tt.ptr<i32>>
        %base = tt.addptr %dst, %rows : tensor<32x32x!tt.ptr<i32>>, tensor<32x32xi32>
        %a = tt.addptr %base, %left : tensor<32x32x!tt.ptr<i32>>, tensor<32x32xi32>
        %b = tt.addptr %base, %right : tensor<32x32x!tt.ptr<i32>>, tensor<32x32xi32>
        %src = tt.splat %x : !tt.ptr<i32> -> tensor<32x32x!tt.ptr<i32>>
        %i = arith.addi %rows, %left : tensor<32x32xi32>
        %p = tt.addptr %src, %i : tensor<32x32x!tt.ptr<i32>>, tensor<32x32xi32>
        %v = tt.load %p : tensor<32x32x!tt.ptr<i32>>
        tt.store %a, %v : tensor<32x32x!tt.ptr<i32>>
        tt.store %b, %v : tensor<32x32x!tt.ptr<i32>>
        tt.return
      }
    }
    """.replace('DELTA', str(displacement))
    layout, mod, _ = parse_kernel(tmp_path, source)
    before = mod.str()
    assert (layout.partition_work(mod, 2, 4, [1], 1, False) != '{}') == legal
    assert mod.str() == before
    assert (layout.partition_work(mod, 2, 4, [1], 1, True) != '{}') == legal
    assert mod.verify()
    if legal:
        assert mod.str().count('tt.store ') == 2
        assert 'tensor<8x32x!tt.ptr<i32>>' in mod.str()


def test_packet_depth_keeps_unequal_inputs_and_partial_tail():
    def depth(lanes, *, mixed=False):
        def bind(role, extent):
            s = geometry.Site(role, (extent,), 16, 0, 8, False, '', (), False, contiguous=extent)
            return geometry.Binding(s, '')

        memory = (bind('load-value', lanes), bind('store-value', lanes // 2 if mixed else lanes))
        geo = geometry.Geometry(memory, (), (), ())
        return trials._pointwise_depth(frontier.Edit(2, False, 'identity', geo, 'memory', 64, 'any'))

    assert depth(2048) == 2
    assert depth(4096) == 4
    assert depth(1536) is None
    assert depth(4096, mixed=True) is None


def test_early_rotation_needs_a_crossed_store_and_both_grammar_rules():
    variants = import_module(PACKAGE_NAME + '.loop_variants')
    mode = variants.EARLY_ROTATE
    facts = dict(distinct_arguments=[1], grid=[4, 16, 2])
    native = SimpleNamespace(early_read_packets=lambda *args: [[], []], remap_programs=lambda *args: True)
    assert not variants._indices(native, None, facts, mode, False)
    native.early_read_packets = lambda *args: [[0], [1]]
    assert variants._indices(native, None, facts, mode, False)['program_order'] == dict(fast=0, slow=1, rotate=True)
    assert not variants._indices(native, None, dict(facts, preserve_iteration=True), mode, False)
    for rules in [('wave',), ('memory',)]:
        assert not list(variants.select((mode,), rules, 1, 1, False))
    assert list(variants.select((mode,), ('wave', 'memory'), 1, 1, False)) == [mode]
    assert not list(variants.select((mode,), ('wave', 'memory'), 2, 1, False))


def test_a_narrow_panel_survives_when_it_saves_a_layout_exchange():
    def owner(grain):
        return (
            '#ttg.blocked<{sizePerThread = [1, %d], threadsPerWarp = [4, 16], '
            'warpsPerCTA = [1, 1], order = [1, 0]}>' % grain
        )

    def edit(grain, bits):
        def port(role, encoding):
            site = geometry.Site(role, (16, 128), 16, 1, 8, False, owner(8), (), False, contiguous=128)
            return geometry.Binding(site, encoding)

        loads = (port('load-value', owner(grain)),)
        folds = (port('reduce-input', owner(8)),)
        geo = geometry.Geometry(loads, folds, (), (), boundaries=((0, 1, 'lane', bits),))
        return frontier.Edit(1, False, 'identity', geo, 'memory', 64, 'any')

    edits = dict(wide=edit(8, 1024), useful=edit(4, 0), costly=edit(4, 2048))
    reasons = {}
    trials._panel_controls(edits, edits, reasons)
    assert reasons == {'costly': 'region:reduction-packets'}
    reasons = {'wide': 'already-covered'}
    trials._panel_controls(edits, edits, reasons)
    assert reasons == {'wide': 'already-covered'}

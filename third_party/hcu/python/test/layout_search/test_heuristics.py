import importlib
import pytest
from types import SimpleNamespace

from _support import PACKAGE_NAME, load_package

load_package()
h = importlib.import_module(PACKAGE_NAME + '.heuristics')
p = importlib.import_module(PACKAGE_NAME + '.propagation')
discovery = importlib.import_module(PACKAGE_NAME + '.candidate_discovery')
op_deps = importlib.import_module(PACKAGE_NAME + '.operator_dependencies')
candidates = importlib.import_module(PACKAGE_NAME + '.candidates')
contracts = importlib.import_module(PACKAGE_NAME + '.contracts')

BLOCKED = '#ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>'
OTHER = BLOCKED.replace('sizePerThread = [1, 2]', 'sizePerThread = [1, 1]')
MMA = '#ttg.amd_mfma<{version = 2, warpsPerCTA = [4, 1], instrShape = [16, 16], isTransposed = false, mmacLayout = 1}>'
ACCESS = dict(varying_axes=[0, 1], alignment_elements=[1, 8], mask_run=[1, 8],
              contiguity=[1, 16], constancy=[1, 1], instruction_limit=4)


def port(value, encoding=BLOCKED, shape=(64, 128), **facts):
    physical = dict(register=[[0, 1]], lane=[[0, 2], [0, 4], [0, 8], [1, 0], [2, 0], [4, 0]],
                    warp=[[8, 0], [16, 0]], block=[])
    return dict(value_id=value, tensor=True, encoding=encoding, shape=list(shape),
                encoding_kind='blocked', element_type='f32', physical=physical, **facts)


def op(ident, name, operands, results, *, kind='transfer', axis=None, **roles):
    refs = {role.replace('_', '-'): [dict(side=side, index=index)] for role, (side, index) in roles.items()}
    return dict(id=ident, name=name, kind=kind, operands=operands, results=results,
                semantic_roles=refs, attributes={} if axis is None else {'axis': axis},
                memory_effect_free=True)


def memory(ident, name, value, *, argument=0, **facts):
    operands, results = ([value], []) if name.endswith('store') else ([], [value])
    kind = dict(store_value=('operand', 0)) if operands else dict(load_value=('result', 0))
    node = op(ident, name, operands, results, kind='soft-memory', **kind)
    node['memory_access'] = dict(ACCESS, argument_index=argument, **facts)
    return node


def catalog(*nodes):
    return dict(operations=list(nodes), module_fingerprint='test', num_warps=4,
                layout_links=[], block_arguments={})


def proposed(nodes, *rules):
    graph = p.GraphIndex(nodes)
    empty = p.LayoutClosure({}, (), False, 0, 0)
    return tuple(h.proposals(nodes, graph, empty, rules))


def test_collective_can_trade_two_register_bits_for_kept_axis_lanes():
    encoding = BLOCKED.replace('[1, 2]', '[1, 8]').replace('[8, 8]', '[16, 4]')
    reduce = op('r', 'tt.reduce', [port('x', encoding, (32, 32))], [], axis=0,
                kind='reduction-input', reduce_input=('operand', 0))
    layouts = {item.reason: h.parse_blocked(item.roots[0][3]) for item in proposed(catalog(reduce), 'collective')}
    survivor = layouts['collective-survivor-span']
    assert survivor.size_per_thread == (1, 2)
    assert survivor.threads_per_warp == (4, 16)


def test_publication_at_existing_conversion_keeps_other_users():
    convert = op('c', 'ttg.convert_layout', [port('source')], [port('sink', OTHER)])
    store = memory('s', 'tt.store', port('sink', OTHER))
    use = op('u', 'arith.addf', [port('sink', OTHER)], [port('other', OTHER)])
    publication, = [p for p in proposed(catalog(convert, store, use), 'handoff')
                    if p.reason == 'publish-producer-layout']
    assert publication.roots == (('c', 'result', 0, BLOCKED), ('s', 'operand', 0, BLOCKED))
    assert publication.preserve == ('u',)


def test_wave_alignment_changes_only_the_order_of_warp_owners():
    origin = port('a')
    target = port('b', OTHER)
    target['physical']['lane'][:2] = reversed(target['physical']['lane'][:2])
    target['physical']['warp'].reverse()
    target['physical']['warp'][0] = [16, 2]  # same wave coset as [16, 0]
    load = memory('l', 'tt.load', origin)
    convert = op('c', 'ttg.convert_layout', [origin], [target])
    store = memory('s', 'tt.store', target)
    outgoing, incoming = [q for q in proposed(catalog(load, convert, store), 'handoff') if q.reason.startswith('align-')]
    assert outgoing.reason == 'align-consumer-waves'
    assert outgoing.preserve == ('l',)
    assert incoming.reason == 'align-producer-waves'
    assert incoming.preserve == ('s',)
    encoding = outgoing.roots[0][3]
    assert 'warp = [[8, 0], [16, 2]]' in encoding
    assert 'lane = [[0, 4], [0, 2]' in encoding
    target['physical']['register'] = [[0, 32]]
    assert not any(q.reason.startswith('align-') for q in proposed(catalog(load, convert, store), 'handoff'))


def test_address_grain_uses_mask_and_both_endpoints():
    load = memory('a', 'tt.load', port('x'))
    store = memory('b', 'tt.store', port('x'))
    store['memory_access']['mask_run'] = [1, 1]
    found = proposed(catalog(load, store), 'memory')
    assert any(q.roots[0][0] == 'a' and 'sizePerThread = [1, 4]' in q.roots[0][3] for q in found)
    assert any(q.roots[0][0] == 'b' and 'sizePerThread = [1, 1]' in q.roots[0][3] for q in found)
    assert not any(q.roots[0][0] == 'b' and 'sizePerThread = [1, 4]' in q.roots[0][3] for q in found)
    assert any(dict(q.witness)['vector_width_bound'] == 4 for q in found if q.reason == 'thread-grain')
    del load['memory_access']['alignment_elements']
    assert all(q.roots[0][0] == 'b' for q in proposed(catalog(load, store), 'memory'))


def test_distinct_memory_pins_survive_even_with_identical_abi():
    loads = [memory(f'load{i}', 'tt.load', port(f'value{i}'), argument=0) for i in range(12)]
    one = proposed(catalog(loads[0]), 'memory')
    assert one
    repeated = catalog(*loads)
    picks = proposed(repeated, 'memory')
    assert len(picks) == 12 * len(one)
    assert picks == proposed(repeated, 'memory')
    loads[-1]['memory_access']['argument_index'] = 1
    assert len(proposed(repeated, 'memory')) == 12 * len(one)


def test_register_to_lane_trade_uses_the_proposed_contiguous_span():
    packing = BLOCKED.replace('sizePerThread = [1, 2]', 'sizePerThread = [1, 8]')
    load = memory('load', 'tt.load', port('x', packing, shape=(16, 64)))
    matching = [q.roots[0][3] for q in proposed(catalog(load), 'memory')
                if q.reason == 'thread-lane-trade']
    assert any('sizePerThread = [1, 4], threadsPerWarp = [4, 16]' in encoding for encoding in matching)


def test_records_require_real_index_path_and_broadcast():
    index = memory('index', 'tt.load', port('rows', shape=(64, 1), index_source=True))
    broadcast = op('br', 'tt.broadcast', [port('rows', shape=(64, 1))], [port('broadcast')])
    addr = op('ptr', 'tt.addptr', [port('broadcast')], [port('ptr')])
    load = memory('payload', 'tt.load', port('v'), argument=1)
    load['operands'] = [port('ptr')]
    load['semantic_roles']['address'] = [dict(side='operand', index=0)]
    assert any(q.reason == 'record-subgroup' for q in proposed(catalog(index, broadcast, addr, load), 'record'))
    index['results'][0].pop('index_source')
    assert not proposed(catalog(index, broadcast, addr, load), 'record')


def test_collective_and_cast_request_from_real_boundaries():
    source = memory('in', 'tt.load', port('x'))
    scan = op('scan', 'tt.scan', [port('x')], [port('scanned')], axis=1,
              kind='constrained-collective', scan_input=('operand', 0))
    reduce = op('reduce', 'tt.reduce', [port('x')], [port('reduced', shape=(64,))], axis=1,
                kind='reduction-input', reduce_input=('operand', 0))
    cast = op('cast', 'arith.truncf', [port('scanned')], [port('narrow')])
    sink = memory('out', 'tt.store', port('narrow', OTHER))
    result = proposed(catalog(source, scan, reduce, cast, sink), 'collective', 'handoff')
    assert {q.roots[0][0] for q in result if q.rule == 'collective'} == {'scan', 'reduce'}
    assert {'consumer-owner', 'keep-consumer-boundary', 'convert-before-cast'} <= {
        q.reason for q in result if q.rule == 'handoff'}


def test_matrix_fields_and_ordered_physical_basis():
    matrix = port('m', MMA, (128, 128), matrix_geometry={
        'warps_per_cta': [4, 1], 'instruction_shape': [16, 16], 'tiles_per_warp': [1, 1]})
    dot = op('dot', 'tt.dot', [], [matrix], kind='coupled-compute', mma_result=('result', 0))
    endpoint = memory('write', 'tt.store', port('m'))
    nodes = catalog(dot, endpoint)
    nodes['source_ownership'] = {'matrix_terminals': {'dot': ['write']}}
    assert h.single_matrix_wave_tiles(nodes) == 64
    found = proposed(nodes, 'wave', 'matrix', 'memory')
    matrix_plans = [q.roots[0][3] for q in found if q.reason == 'matrix-parent']
    assert matrix_plans == [MMA.replace('warpsPerCTA = [4, 1]', 'warpsPerCTA = [2, 2]')]
    assert any(q.rule == 'memory' and 'lane = [[0, 4], [0, 2]' in q.roots[0][3] for q in found)
    endpoint['operands'][0]['physical']['lane'] = [[0, 0]] * 6
    assert all(q.reason != 'ordered-lane' for q in proposed(nodes, 'memory'))


def test_short_publication_can_move_the_active_lane_replication_boundary():
    endpoint = {
        'encoding_kind': 'linear', 'shape': [32],
        'physical': dict(register=[], lane=[[1], [2], [4], [8], [16], [0]], warp=[], block=[]),
    }
    layouts = {encoding for encoding, _ in h._layout_bits(endpoint)}
    assert any('lane = [[1], [2], [4], [8], [0], [16]]' in encoding for encoding in layouts)
    assert any('lane = [[1], [4], [2], [8], [16], [0]]' in encoding for encoding in layouts)


def test_tensor_atomic_pressure_requires_distinct_loop_stages():
    first_loop = op('loop1', 'scf.for', [], [])
    second_loop = op('loop2', 'scf.for', [], [])
    first = op('atomic1', 'tt.atomic_rmw', [port('v1')], [], kind='hard-atomic',
               atomic_value=('operand', 0))
    second = op('atomic2', 'tt.atomic_rmw', [port('v2')], [], kind='hard-atomic',
                atomic_value=('operand', 0))
    first['parent_id'] = second['parent_id'] = 'loop1'
    nodes = catalog(first_loop, second_loop, first, second)
    assert not h.repeated_atomic_loops(nodes)
    second['parent_id'] = 'loop2'
    assert h.repeated_atomic_loops(nodes)


def test_stage_uses_semantic_rules_and_keeps_record_at_distant_topologies():
    load = memory('load', 'tt.load', port('x', shape=(16, 128)))
    assert h.straight_line_tile_elements(catalog(load)) == 2048
    assert h.straight_line_tile_elements(catalog(load, op('loop', 'scf.for', [], []))) == 0
    active = ('memory', 'collective', 'handoff', 'record')
    assert candidates._snapshot_rules(active, False, 'identity') == active
    assert candidates._snapshot_rules(active, True, 'identity') == ('collective', 'handoff', 'record')


def test_loop_scope_requires_recurring_payloads_and_preserves_adjacent_reductions():
    first = memory('a', 'tt.load', port('a', shape=(128,)))
    other = memory('b', 'tt.load', port('b', shape=(128,)))
    sink = memory('sink', 'tt.store', port('y', shape=(128,)))
    loop = op('loop', 'scf.for', [], [])
    data = dict(catalog(loop, first, other, sink), wave_size=64)
    assert h.loop_expansion(data) == ('uniform-vector-loop', 4)
    assert h.loop_expansion(dict(data, operations=[loop, first, sink])) is None
    assert h.loop_expansion(dict(data, operations=[first, other, sink])) is None
    rows = [op('r' + str(i), 'tt.reduce', [port('x', shape=shape)], [], axis=len(shape) - 1,
               kind='reduction-input', reduce_input=('operand', 0))
            for i, shape in enumerate(((128,), (128,), (16, 128), (16, 128)))]
    data['operations'].extend(rows)
    assert h.loop_expansion(dict(data, num_warps=1)) == ('recurrent-reduction', 4)
    rows[-1]['attributes']['axis'] = 0
    assert h.loop_expansion(data) is None
    data['operations'].append(op('atomic', 'tt.atomic_rmw', [], [], kind='hard-atomic'))
    assert h.loop_expansion(data) is None


def test_compact_field_packing_needs_load_and_store_at_the_same_extent():
    load = dict(kind='load', token_extent=128, field_count=8)
    store = dict(kind='store', token_extent=128, field_count=8)
    proof = dict(groups=[load, store])
    assert [w for w in (1, 2, 4, 8, 16) if candidates._compact_field_launch(proof, w, 8, 64)] == [2, 4]
    assert not candidates._compact_field_launch(proof, 2, 2, 64)
    store['token_extent'] = 64
    assert not candidates._compact_field_launch(proof, 2, 8, 64)
    assert not candidates._compact_field_launch(None, 2, 8, 64)


def test_record_snapshot_keeps_the_native_packing_grain_without_independent_sweeps():
    packed = memory('src', 'tt.load', port('x'))
    packed.update(packing_fields=8, packing_ids=['group0'])
    packed['results'][0]['candidates'] = [dict(family='memory-register-group-8', encoding=OTHER)]
    data = dict(catalog(packed), structural_mode='all', source_ownership={})
    actions = list(discovery._sources(data, p.GraphIndex(data), None, ('record',), None))
    assert [(a.rule, a.roots) for a in actions] == [('record', (('src', 'result', 0, OTHER),))]
    packed['packing_fields'] = 0
    assert not list(discovery._sources(data, p.GraphIndex(data), None, ('record',), None))


def test_reduction_publication_joins_payload_and_projected_store_at_common_width():
    value = port('input', shape=(32, 128))
    load = memory('load', 'tt.load', value)
    result = port('scale', '#slice', (32,))
    reduce = op('reduce', 'tt.reduce', [value], [result], axis=1, kind='reduction-input',
                reduce_input=('operand', 0), reduce_result=('result', 0))
    scaled = port('scaled', shape=(32, 128))
    broadcast = op('broadcast', 'tt.broadcast', [result], [port('factor', shape=(32, 128))])
    apply = op('apply', 'arith.mulf', [value, broadcast['results'][0]], [scaled])
    bulk = memory('bulk', 'tt.store', scaled)
    convert = op('convert', 'ttg.convert_layout', [result], [port('out', shape=(32,))])
    scale = memory('scale', 'tt.store', convert['results'][0])
    nodes = catalog(load, reduce, broadcast, apply, bulk, convert, scale)

    def probes():
        graph = p.GraphIndex(nodes)
        return list(h.reduction_publication(graph, h.TensorDataflow(graph), reduce, 1))

    candidate, row_first = probes()
    roots = {k: e for k, _, _, e in candidate.roots}
    assert roots['load'] == roots['bulk'] == roots['reduce']
    assert roots['scale'] == roots['convert'] == f"#ttg.slice<{{dim = 1, parent = {roots['load']}}}>"
    parent = h.parse_blocked(roots['reduce'])
    assert (parent.size_per_thread, parent.threads_per_warp, parent.warps_per_cta) == ((4, 4), (2, 32), (4, 1))
    assert row_first.reason == 'row-first-publication'
    assert 'lane = [[1, 0], [2, 0], [4, 0], [0, 2]' in row_first.roots[0][3]
    bulk['memory_access']['mask_run'] = [1, 1]
    assert not probes()
    bulk['memory_access']['mask_run'] = [1, 8]
    scale['operands'] = [port('unrelated', shape=(32,))]
    assert not probes()


def test_matrix_publication_preserves_the_whole_wave_and_vectorizes_inside_it():
    encodings = importlib.import_module(PACKAGE_NAME + '.layout_encodings')
    value = port('acc', MMA, (32, 64), matrix_geometry=dict(
        warps_per_cta=[1, 4], instruction_shape=[16, 16], tiles_per_warp=[1, 1]))
    value['physical'] = dict(register=[[0, 4], [0, 8], [0, 32]],
        lane=[[1, 0], [2, 0], [4, 0], [8, 0], [0, 1], [0, 2]], warp=[[0, 16], [16, 0]], block=[])
    output = port('c', shape=(32, 64))
    dot = op('dot', 'tt.dot', [], [value], kind='coupled-compute', mma_result=('result', 0))
    convert = op('convert', 'ttg.convert_layout', [value], [output])
    store = memory('store', 'tt.store', output)
    nodes = catalog(dot, convert, store)

    def probes():
        return [q for q in proposed(nodes, 'matrix') if q.reason == 'wave-local-store']

    request, = probes()
    assert request.preserve == ('dot',)
    assert request.roots[0][3] == request.roots[1][3]
    layout = encodings.parse_linear(request.roots[0][3])
    assert layout.warp == ((0, 16), (16, 0))
    assert layout.register[:2] == ((0, 1), (0, 2))
    assert sorted(layout.register + layout.lane) == sorted(map(tuple,
        value['physical']['register'] + value['physical']['lane']))
    store['memory_access']['alignment_elements'] = [1, 1]
    assert not probes()
    store['memory_access']['alignment_elements'] = [1, 8]
    value['physical']['warp'][0] = [0, 0]
    assert not probes()


def test_handoff_combines_disjoint_wave_and_grain_edits_once():
    endpoint = memory('read', 'tt.load', port('x'))
    proposals = proposed(catalog(endpoint), 'wave', 'memory', 'handoff')
    joined = [q for q in proposals if q.reason == 'wave-and-grain']
    assert joined
    assert all(q.contributors == ('wave', 'memory') and q.reason == 'wave-and-grain' for q in joined)
    assert any('warpsPerCTA = [2, 2]' in q.roots[0][3] for q in joined)
    assert all(h.prod(h.parse_blocked(q.roots[0][3]).warps_per_cta) == 4 for q in joined)
    assert not proposed(catalog(endpoint), 'handoff')

    other = memory('write', 'tt.store', port('x'), argument=1)
    together = proposed(catalog(endpoint, other), 'memory', 'handoff')
    assert any(q.rule == 'handoff' and tuple(root[0] for root in q.roots) == ('read', 'write') for q in together)


def test_anchor_ablation_and_request_limit():
    source = catalog(memory('read', 'tt.load', port('x')))
    def infer(operation, side, index, encoding):
        if encoding != BLOCKED:
            raise ValueError('unsupported alternative')
        return dict(schema='hcu-local-layout-config.v1', configurations=[
            dict(id=operation, operands=[], results=[encoding])], block_arguments={})

    natural, _, report = discovery.discover_closure(source, infer, 200000, rules=())
    assert not natural.truncated
    assert not source['heuristic_proposals']
    assert report['rules'] == {}
    truncated, _, report = discovery.discover_closure(source, infer, 1, rules=('memory',))
    assert truncated.truncated and report['incomplete_reason'] == 'native-request-cap'
    _, _, report = discovery.discover_closure(source, infer, 200000, rules=('memory',))
    assert report['rules']['memory']['proposed']
    assert report['rules']['memory']['locally_accepted'] == 0
    assert candidates.HEURISTIC_RULES == ('wave', 'memory', 'record', 'collective', 'matrix', 'handoff', 'shared')
    with pytest.raises(TypeError):
        candidates.CandidateLimits(heuristic_rules=('H1',))


def test_cross_kernel_handoff_requires_bound_view_and_no_intervening_write():
    view = contracts.TensorSpec('tmp', (64, 128), 'f32', (128, 1), 'S')
    reader_view = contracts.TensorSpec('readtmp', view.shape, view.dtype, view.strides, view.storage)
    binding = lambda name: (contracts.ArgumentBinding(0, tensor=name),)
    a = contracts.KernelCall('a', 'one', ('tmp',), (1, 1, 1), 'fixed', arguments=binding('tmp'))
    b = contracts.KernelCall('b', 'two', ('readtmp',), (1, 1, 1), 'fixed', arguments=binding('readtmp'))
    graph = contracts.OperatorGraph('pair', (a, b), (), ('a', 'b'), (view, reader_view))
    producer = catalog(memory('write', 'tt.store', port('v')))
    consumer = catalog(memory('read', 'tt.load', port('v')))
    catalogs = {'a': producer, 'b': consumer}
    check = lambda: None
    baseline = {call.id: SimpleNamespace(id=call.id + '0') for call in graph.calls}
    domains = {call.id: (baseline[call.id], SimpleNamespace(id=call.id + '1')) for call in graph.calls}
    sig = ('f32', (64, 128), (1, 0), (1, 2))
    changes = {'a1': {(0, 'store-value'): {sig}}, 'b1': {(0, 'load-value'): {sig}}}
    def combinations(g):
        canonical = {p.id: p.id for rows in domains.values() for p in rows}
        return [dict(pins) for pins in op_deps.assignments_stream(g, domains, catalogs,
                {'a': 'one', 'b': 'two'}, changes, {}, canonical, check) if len(pins) > 1]
    assert [[v.id for v in choice.values()] for choice in combinations(graph)] == [['a1', 'b1']]
    changes['b1'][(0, 'load-value')] = {('f32', (64, 128), (1, 0), (1, 4))}
    assert not combinations(graph)
    changes['b1'][(0, 'load-value')] = {sig}
    clobber = contracts.FixedEffect('write', 'copy', (), ('tmp',), 'fixture')
    blocked = contracts.OperatorGraph('pair', (a, b), (clobber,), ('a', 'write', 'b'), (view, reader_view))
    assert not combinations(blocked)
    offset = contracts.TensorSpec('readtmp', view.shape, view.dtype, view.strides, view.storage, offset=1)
    assert not combinations(contracts.OperatorGraph('pair', (a, b), (), ('a', 'b'), (view, offset)))
    producer['operations'].insert(0, op('opaque', 'tt.call', [], []))
    assert not combinations(graph)


def test_ordered_middle_slot_and_reverse_projection():
    p0 = port('v')
    p0['physical']['lane'] = [[1, 0], [2, 0], [4, 0], [8, 0], [0, 4], [0, 8]]
    moved, = h._group_bits(p0, 1, 8)
    assert 'lane = [[1, 0], [2, 0], [0, 4], [4, 0], [8, 0], [0, 8]]' in moved[0]
    child = dict(shape=[32], physical=dict(register=[], lane=[[1],[2],[4],[8],[16],[0]],
                                            warp=[[0],[0]], block=[]))
    parents = list(h._projected_parents((32, 128), 1, child))
    assert len(set(v for v, _ in parents)) == 3
    assert all('dim = 1' in v for v, _ in parents)


def test_repeated_normalizations_keep_unrelated_state_controls():
    src = memory('load', 'tt.load', port('state', shape=(16, 128)))
    dst = memory('out', 'tt.store', port('next', shape=(16, 128)))
    src['memory_access'] = dict(ACCESS, argument_index=0)
    dst['memory_access'] = dict(ACCESS, argument_index=0)
    reductions = [op('r' + str(i), 'tt.reduce', [port('v', shape=shape)], [],
                     axis=len(shape)-1, kind='reduction-input', reduce_input=('operand', 0))
                  for i, shape in enumerate(((128,), (128,), (16, 128), (16, 128)))]
    data = dict(catalog(src, dst, *reductions), num_warps=1, wave_size=64)
    assert h.loop_expansion(data) == ('feedback-vector-replication', 2)
    dst['memory_access']['argument_index'] = 1
    assert h.loop_expansion(data) is None

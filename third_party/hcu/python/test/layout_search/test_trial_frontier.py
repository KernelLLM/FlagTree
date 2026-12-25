"""Checks of the resource frontier on synthetic typed port assignments."""
from dataclasses import replace
import importlib
from types import SimpleNamespace

from _support import PACKAGE_NAME, load_package

load_package()
f = importlib.import_module(PACKAGE_NAME + '.trial_frontier')
geometry = importlib.import_module(PACKAGE_NAME + '.trial_geometry')
probes = importlib.import_module(PACKAGE_NAME + '.cohort_probes')
mm = importlib.import_module(PACKAGE_NAME + '.matrix_probes')
pairs = importlib.import_module(PACKAGE_NAME + '.trial_pairs')
policy = importlib.import_module(PACKAGE_NAME + '.trial_policy')
trials = importlib.import_module(PACKAGE_NAME + '.operator_trials')


def plane(grain=4, waves=(2, 2), shape=(4, 1024), role='load-value'):
    encoding = probes._blocked((1, grain), (1, 64), waves, (1, 0))
    site = geometry.Site(role, shape, 16, 1, 8, False, encoding, (), False)
    return geometry.Binding(site, encoding)


def edit(g, waves=4, rule='memory'):
    return f.Edit(waves, False, 'identity', g, rule, 64, 'stable')


def test_mask_and_alignment_bound_transaction_on_proven_axis():
    op = {'memory_access': dict(mask_run=(4, 2), contiguity=(1, 256),
                                instruction_limit=8, alignment_elements=(4, 8), varying_axes=(1,))}
    site = geometry._site(op, 'load-value', dict(shape=(4, 256), encoding='a'), False)
    assert (site.vector, site.axis, site.broadcast) == (2, 1, True)


def test_wave_replication_survives_reduction_clipping():
    p = plane(4, (1, 4), (4, 256), 'reduce-input')
    assert p.reduction == (4, 64, 1)
    assert p.replicas == 4
    assert plane(4, (4, 1), (4, 256)).replicas == 1


def test_terminal_analysis_stops_at_a_collective():
    def port(v):
        return dict(tensor=True, value_id=v, encoding='e', shape=[8])

    ops = [dict(id='a', kind='soft-memory', name='tt.load', operands=[], results=[port('x')]),
           dict(id='b', kind='transfer', name='arith.extf', operands=[port('x')], results=[port('y')]),
           dict(id='c', kind='soft-memory', name='tt.store', operands=[port('y')], results=[],
                semantic_roles={'store-value': [dict(side='operand', index=0)]})]
    defs = {'x': ('a', 'results', 0), 'y': ('b', 'results', 0)}
    assert geometry._terminal_loads(ops, defs) == {'a'}
    ops[1]['kind'] = 'reduction-input'
    assert not geometry._terminal_loads(ops, defs)


def test_widening_a_lane_strip_compensates_with_real_wave_bits():
    layouts = importlib.import_module(PACKAGE_NAME + '.layout_encodings')
    seed = layouts.BlockedSpec((1, 1), (8, 8), (8, 2), (1, 0))
    wider = layouts.parse_blocked(mm._widen_strip(seed, (128, 64), 16))
    assert wider.threads_per_warp == (4, 16)
    assert wider.warps_per_cta == (16, 1)
    assert wider.size_per_thread == seed.size_per_thread and wider.order == seed.order
    assert mm._widen_strip(seed, (128, 8), 16) is None
    assert mm._widen_strip(seed, (128, 64), 8) is None


def test_multi_call_policy_omissions_preserve_raw_order(tmp_path, monkeypatch):
    import test_candidate_collection as fixtures
    with fixtures.CandidateCollectionTests().make(tmp_path, calls=2) as pool:
        original = next(iter(pool.sources.values()))
        _, ctx, _ = pool.spaces[original.id][0]
        ctx.normalization_supported = True
        seen = []

        def gate(catalog, v, baseline):
            seen.append(v.plan.id)
            return len(seen) != 2

        monkeypatch.setattr(pool.trial_policy, 'prepare', gate)
        emitted = list(pool.iter_kernel_plans('call0'))
        assert [x.id for x in emitted] == seen[:1] + seen[2:]
        assert [x.id for x in pool.raw_intents[original.id]] == seen
        assert pool.canonical_plan_ids[seen[1]] is None
        assert any(o.plan_id == seen[1] and o.outcome == fixtures.a.Outcome.POLICY_OMITTED
                   for o in pool.plan_occurrences)
        assert pool.report['native_rejected_candidates'] == []
        assert pool.structure_stats['resource:preverification-skipped'] == 1


def test_store_mask_changes_do_not_count_as_data_redistribution():
    def port(n):
        return dict(tensor=True, encoding='x', shape=[128], value_id=n)

    load = dict(id='op0', kind='soft-memory', name='tt.load', operands=[], results=[port('x'), port('m')],
                semantic_roles={'load-value': [dict(side='result', index=0)]})
    store = dict(id='op1', kind='soft-memory', name='tt.store', operands=[port('x'), port('m')], results=[],
                 semantic_roles={'mask': [dict(side='operand', index=1)],
                                 'store-value': [dict(side='operand', index=0)]})
    snap = geometry.Snapshot({'operations': [load, store]})
    spec = {'operations': [dict(id='op0', operands=[], results=['x', 'm']),
                           dict(id='op1', operands=['x', 'm2'], results=[])]}
    assert not snap.geometry(spec).cuts
    spec['operations'][1]['operands'][0] = 'other'
    assert snap.geometry(spec).cuts == (128,)


def test_coherent_stripes_preserve_low_lane_groups_and_one_common_encoding():
    def node(key, write):
        p = dict(tensor=True, shape=[128], encoding='native', value_id=key, source_roots=[0], physical=dict(
            register=[], lane=[[1], [2], [4], [8], [16], [32]], warp=[[64]], block=[]))
        side, role = ('operand', 'store-value') if write else ('result', 'load-value')
        return dict(id=key, kind='soft-memory', name='tt.store' if write else 'tt.load',
                    operands=[p] if write else [], results=[] if write else [p],
                    semantic_roles={role: [dict(side=side, index=0)]})
    graph = SimpleNamespace(operations={str(i): node(str(i), i > 1) for i in range(4)})
    rows = list(probes._stripe(graph, [], 2))
    assert len(rows) == 2
    for row in rows:
        assert len(row.roots) == 4 and len({pin[3] for pin in row.roots}) == 1
        linear = probes.parse_linear(row.roots[0][3])
        assert linear.lane[:4] == ((1,), (2,), (4,), (8,))
        assert (64,) in linear.lane and (64,) not in linear.warp
    graph.operations['3']['operands'][0]['shape'] = [64]
    assert not list(probes._stripe(graph, [], 2))


def test_no_stripe_for_a_partial_wave_or_replicated_parent():
    g = SimpleNamespace(catalog={'wave_size': 32, 'structural_mode': 'identity'}, operations={})
    assert not list(probes.cohort_probes(g, None))
    g.catalog.update(wave_size=64, num_warps=2)
    g.operations['atomic'] = dict(kind='hard-atomic', name='tt.atomic_rmw')
    assert not list(probes.cohort_probes(g, None))


def test_dense_sampling_requires_complete_cohort_and_incident_edges():
    module = importlib.import_module(PACKAGE_NAME + '.operator_admission')
    left = [(f'op{i}', 'result', 0, 'a') for i in range(10)]
    right = [(f'op{i}', 'operand', 1, 'a') for i in range(10, 20)]
    ps = [probes.Proposal((a, b), 'handoff', 'producer-consumer', isolate=True)
          for a in left for b in right]
    joint = probes.Proposal(tuple(left + right), 'handoff', 'coherent-payload', isolate=True)
    assert not module.dense_direct_proposals(ps, lambda: None)
    assert not module.dense_direct_proposals([joint, *ps[1:]], lambda: None)
    skipped = module.dense_direct_proposals([joint, *ps], lambda: None)
    assert len(skipped) == 90
    assert {k for p in ps if id(p) not in skipped for k in p.roots} == set(left + right)


def test_shared_tile_needs_actual_common_producer_and_valid_vector_bound():
    def memory(name):
        return dict(id=name, kind='soft-memory', name='tt.load', operands=[],
                    results=[dict(value_id=name, tensor=True, encoding='native', shape=[128, 128])],
                    semantic_roles={'load-value': [dict(side='result', index=0)]},
                    memory_access=dict(varying_axes=[0, 1], contiguity=[1, 128],
                                       alignment_elements=[1, 8], mask_run=[1, 4], instruction_limit=8))

    def reduce(name, source):
        return dict(id=name, name='tt.reduce', attributes={'axis': 1},
                    semantic_roles={'reduce-input': [dict(side='operand', index=0)]},
                    operands=[dict(value_id=source, tensor=True, encoding='native', shape=[128, 128])])

    graph = SimpleNamespace(operations={n: memory(n) for n in ('x', 'y')})
    flow = SimpleNamespace(producers=lambda v, p: [v] if p(graph.operations[v], 'result', 0) else [])
    a, b = reduce('a', 'x'), reduce('b', 'y')
    assert not list(probes._shared_tile(graph, flow, [a, b], 8))
    b = reduce('b', 'x')
    rows = list(probes._shared_tile(graph, flow, [a, b], 8))
    assert len(rows) == 2
    for p in rows:
        assert len(p.roots) == 3 and {k[0] for k in p.roots} == {'x', 'a', 'b'}
        layout = probes.parse_blocked(p.roots[0][3])
        assert layout.warps_per_cta == (8, 1)
        assert layout.size_per_thread[1] <= 4
        assert layout.size_per_thread[1] * layout.threads_per_warp[1] == 64


def test_flat_projection_has_real_connected_value_paths():
    def tensor(value, shape):
        return dict(tensor=True, shape=shape, value_id=value, encoding='natural')

    def mem(oid, shape, writing):
        v = tensor(oid, shape)
        return dict(id=oid, name='tt.store' if writing else 'tt.load',
                    operands=[v] if writing else [], results=[] if writing else [v],
                    semantic_roles={'store-value' if writing else 'load-value':
                                    [dict(side='operand' if writing else 'result', index=0)]},
                    memory_access=dict(varying_axes=[0], instruction_limit=4, alignment_elements=[4],
                                       contiguity=[shape[0]], mask_run=[shape[0]]))

    op = dict(id='r', name='tt.reduce', attributes={'axis': 1},
              operands=[tensor('in', [8, 64])], results=[tensor('out', [8])],
              semantic_roles={'reduce-input': [dict(side='operand', index=0)],
                              'reduce-result': [dict(side='result', index=0)]})
    table = {'a': mem('a', [512], False), 'b': mem('b', [512], True), 'c': mem('c', [8], True),
             'shape': dict(id='shape', name='tt.reshape', operands=[tensor('a', [512])])}
    graph = SimpleNamespace(operations=table, definitions={'in': ('shape', 'result', 0)})
    flow = SimpleNamespace(producers=lambda *_: ['a'], consumers=lambda *_: ['b', 'c'])
    projections = list(probes._flattened_reduction(graph, flow, op, 1))
    assert len(projections) == 2
    for request in projections:
        parent, read, write, reduced = request.roots
        assert {p[0] for p in request.roots} == {'a', 'b', 'c', 'r'}
        assert read[3] == write[3] and parent[3] in reduced[3]
    flow.consumers = lambda *_: ['b']
    assert not list(probes._flattened_reduction(graph, flow, op, 1))
    flow.consumers = lambda *_: ['b', 'c']
    table['shape']['name'] = 'tt.trans'
    assert not list(probes._flattened_reduction(graph, flow, op, 1))


def test_strip_ownership_retains_all_nonzero_input_bits_with_mixed_axes():
    linear = {'register': [[0, 1], [0, 2], [0, 4]],
              'lane': [[0, 8 << i] for i in range(6)],
              'warp': [[1, 0], [0, 512]], 'block': []}
    attempts = list(probes._strip_bases({'physical': linear, 'element_bits': 16}, (2, 1024), reduction=False))
    expected = sorted(tuple(x) for vectors in linear.values() for x in vectors)
    assert len(attempts) == 6
    for encoding, _ in attempts:
        spec = probes.parse_linear(encoding)
        assert spec.lane[:3] == ((0, 8), (0, 16), (0, 32))
        assert sorted(spec.lane + spec.warp + spec.register) == expected
    linear['warp'][0] = [0, 0]
    assert not list(probes._strip_bases({'physical': linear}, (2, 1024), reduction=False))


def test_projected_strip_respects_reversed_contiguous_axis():
    # The geometry test should follow physical contiguity, even when the
    # reduction is written along the second coordinate.
    s = plane(grain=2, shape=(64, 64))
    outer = replace(s, site=replace(s.site, axis=0))
    g = geometry.Geometry((outer,), (s,), (), ())
    assert outer.grain == 1 and s.grain == 2
    assert edit(g).costs[0] > edit(replace(g, memory=(s,))).costs[0]


def test_common_source_supports_transitive_but_not_disconnected_ports():
    def p(*sources):
        return None, {'source_roots': sources}

    assert probes._same_payload([p(1), p(2), p(3), p(1, 2), p(3, 2)])
    assert not probes._same_payload([p(1), p(2), p(3), p(1, 2)])
    assert not probes._same_payload([p(1, 2), p(), p(2, 4)])


def test_loop_exit_reader_merge_needs_real_arithmetic_and_a_repeated_packet():
    def tensor(value):
        return dict(tensor=True, value_id=value, shape=[1024])

    def merge(left, right, name):
        return dict(kind='transfer', name='arith.addf', operands=[tensor(left), tensor(right)],
                    results=[tensor(name)])

    def lookup(node, side, index):
        if node == 'out':
            return dict(tensor('all'), encoding=probes._blocked((8,), (64,), (1,), (0,)))
        return tensor(node)

    graph = SimpleNamespace(operations={'x': merge('a', 'b', 'x'), 'y': merge('c', 'd', 'y'),
                                        'all': merge('x', 'y', 'all')},
                            port=lookup, catalog={'num_warps': 1})
    readers = [(x, 'result', 0) for x in ('a', 'b', 'c', 'd')]
    sink = ('out', 'operand', 0)
    linear = probes.linear_encoding(probes.LinearSpec(((1,), (2,), (4,), (8,)),
        ((512,), (16,), (32,), (64,), (128,), (256,)), (), ()))
    rows = list(probes.merged_readers(graph, readers, sink, linear))
    assert [tuple(pin[0] for pin in row.roots) for row in rows] == [('a', 'b'), ('c', 'd')]
    graph.operations['x']['kind'] = 'reduction-input'
    assert not list(probes.merged_readers(graph, readers, sink, linear))


def test_balanced_partition_requires_equal_or_lower_input_replication():
    layouts = importlib.import_module(PACKAGE_NAME + '.layout_encodings')
    layout = layouts.MfmaSpec(3, (2, 4), (16, 16, 16), False, 1)
    out = dict(encoding=layouts.mfma_encoding(layout), shape=[64, 64],
               matrix_geometry=dict(instruction_shape=[16, 16, 16], tiles_per_warp=[1, 1]))
    a = dict(shape=[64, 32], element_bits=16)
    b = dict(shape=[32, 64], element_bits=16)
    neighbors = list(mm._balanced_neighbors(out, [a, b]))
    assert len(neighbors) == 1
    target, (before, after) = neighbors[0]
    assert before == after
    assert layouts.parse_mfma(target) == replace(layout, warps_per_cta=(4, 2))
    # Doubling the size of the right operand makes splitting the
    # M coordinate more costly for exactly the same result shape.
    assert not list(mm._balanced_neighbors(out, [a, dict(b, element_bits=32)]))
    assert not list(mm._balanced_neighbors(out, [a, dict(b, shape=[16, 64])]))


def test_partial_k_packet_keeps_every_observed_bit():
    original = (((0, 4), (0, 8)), ((1, 0), (2, 0), (4, 0), (8, 0), (0, 1), (0, 2)), (), ())
    target = (((0, 1), (0, 2)), ((1, 0), (2, 0), (4, 0), (8, 0), (0, 4), (0, 8)), (), ())
    encoded = mm.packet_boundary(original, target, 1, 4)
    packet = probes.parse_linear(encoded)
    assert packet.register == ((0, 1), (0, 4))
    assert sorted(packet.register + packet.lane) == sorted(original[0] + original[1])
    assert mm.packet_boundary(original, target, 1, 2) is None
    assert mm.packet_boundary(original, target[:2] + (((16, 0),), ()), 1, 4) is None


def test_snapshot_cache_never_crosses_views_with_identical_module_fingerprints():
    new = policy.TrialPolicy()
    early = dict(module_fingerprint='m', operations=[])
    other = dict(early, operations=[dict(id='op1', kind='transfer', operands=[], results=[], name='scf.for')])
    assert new.snapshot(early) is new.snapshot(early)
    assert not new.snapshot(early).loop and new.snapshot(other).loop


def test_only_pure_counts_switch_native_convention():
    domain = importlib.import_module(PACKAGE_NAME + '.candidate_space')
    counts = {}
    roots = tuple((name, 'operand', 1, 'producer') for name in ('count-a', 'ticket', 'count-b'))
    for p in (roots[0], roots[-1]):
        counts[p[:3]] = {'atomic-field-subgroup': [(*p[:3], 'field')]}
    families = lambda _: {'atomic-producer-interface'}
    mixed, = domain._split_atomic_protocol(roots, counts, families)
    assert mixed[1] == roots[1] and mixed[0][3] == mixed[2][3] == 'field'
    assert not list(domain._split_atomic_protocol(roots[::2], counts, families))
    assert not list(domain._split_atomic_protocol(roots, counts, lambda _: set()))
    counts[roots[0][:3]].clear()
    assert not list(domain._split_atomic_protocol(roots, counts, families))


def test_atomic_phase_diagnostics_never_absorb_private_counter_keys():
    domain = importlib.import_module(PACKAGE_NAME + '.candidate_space')
    ops = [dict(id=k, name='tt.atomic_rmw', layout_mutable=True, operands=[], results=[])
           for k in ('first', 'second')]
    roots = [((o['id'], 'operand', 1, 'field'), None) for o in ops]
    stats = {'ownership_source_omissions': {}}
    space = SimpleNamespace(catalog=dict(wave_size=64, operations=ops),
        graph=SimpleNamespace(operations={o['id']: o for o in ops}), roots=roots,
        late_atomic_available=True, late_pipeline=False, statistics=stats,
        _source_families=lambda _: {'atomic-field-subgroup'})
    assert not list(domain.LocalCandidateSpace._atomic_joint_roots(space))
    assert stats['ownership_source_omissions'] == {'atomic-protocol-phase-owner': 2}


def test_only_the_known_scalar_descriptor_can_predict_a_full_strided_write():
    encoding = '#ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>'
    desc = dict(memdesc=True, value_id='m', shape=[64, 64], shared_encoding=encoding)
    value = dict(tensor=True, value_id='v', shape=[64, 64], element_bits=16, encoding='natural')
    alloc = dict(id='a', name='ttg.local_alloc', kind='soft-memory', operands=[value], results=[desc],
                 semantic_roles={'store-value': [dict(side='operand', index=0)]})
    spec = dict(operations=[dict(id='a', operands=[probes._blocked((1, 1), (4, 16), (1, 1), (1, 0))],
                                 results=[None])])

    def conflicts():
        return geometry.Snapshot(dict(operations=[alloc])).geometry(spec).strided_writes

    assert conflicts() == ('a',)
    value['element_bits'] = 8
    assert not conflicts()
    value['element_bits'] = 16
    for variant in (encoding.replace('maxPhase = 1', 'maxPhase = 2'),
                    encoding.replace('0, 1', '1, 0'), encoding.replace('vec = 1', 'vec = 2'), None):
        desc['shared_encoding'] = variant
        assert not conflicts()


def test_guidance_preserves_an_already_unsplit_supplier():
    left = probes.BlockedSpec((1, 1), (8, 8), (8, 2), (1, 0))
    right = replace(left, order=(0, 1), warps_per_cta=(1, 16))
    for width in (16, 32, 64):
        assert mm._widen_strip(left, (128, 64), width)
        assert not mm._widen_strip(right, (64, 256), width)


def test_row_statistics_restore_only_proven_exits_of_a_matrix_chain():
    pin = ('p', 'result', 0, '#ttg.dot_op<...>')
    candidate = SimpleNamespace(intent=SimpleNamespace(boundary=SimpleNamespace(pins=(pin,))),
                                specification={'operations': [dict(id=i, operands=['new']) for i in 'ab']})
    ownership = dict(matrix_roots=['x', 'y'], owned_reductions=['r'],
                     matrix_terminals={'x': ['a', 'b'], 'y': ['a']})
    def store(k):
        return dict(id=k, semantic_roles={'store-value': [dict(index=0, side='operand')]},
                    operands=[dict(tensor=True, encoding='old')])

    def upstream(value, predicate):
        return [k for k in ['x', 'r'] if predicate(dict(id=k))]

    def downstream(value, predicate):
        return [k for k in ['y'] if predicate(dict(id=k))]

    loads = SimpleNamespace(port=lambda *key: dict(value_id='v'), operations={k: store(k) for k in 'ab'})
    cache = {(k, 'operand', 0, 'old') for k in 'ab'}
    space = SimpleNamespace(late_pipeline=False, original_wave=1, catalog=dict(num_warps=1, structural_mode='identity'),
        inference=SimpleNamespace(cache=cache), ownership=ownership, graph=loads, enabled={'matrix', 'handoff', 'memory'},
        dataflow=SimpleNamespace(producers=upstream, consumers=downstream))
    entries = list(mm.operand_publications(space, candidate))
    assert entries == [('publish-fragment', (('a', 'operand', 0, 'old'),)),
                       ('publish-statistics', (('b', 'operand', 0, 'old'),))]
    cache.remove(('a', 'operand', 0, 'old'))
    assert list(mm.operand_publications(space, candidate)) == entries[1:]
    ownership['matrix_terminals']['x'] = ['b']
    assert not list(mm.operand_publications(space, candidate))


def test_repeated_packet_can_cut_at_a_single_reader_of_a_terminal_merge():
    encoding = probes._blocked((8,), (64,), (1,), (0,))
    read = dict(id='a', name='tt.load', parent_id='loop')
    write = dict(id='out', name='tt.store', operands=[dict(value_id='z', shape=[1024],
                 tensor=True, encoding=encoding)], semantic_roles={'store-value': [dict(index=0, side='operand')]})
    model = SimpleNamespace(port=lambda *_: dict(value_id='v', shape=[1024], encoding=encoding),
                            operations={'a': read, 'loop': dict(id='loop', name='scf.for'), 'out': write})
    def consumers(value, predicate):
        return ['out'] if predicate(write, 'operand', 0) else []

    linear = probes.linear_encoding(probes.LinearSpec(((1,), (2,), (4,), (8,)),
        ((512,), (16,), (32,), (64,), (128,), (256,)), (), ()))
    req = ('a', 'result', 0, linear)
    space = SimpleNamespace(late_pipeline=False, baseline='control', graph=model, enabled={'memory', 'handoff'},
        inference=SimpleNamespace(cache={req}), dataflow=SimpleNamespace(consumers=consumers),
        catalog=dict(num_warps=1, wave_size=64, structural_mode='scalar-views'), _producer_loads=lambda _: list('abc'))
    intent = SimpleNamespace(boundary=SimpleNamespace(pins=(req,)), variant=SimpleNamespace(strategy='memory:exchange-register'))
    candidate = SimpleNamespace(intent=intent)
    assert list(probes.coordinated_replays(space, candidate)) == [('control', 'terminal-input', (req,))]
    space._producer_loads = lambda _: ['a']
    assert not list(probes.coordinated_replays(space, candidate))


def test_narrow_read_modify_write_keeps_the_associated_sum_partition():
    p = plane(shape=(32, 128))
    read = replace(p, site=replace(p.site, argument=0))
    write = replace(read, site=replace(read.site, role='store-value'))
    tile = replace(p, site=replace(p.site, role='reduce-input', bits=32))
    enc = probes._blocked((1,), (64,), (1,), (0,))
    scalar = geometry.Binding(geometry.Site('reduce-input', (128,), 32, 0, 1, False, enc, (), False), enc)
    g = geometry.Geometry((read, write), (tile, scalar), (), ())
    assert g.feedback_sums == (((1, 64, 1), 1),)
    modified = replace(scalar, encoding=probes._blocked((2,), (64,), (1,), (0,)))
    active = replace(g, reductions=(tile, modified))
    assert active.feedback_sums != g.feedback_sums
    for site in (replace(write.site, argument=1), replace(write.site, bits=32), replace(write.site, argument=None)):
        detached = replace(g, memory=(read, replace(write, site=site)))
        assert not detached.feedback_sums


def test_loop_carry_is_resolved_by_value_and_not_a_neighboring_matrix_shape():
    def node(i, name, inputs=(), outputs=()):
        def port(n):
            return dict(tensor=True, value_id=n, shape=[64, 64], encoding='native')
        return dict(id=i, name=name, kind='transfer', operands=list(map(port, inputs)),
                    results=list(map(port, outputs)), parent_id='body')

    loop = node('body', 'scf.for')
    loop['parent_id'] = None
    dot = node('producer', 'tt.dot', outputs=('d',))
    dot['semantic_roles'] = {'mma-result': [dict(side='result', index=0)]}
    conversion = node('transfer', 'ttg.convert_layout', ('d',), ('v',))
    out = node('exit', 'scf.yield', ('v', 'unrelated'))
    catalog = {'operations': [loop, dot, conversion, out]}
    spec = {'operations': [dict(id='producer', operands=[], results=['mma']),
                           dict(id='transfer', operands=['mma'], results=['blocked']),
                           dict(id='exit', operands=['blocked', 'other'], results=[])]}
    snapshot = geometry.Snapshot(catalog)
    assert snapshot.geometry(spec).accumulator_exchange
    spec['operations'][-1]['operands'][0] = 'mma'
    assert not snapshot.geometry(spec).accumulator_exchange
    out['operands'][0]['value_id'] = 'd'
    assert geometry.Snapshot(catalog).carries == ((('producer', 'results', 0), ('exit', 'operands', 0)),)
    dot['parent_id'] = 'other'
    assert not geometry.Snapshot(catalog).carries


def test_surviving_packets_own_disjoint_results_with_a_separate_store_control():
    def tensor():
        return dict(tensor=True, value_id='state', encoding='native', shape=[128, 32])

    load = dict(id='in', name='tt.load', operands=[], results=[tensor()],
                semantic_roles={'load-value': [dict(side='result', index=0)]},
                memory_access=dict(varying_axes=(0, 1), contiguity=(1, 32),
                                   alignment_elements=(1, 8), mask_run=(1, 32), instruction_limit=8))
    store = dict(id='out', name='tt.store', operands=[tensor()],
                 semantic_roles={'store-value': [dict(side='operand', index=0)]})
    reductions = [dict(id=n, attributes={'axis': 0}, operands=[tensor()],
                       semantic_roles={'reduce-input': [dict(side='operand', index=0)]}) for n in ('a', 'b')]
    graph = SimpleNamespace(operations={'in': load, 'out': store})
    flow = SimpleNamespace(producers=lambda v, p: ['in'], consumers=lambda v, p: ['out'])
    action, fixed = probes._shared_tile(graph, flow, reductions, 4)
    layout = probes.parse_blocked(action.roots[0][3])
    assert layout.threads_per_warp == (32, 2)
    assert layout.size_per_thread == (1, 4) and layout.warps_per_cta == (1, 4)
    assert not action.preserve and fixed.preserve == ('out',)
    assert not list(probes._shared_tile(graph, flow, reductions, 8))


def test_physical_levels_do_not_conflate_exchange_and_replication():
    def phys(lane, warp):
        return 'physical', ((128,), ((), ((lane,),), ((warp,),), ()))
    assert geometry._exchange(phys(1, 64), phys(2, 64)) == 'lane'
    assert geometry._exchange(phys(1, 64), phys(1, 0)) == 'wave'
    assert geometry._exchange(('encoding', 'opaque'), phys(1, 0)) == 'unknown'
    seed = plane()
    value = probes.linear_encoding(probes.LinearSpec((), ((1, 0),), ((0, 0), (0, 2)), ()))
    assert replace(seed, encoding=value).replicas == 2


def test_large_projection_keeps_smaller_unrelated_memory_region():
    p = plane()
    broadcast = replace(p, site=replace(p.site, shape=(1024, 1024), broadcast=True))
    g = geometry.Geometry((p, broadcast), (), (), ())
    assert edit(g).costs[0] == edit(replace(g, memory=(p,))).costs[0] > 0
    narrow = replace(p, site=replace(p.site, vector=2))
    assert edit(replace(g, memory=(narrow,))).costs[0] == 2 * edit(g).costs[0]


def test_independent_tensor_components_ignore_shared_mask_edges():
    def op(key, value):
        return dict(id=key, operands=[dict(tensor=True, value_id='mask'),
                                      dict(tensor=True, value_id=value)], results=[],
                    semantic_roles={'mask': [dict(side='operand', index=0)]})
    regions = geometry.data_regions([op('a', 'x'), op('b', 'y'), op('c', 'x')])
    assert regions['a'] == regions['c'] != regions['b']


def test_domain_is_bounded_before_composition_and_order_independent():
    g = geometry.Geometry((plane(),), (), (), ())
    edits = {str(i): replace(edit(g, 1 << (i % 5)), order=str(i)) for i in range(1200)}
    order = {c: i for i, c in enumerate('abc')}

    def solve(keys):
        domain = trials.SearchDomain(edits, lambda: None)
        domain.add(trials.Axis('a'), keys)
        domain.add(trials.Axis('b', (('a', '0'),), 'storage'), keys)
        domain.add(trials.Axis('c', (('a', '1'), ('b', '0')), 'fork'), keys)
        return domain.solve(order)

    result, stats = solve(tuple(edits))
    reverse, _ = solve(tuple(reversed(edits)))
    assert set(result) == set(reverse)
    assert stats['base_bound'] <= stats['grammar_bound'] == 871
    assert len(result) + 1 <= stats['structural_bound'] <= 1000
    assert {len(row) for row in result} == {1, 2, 3}
    assert {edits[row[0][1]].waves for row in result if len(row) == 1} == {1, 2, 4, 8, 16}


def test_complete_refinement_can_exceed_coarse_bound_and_remain_exhaustive():
    g = geometry.Geometry((plane(),), (), (), ())
    for n in (999, 1000):
        edits = {str(i): replace(edit(g), order=str(i)) for i in range(n)}
        domain = trials.SearchDomain(edits, lambda: None)
        domain.add(trials.Axis('a'), edits)
        result, stats = domain.solve({'a': 0})
        assert len(result) == (999 if n == 999 else 1)
        assert len(result) + 1 == stats['structural_bound']


def test_coordinated_sweeps_require_actual_view_and_stream():
    def call(name, buffers, stream=0):
        return SimpleNamespace(id=name, buffers=buffers, arguments=(), stream=stream, grid=(2,))
    def tensor(name):
        return SimpleNamespace(name=name, storage=name, offset=0, shape=(16,), strides=(1,),
                               dtype='float', address_space=1)
    calls = (call('a', ('x',)), call('b', ('x', 'y')), call('c', ('y',)), call('d', ('x',), 1))
    graph = SimpleNamespace(calls=calls, schedule=tuple('abcd'), tensors=(tensor('x'), tensor('y')),
                            fixed_effects=())
    g = geometry.Geometry((plane(),), (), (), ())
    edits = {k: edit(g) for k in graph.schedule}
    domain = trials.SearchDomain(edits, lambda: None)
    pairs.interface_sweeps(domain, graph, {k: (k,) for k in edits}, {}, {k: k for k in edits})
    result, _ = domain.solve({k: i for i, k in enumerate(graph.schedule)})
    assert {tuple(c for c, _ in row) for row in result} == {('a', 'b'), ('b', 'c'), ('a', 'b', 'c')}


def test_accumulator_pressure_counts_repeated_instruction_owners():
    p = plane(shape=(256, 256), role='mma-result')
    matrix = replace(p, site=replace(p.site, bits=32))
    g = geometry.Geometry((), (), (matrix,), ())
    words, capacity = f.accumulator_pressure(g, 4, 64)
    assert words == capacity == 256
    assert f.accumulator_pressure(g, 16, 64) == (64, 192)
    assert f.local_reason(replace(edit(g), original_waves=8), g) == 'accumulator-capacity'
    assert f.local_reason(replace(edit(g), original_waves=4), g) is None


def test_small_tile_keeps_original_and_minimal_wave_count():
    p = plane(grain=1, waves=(1, 1), shape=(1, 64))
    g = geometry.Geometry((p,), (), (), ())
    assert f.local_reason(replace(edit(g, 2), original_waves=4), g) == 'idle-waves'
    for w in (1, 4):
        assert f.local_reason(replace(edit(g, w), original_waves=4), g) is None


def test_serial_neighbors_do_not_create_fictitious_storage_paths():
    calls = tuple(SimpleNamespace(id=c, arguments=(), buffers=(), stream=0, grid=(4,)) for c in 'abc')
    graph = SimpleNamespace(calls=calls, schedule=tuple('abc'), tensors=(), fixed_effects=())
    g = geometry.Geometry((plane(),), (), (), ())
    edits = {c: edit(g) for c in graph.schedule}
    edits['b'] = edit(replace(g, protocols=('r',)), waves=16)
    domain = trials.SearchDomain(edits, lambda: None)
    pairs.interface_sweeps(domain, graph, {c: (c,) for c in edits}, {}, {c: c for c in edits})
    result, _ = domain.solve({c: i for i, c in enumerate(graph.schedule)})
    assert {tuple(c for c, _ in r) for r in result} == {('a', 'b'), ('b', 'c')}
    assert set(domain.counts) == {'corridor'}

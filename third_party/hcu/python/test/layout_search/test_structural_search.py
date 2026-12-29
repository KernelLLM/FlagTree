"""Small deterministic checks of the allocation and packing boundaries."""
import importlib

import pytest

from _support import PACKAGE_NAME
import test_candidate_collection as fixtures
from test_heuristics import catalog, memory, op, port, proposed, BLOCKED, OTHER

policy = importlib.import_module(PACKAGE_NAME + '.structural_search')
discovery = importlib.import_module(PACKAGE_NAME + '.discovery_records')
error = fixtures.c.ContractError


def test_shared_reuse_preserves_distinct_representation_and_rejects_stale():
    reuse = discovery.SharedDiscovery()
    first = dict(shared_snapshot_key='A', catalog=dict(candidate_stage={}, structural_mode='shared-linear'))
    reuse.expand(first, 'shared-linear')
    response = dict(shared_snapshot_key='A', reuse_shared_closure=True, compilation_identity='new')
    second = reuse.expand(response, 'shared-padded')
    assert second['catalog']['candidate_stage']['representation'] == 'shared-padded'
    assert first['catalog']['structural_mode'] == 'shared-linear'
    with pytest.raises(error):
        reuse.expand(dict(response, shared_snapshot_key='B'), 'shared-linear')


def test_line_probe_requires_real_replication_in_a_repeating_tile():
    from types import SimpleNamespace
    from test_heuristics import h, p
    load = memory('a', 'tt.load', port('x', shape=(32, 128)))
    node = load['results'][0]
    data = catalog(load)
    graph = p.GraphIndex(data)
    scope = policy.ActionScope(SimpleNamespace(graph=graph, heuristic_proposals=[], packing={}), None,
                              shared_calls=False, has_shared=False)
    probe = BLOCKED.replace('[8, 8]', '[32, 2]')
    action = h.Proposal((('a', 'result', 0, probe),), 'memory', 'contiguous-span-boundary', isolate=True)
    assert not scope.allows(action)
    assert scope.allows(h.Proposal(action.roots, 'memory', 'thread-grain', isolate=True))
    node['shape'] = [32, 16]
    assert scope.allows(action)
    node['shape'] = [32, 128]
    load['memory_access']['contiguity'] = [1, 4]
    assert scope.allows(action)


def test_paired_segments_require_same_argument_and_real_mask_boundary():
    full = memory('a', 'tt.load', port('x'))
    tail = memory('b', 'tt.load', port('y'))
    tail['memory_access']['mask_run'] = [1, 1]
    rows = proposed(catalog(full, tail), 'memory')
    assert {r.reason for r in rows} >= {'segment-main', 'segment-tail', 'segment-both'}
    tail['memory_access']['argument_index'] = 1
    assert not any(r.reason.startswith('segment-') for r in proposed(catalog(full, tail), 'memory'))


def test_multi_consumer_and_bit_exchange():
    src = memory('a', 'tt.load', port('x'))
    cast = op('b', 'ttg.convert_layout', [port('x')], [port('y', OTHER)])
    out = memory('c', 'tt.store', port('y', OTHER))
    peer = op('d', 'arith.addf', [port('x')], [port('z')])
    rows = proposed(catalog(src, cast, out, peer), 'handoff', 'memory')
    assert any(r.reason == 'low-bit-owner' for r in rows)
    joint = next(r for r in rows if r.reason == 'joint-consumer-owner')
    assert joint.preserve == ('d',)
    assert joint.roots == (('a', 'result', 0, OTHER), ('c', 'operand', 0, OTHER))
    assert any(r.reason == 'deferred-publication' for r in rows)


def test_packing_follows_dot_reader():
    desc = dict(memdesc=True, value_id='desc', tensor=False)
    alloc = op('a', 'ttg.local_alloc', [port('x')], [desc])
    load = op('b', 'ttg.local_load', [desc], [port('y', instruction_operand=dict(operand_index=0, k_width=4))])
    nodes = catalog(alloc, load)
    nodes['candidate_stage'] = dict(snapshot='interfaces', topology=4)
    rows = proposed(nodes, 'matrix')
    trial = next(r for r in rows if r.reason == 'reader-driven-packing')
    assert trial.roots[0][3] == BLOCKED.replace('[1, 2]', '[1, 4]').replace('[8, 8]', '[16, 4]')


def test_compensate_directly_to_k_width_and_preserve_coverage():
    probes = importlib.import_module(PACKAGE_NAME + '.interface_probes')
    base = probes.parse_blocked(BLOCKED.replace('[1, 2]', '[4, 1]'))
    moved = probes._compensated(base, 1, 4, (64, 128), (4, 4))
    assert moved.size_per_thread == (1, 4)
    assert moved.threads_per_warp == (32, 2)
    assert probes._compensated(moved, 1, 1, (64, 128), (4, 4)) == base
    for width, align in ((3, 4), (8, 8), (4, 2)):
        assert probes._compensated(base, 1, width, (64, 128), (4, align)) is None


def test_shared_view_reachability_and_packing_require_different_proofs():
    desc = dict(memdesc=True, value_id='desc', tensor=False, shape=[2, 64, 128], element_type='f32')
    tile = dict(desc, value_id='tile', shape=[64, 128])
    alloc = op('a', 'ttg.local_alloc', [], [desc])
    view = op('select', 'ttg.memdesc_index', [desc], [tile])
    load = op('b', 'ttg.local_load', [tile], [port('y', instruction_operand=dict(operand_index=0, k_width=4))])
    nodes = catalog(alloc, view, load)
    assert policy.shared_endpoints(nodes, 'shared-padded@a') == {'a', 'b'}
    assert policy.AllocationIndex(nodes).packing_readers('a')
    view['name'] = 'ttg.memdesc_subslice'
    assert policy.shared_endpoints(nodes, 'shared-padded@a') == {'a', 'b'}
    assert not policy.AllocationIndex(nodes).packing_readers('a')


def test_shared_dispatch_uses_actual_endpoint_changes_and_always_keeps_controls():
    from collections import Counter
    from types import SimpleNamespace
    catalog_data, memo, closure = fixtures.fixture(2)
    for i, node in enumerate(tuple(catalog_data["operations"])):
        node['name'] = 'ttg.local_load'
        node['operands'][0].update(memdesc=True, value_id='desc' + str(i))
        catalog_data['operations'].append(op('alloc' + str(i), 'ttg.local_alloc', [],
            [dict(memdesc=True, tensor=False, value_id='desc' + str(i))]))
    space = fixtures.s.LocalCandidateSpace(catalog_data, closure, memo)
    stats = Counter()
    shared = policy.SharedVariants(space, stats)
    base = list(shared.specifications(space, 'identity'))
    assert len(base) == 3
    for i in (0, 1):
        target = SimpleNamespace(specification_intents={}, specification_rules={}, recipe_aliases={})
        rows = list(shared.specifications(target, 'shared-padded@alloc' + str(i)))
        assert len(rows) == 2 and rows[0][0] == space.baseline
        assert rows[1][0]['operations'][i]['results'] == ['#new']
    assert stats['independent_pairs_avoided'] == 2


def test_adjacent_launch_requires_a_single_preloaded_value_reused_by_two_dots():
    from collections import Counter
    from types import SimpleNamespace
    from test_heuristics import p
    desc = dict(tensor=False, memdesc=True, value_id='desc')
    alloc = op('alloc', 'ttg.local_alloc', [port('x')], [desc])
    read = op('read', 'ttg.local_load', [desc], [port('a')])
    dots = [op(name, 'tt.dot', [port('a')], [port(name)], kind='coupled-compute',
               mma_lhs=('operand', 0), mma_result=('result', 0)) for name in ('first', 'second')]
    nodes = catalog(alloc, read, *dots)
    ownership = dict(matrix_roots=['first', 'second'], owned_reductions=['reduce'])
    space = SimpleNamespace(graph=p.GraphIndex(nodes), catalog=nodes, original_wave=8, ownership=ownership)
    expected = {'first': {'alloc'}, 'second': {'alloc'}}
    assert policy.SharedVariants(space, Counter()).matrix_pins == expected
    dots[1]['operands'][0] = port('other')
    assert not policy.SharedVariants(space, Counter()).matrix_pins
    dots[1]['operands'][0] = port('a')
    space.original_wave = 16
    assert not policy.SharedVariants(space, Counter()).matrix_pins


def test_matrix_reduction_requires_consistent_survivors_and_coordinate_evidence():
    from types import SimpleNamespace
    from test_heuristics import h, p
    geometry = dict(instruction_shape=[16, 16], tiles_per_warp=[1, 1])
    result = port('score', shape=(32, 128), matrix_geometry=geometry)
    other = port('out', shape=(32, 256), matrix_geometry=geometry)
    first = op('a', 'tt.dot', [], [result], kind='coupled-compute', mma_result=('result', 0))
    second = op('b', 'tt.dot', [], [other], kind='coupled-compute', mma_result=('result', 0))
    reduce = op('r', 'tt.reduce', [result], [], axis=1, kind='reduction-input', reduce_input=('operand', 0))
    graph = p.GraphIndex(catalog(first, second, reduce))
    space = SimpleNamespace(graph=graph, dataflow=h.TensorDataflow(graph), original_wave=2,
                           ownership=dict(matrix_roots=['a', 'b'], owned_reductions=['r']))
    assert h.matrix_reduction_expansion(space) == ('matrix-reduction', 4)
    space.original_wave = 8
    assert h.matrix_reduction_expansion(space) == ('matrix-reduction', 8)
    other['shape'] = [64, 256]
    assert h.matrix_reduction_expansion(space) is None
    other['shape'] = [32, 256]
    reduce['operands'] = [port('unrelated', shape=(32, 128))]
    assert h.matrix_reduction_expansion(space) is None


def test_replay_cache_does_not_cross_pin_order_boundary_or_base():
    from dataclasses import replace
    from copy import deepcopy
    from test_heuristics import h
    catalog_data, memo, closure = fixtures.fixture(2)
    space = fixtures.s.LocalCandidateSpace(catalog_data, closure, memo)
    pins = tuple((op['id'], 'result', 0, '#new') for op in catalog_data['operations'])
    request = h.Proposal(pins, 'memory', 'load')
    space._derive(request)
    space._derive(replace(request, reason='alias', witness=('new proof',)))
    space._derive(replace(request, roots=pins[::-1]))
    space._derive(replace(request, isolate=True))
    space._derive(replace(request, replay=('restore',)))
    space._derive(request, deepcopy(space.baseline))
    assert space.statistics['propagations'] == 5
    assert space.statistics['reused_propagations'] == 1

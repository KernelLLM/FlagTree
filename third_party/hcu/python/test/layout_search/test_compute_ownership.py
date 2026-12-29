"""Compute-owned source domains and the two matrix memory interfaces."""
import importlib
import copy
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
prop = importlib.import_module(PACKAGE_NAME + '.propagation')
space = importlib.import_module(PACKAGE_NAME + '.candidate_space')
flow = importlib.import_module(PACKAGE_NAME + '.structural_graph')


def port(value, shape=(32, 32), encoding='#base', dtype='f32', bits=32):
    return {'tensor': True, 'value_id': value, 'shape': list(shape), 'encoding': encoding,
            'element_type': dtype, 'element_bits': bits, 'candidates': []}


def matrix_fixture(*, paired=False, transpose=False, byte_frontier=False, late=False):
    def load(name, dtype, bits, shape=(32, 32)):
        return {'id': name, 'name': 'tt.load', 'kind': 'soft-memory',
                'operands': [dict(port(name+'p', shape), pointer_address_space=1)],
                'results': [port(name+'v', shape, dtype=dtype, bits=bits)],
                'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}}
    wide, packed, index = load('wide', 'f16', 16), load('packed', 'i8', 8), load('index', 'i32', 32, (32,))
    for op in (wide, packed):
        op['results'][0]['candidates'] = [{'encoding': '#grain', 'family': 'memory-register-group-4'}]
    index['results'][0].update(index_canonical='#index', candidates=[{'encoding': '#index', 'family': 'index-coalescing'}])
    cast = {'id': 'cast', 'name': 'arith.sitofp', 'kind': 'transfer',
            'operands': [port('packedv', dtype='i8', bits=8)], 'results': [port('b', dtype='f16', bits=16)]}
    result = port('acc'); result.update(encoding_kind='mma', matrix_geometry={
        'warps_per_cta': [1, 1], 'instruction_shape': [16, 16], 'tiles_per_warp': []})
    result['candidates'] = [{'encoding': '#alt', 'family': 'mma-load-balanced'}]
    dot = {'id': 'dot', 'name': 'tt.dot', 'kind': 'coupled-compute',
           'operands': [port('widev', dtype='f16', bits=16), port('b', dtype='f16', bits=16)], 'results': [result],
           'semantic_roles': {'mma-lhs': [{'side': 'operand', 'index': 0}],
                              'mma-rhs': [{'side': 'operand', 'index': 1}],
                              'mma-result': [{'side': 'result', 'index': 0}]}}
    reduce = {'id': 'reduce', 'name': 'tt.reduce', 'kind': 'reduction-input',
              'operands': [port('acc')], 'results': [port('reduced', (32,), '#slice_base')],
              'semantic_roles': {'reduce-input': [{'side': 'operand', 'index': 0}],
                                 'reduce-result': [{'side': 'result', 'index': 0}]}}
    value = port('reduced', (32,), '#slice_base'); value['terminal_canonical'] = '#canonical'
    store = {'id': 'store', 'name': 'tt.store', 'kind': 'soft-memory',
             'operands': [dict(port('outp', (32,)), pointer_address_space=1), value], 'results': [],
             'semantic_roles': {'store-value': [{'side': 'operand', 'index': 1}]}}
    operations = [wide, packed, index, cast, dot, reduce, store]
    if paired:
        result['candidates'].append({'encoding': '#replica', 'family': 'mma-replication-warp-step'})
        other = load('other', 'f16', 16)
        second = copy.deepcopy(dot); second['id'] = 'dot2'
        second['operands'][1]['value_id'] = 'otherv'; second['results'][0]['value_id'] = 'acc2'
        additions = [other, second]
        value = 'acc2'
        if transpose:
            additions.append({'id': 'transpose', 'name': 'tt.trans', 'kind': 'transfer',
                              'operands': [port('acc2')], 'results': [port('transposed')]})
            value = 'transposed'
        additions.append({'id': 'combine', 'name': 'arith.addf', 'kind': 'transfer',
                          'operands': [port('acc'), port(value)], 'results': [port('combined')]})
        reduce['operands'][0]['value_id'] = 'combined'
        operations = operations[:5] + additions + operations[5:]
    catalog = {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936', 'num_warps': 1,
               'wave_size': 64, 'module_fingerprint': 'matrix', 'layout_links': [],
               'operations': operations}
    graph = prop.GraphIndex(catalog)
    catalog['source_ownership'] = flow.compute_ownership(catalog, graph)
    flow.restrict_compute_sources(catalog, catalog['source_ownership'])
    extra = [(('store', 'operand', 1, '#canonical'), 'matrix-terminal-canonical')]
    if byte_frontier:
        catalog['experience_requests'] = [
            {'request': ['packed', 'result', 0, encoding], 'family': family, 'families': [family]}
            for encoding, family in [('#byte-local', 'matrix-byte-wave-local'),
                                     ('#byte-warp', 'matrix-byte-warp-compact')]]
        extra.extend((tuple(entry['request']), entry['family']) for entry in catalog['experience_requests'])

    def infer(op, side, index, encoding):
        node = graph.operations[op]
        inputs = [encoding] * len(node['operands']); outputs = [encoding] * len(node['results'])
        if op == 'reduce':
            parent = encoding.removeprefix('#slice_') if side == 'result' else encoding.removeprefix('#')
            inputs = ['#'+parent]; outputs = ['#slice_'+parent]
        return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                'configurations': [{'id': op, 'operands': inputs, 'results': outputs}]}
    memo = prop.InferenceMemo(infer)
    closure = prop.close_layout_candidates(catalog, memo, domain_cap=None,
        additional_requests=extra)
    if late:
        catalog['candidate_stage'] = dict(source='test', snapshot='interfaces', topology=4, representation='identity')
    return space.LocalCandidateSpace(catalog, closure, memo)


class ComputeOwnershipTests(unittest.TestCase):
    def test_ambiguous_transport_uses_each_sites_own_native_parent(self):
        obj = matrix_fixture(late=True)
        family = 'compute-axis-balanced-lanes'
        ports = {}
        suggestions = []
        for name in ('wide', 'packed'):
            key = (name, 'result', 0)
            own = (*key, '#' + name)
            other = (*key, '#other')
            ports[key] = {own, other}
            for root, parent in ((own, '#base'), (other, '#propagated')):
                suggestions.append(dict(request=root, native_sources=[
                    dict(family=family, parent_request=[*key, parent])]))
        obj.catalog['experience_requests'] = suggestions
        result = obj._native_transport_group('guided-' + family, ports)
        self.assertEqual([root[3] for root in result], ['#wide', '#packed'])
        suggestions[-1]['native_sources'][0]['parent_request'][-1] = '#base'
        self.assertFalse(obj._native_transport_group('guided-' + family, ports))
        suggestions.pop()
        suggestions.pop()
        self.assertFalse(obj._native_transport_group('guided-' + family, ports))

    def test_partial_sum_owns_actual_reshaped_payload_and_keeps_broadcast_scale_separate(self):
        payload = port('payload', (128,), dtype='i8', bits=8)
        converted = port('converted', (128,))
        scale = port('scale', (4,))
        shaped = port('shaped', (4, 32))
        expanded = port('expanded', (4, 32))
        value = port('value', (4, 32))
        catalog = dict(operations=[
            dict(id='payload-load', name='tt.load', kind='soft-memory', operands=[], results=[payload],
                 semantic_roles={'load-value': [{'side': 'result', 'index': 0}]}),
            dict(id='scale-load', name='tt.load', kind='soft-memory', operands=[], results=[scale],
                 semantic_roles={'load-value': [{'side': 'result', 'index': 0}]}),
            dict(id='cast', name='arith.sitofp', kind='transfer', operands=[payload], results=[converted]),
            dict(id='shape', name='tt.reshape', kind='transfer', operands=[converted], results=[shaped]),
            dict(id='broadcast', name='tt.broadcast', kind='transfer', operands=[scale], results=[expanded]),
            dict(id='multiply', name='arith.mulf', kind='transfer', operands=[shaped, expanded], results=[value]),
            dict(id='sum', name='tt.reduce', kind='reduction-input', operands=[value], results=[port('out', (4,))],
                 semantic_roles={'reduce-input': [{'side': 'operand', 'index': 0}], 'reduce-result': [{'side': 'result', 'index': 0}]}),
            dict(id='combine', name='arith.addf', kind='transfer', parent_id='sum', operands=[], results=[]),
            dict(id='return', name='tt.reduce.return', kind='boundary', parent_id='sum', operands=[], results=[]),
        ])
        ownership = flow.compute_ownership(catalog, prop.GraphIndex(catalog))
        self.assertIn('payload-load', ownership['owned_loads'])
        self.assertNotIn('scale-load', ownership['owned_loads'])

    def test_packed_stream_and_wide_bulk_are_distinct_interfaces(self):
        obj = matrix_fixture()
        self.assertEqual(set(obj.ownership['owned_loads']), {'wide', 'packed'})
        self.assertEqual(obj.ownership['matrix_bulk_inputs']['dot'], ['wide'])
        self.assertEqual(obj.ownership['matrix_terminals']['dot'], ['store'])
        self.assertEqual(obj.ownership['owned_reductions'], ['reduce'])
        self.assertFalse(any(root[0] in {'wide', 'packed', 'reduce', 'store'} for root, _ in obj.roots))

    def test_matrix_modes_preserve_reduction_and_canonical_metadata(self):
        obj = matrix_fixture(); modes = {}
        for spec, families in obj.iter_specifications():
            ops = {op['id']: op for op in spec['operations']}
            if ops['dot']['results'] != ['#alt']: continue
            if 'mma-load-balanced' in families and ':matrix-' in families:
                modes[families.rsplit(':', 1)[-1]] = ops
        coordinated = modes['matrix-coordinate-inputs-canonical-output']
        retained = modes['matrix-retain-bulk-natural-output']
        self.assertEqual(coordinated['wide']['results'], ['#alt'])
        self.assertEqual(coordinated['packed']['results'], ['#alt'])
        self.assertEqual(coordinated['reduce']['results'], ['#slice_alt'])
        self.assertEqual(coordinated['store']['operands'][1], '#canonical')
        self.assertEqual(retained['wide']['results'], ['#base'])
        self.assertEqual(retained['packed']['results'], ['#alt'])
        self.assertEqual(retained['store']['operands'][1], '#slice_alt')
        self.assertEqual(coordinated['index']['results'], ['#index'])
        self.assertEqual(retained['index']['results'], ['#index'])

    def test_coupled_reduction_ports_are_one_validated_root(self):
        inputs = [port('value', (64,)), port('indices', (64,), dtype='i32')]
        for p in inputs: p['candidates'] = [{'encoding': '#new', 'family': 'reduction-register-vector-128'}]
        op = {'id': 'argmax', 'name': 'tt.reduce', 'kind': 'reduction-input', 'operands': inputs,
              'results': [], 'semantic_roles': {'reduce-input': [{'side': 'operand', 'index': i} for i in range(2)]}}
        catalog = {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936',
                   'num_warps': 1, 'wave_size': 64, 'module_fingerprint': 'argmax',
                   'layout_links': [], 'operations': [op]}
        def infer(op, side, index, encoding):
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': op, 'operands': [encoding, encoding], 'results': []}]}
        calls = []
        def counted(*args):
            calls.append(args); return infer(*args)
        memo = prop.InferenceMemo(counted, coupled_reductions={'argmax'})
        memo.infer('argmax', 'operand', 0, '#new')
        memo.infer('argmax', 'operand', 1, '#new')
        self.assertEqual(len(calls), 1)
        closure = prop.close_layout_candidates(catalog, memo, domain_cap=None)
        obj = space.LocalCandidateSpace(catalog, closure, memo)
        self.assertEqual(len(obj.roots), 2)
        self.assertTrue(all(len(obj.root_recipes[root]) == 2 for root, _ in obj.roots))

    def test_pointwise_matrix_results_share_the_replication_neighbour(self):
        obj = matrix_fixture(paired=True)
        plans = [spec for spec, _ in obj.iter_specifications()]
        pairs = [(next(op for op in p['operations'] if op['id'] == 'dot')['results'][0],
                  next(op for op in p['operations'] if op['id'] == 'dot2')['results'][0]) for p in plans]
        self.assertIn(('#replica', '#replica'), pairs)
        self.assertNotIn(('#replica', '#base'), pairs)
        self.assertNotIn(('#base', '#replica'), pairs)

    def test_square_transpose_does_not_merge_matrix_coordinates(self):
        obj = matrix_fixture(paired=True, transpose=True)
        self.assertNotEqual(obj.dataflow.coordinate_component('acc'), obj.dataflow.coordinate_component('acc2'))
        self.assertTrue(any(next(op for op in spec['operations'] if op['id'] == 'dot')['results'] == ['#replica'] and
                            next(op for op in spec['operations'] if op['id'] == 'dot2')['results'] == ['#base']
                            for spec, _ in obj.iter_specifications()))

    def test_byte_memory_views_preserve_compute_reduction_and_terminal_mode(self):
        obj = matrix_fixture(byte_frontier=True); found = set()
        for spec, family in obj.iter_specifications():
            ops = {op['id']: op for op in spec['operations']}
            if ops['dot']['results'] != ['#alt'] or 'matrix-byte-' not in family: continue
            self.assertEqual(ops['reduce']['results'], ['#slice_alt'])
            self.assertIn(ops['packed']['results'][0], ('#byte-local', '#byte-warp'))
            if 'canonical-output' in family: self.assertEqual(ops['store']['operands'][1], '#canonical')
            else: self.assertEqual(ops['store']['operands'][1], '#slice_alt')
            found.add(ops['packed']['results'][0])
        self.assertEqual(found, {'#byte-local', '#byte-warp'})

    def test_late_matrix_keeps_joint_io_modes_and_adapts_reduction(self):
        obj = matrix_fixture(late=True, byte_frontier=True); canonical = natural = False
        for spec, family in obj.iter_specifications():
            ops = {op['id']: op for op in spec['operations']}
            if ops['dot']['results'] != ['#alt']: continue
            self.assertTrue(family.startswith('post-pipeline:'))
            self.assertEqual(ops['reduce']['results'], ['#slice_alt'])
            self.assertEqual(ops['index']['results'], ['#index'])
            if 'canonical-output' in family:
                canonical = True; self.assertEqual(ops['store']['operands'][1], '#canonical')
            if 'natural-output' in family:
                natural = True; self.assertEqual(ops['store']['operands'][1], '#slice_alt')
        self.assertTrue(canonical and natural)

    def test_late_instruction_finite_domain_keeps_policy_distinct_from_actual_owner(self):
        early = matrix_fixture()
        early.interface_matrix_available = True
        plans = list(early.iter_specifications())
        self.assertEqual(plans[0][0], early.baseline)
        self.assertTrue(all(recipe.startswith('planning-baseline') for _, recipe in plans))
        self.assertNotIn('index', early.facts.matrix_region)
        claims = early.facts.owners('index', 'source-domain')
        self.assertTrue(claims)
        self.assertTrue(all(claim.scope == 'v35-kernel-policy' and not claim.replacement_available for claim in claims))
        late = matrix_fixture(late=True)
        late.interface_matrix_available = True
        self.assertTrue(list(late.iter_specifications()))


if __name__ == '__main__': unittest.main()

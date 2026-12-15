import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
space_mod = importlib.import_module(PACKAGE_NAME + '.candidate_space')
prop = importlib.import_module(PACKAGE_NAME + '.propagation')


def port(value, shape=(64,), encoding='#base', *, tensor=True, pointer_space=None):
    result = {'tensor': tensor, 'value_id': value, 'encoding': encoding,
              'shape': list(shape), 'candidates': []}
    if pointer_space is not None:
        result['pointer_address_space'] = pointer_space
    return result


def graph(operations):
    return {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936',
            'wave_size': 64, 'num_warps': 4, 'module_fingerprint': 'x' * 64,
            'layout_links': [], 'operations': operations}


class StructuralRuleTests(unittest.TestCase):
    def make_space(self, catalog):
        obj = object.__new__(space_mod.LocalCandidateSpace)
        obj.catalog = catalog
        obj.graph = prop.GraphIndex(catalog)
        obj._producer_load_cache = {}
        obj._producer_memory_cache = {}
        return obj

    def test_mma_load_and_asymmetric_access_are_ssa_features(self):
        catalog = graph([
            {'id': 'la', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [port('pa', pointer_space=1)], 'results': [port('a')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'lb', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [port('pb', pointer_space=1)], 'results': [port('b')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'dot', 'name': 'tt.dot', 'kind': 'coupled-compute',
             'operands': [port('a', shape=(16, 32)), port('b', shape=(32, 16))],
             'results': [port('c', shape=(16, 16))],
             'semantic_roles': {'mma-result': [{'side': 'result', 'index': 0}]}},
        ])
        space = self.make_space(catalog)
        rules, summary = space._detect_structures()
        self.assertIn(('mma-load-survivor', ('la', 'lb')), rules['dot'])
        self.assertEqual(summary['mma-load'], 1)
        self.assertEqual(summary['asymmetric-access'], 0)  # Two loads are not access evidence.

    def test_reduction_gather_both_directions_share_one_frontier(self):
        catalog = graph([
            {'id': 'src', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [port('p', pointer_space=1)], 'results': [port('srcv')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'idx', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [port('ip', pointer_space=1)], 'results': [port('idxv')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'gather', 'name': 'tt.gather', 'kind': 'constrained-collective',
             'operands': [port('srcv'), port('idxv')], 'results': [port('gv')]},
            {'id': 'reduce', 'name': 'tt.reduce', 'kind': 'reduction-input',
             'operands': [port('gv')], 'results': [port('rv')],
             'semantic_roles': {
                 'reduce-input': [{'side': 'operand', 'index': 0}],
                 'reduce-result': [{'side': 'result', 'index': 0}],
             }},
            {'id': 'gather2', 'name': 'tt.gather', 'kind': 'constrained-collective',
             'operands': [port('srcv'), port('rv')], 'results': [port('out')]},
        ])
        space = self.make_space(catalog)
        rules, summary = space._detect_structures()
        self.assertIn(('reduction-gather-frontier', ('gather',)), rules['reduce'])
        self.assertIn(('gather-reduction-frontier', ('gather2',)), rules['reduce'])
        self.assertEqual(summary['reduction-gather'], 1)
        self.assertEqual(summary['gather-reduction'], 1)

    def test_transpose_io_pins_only_the_shape_changing_edge(self):
        catalog = graph([
            {'id': 'load', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [port('p', pointer_space=1)], 'results': [port('a')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'trans', 'name': 'tt.trans', 'kind': 'transfer',
             'operands': [port('a', shape=(8, 16))], 'results': [port('b', shape=(16, 8))]},
            {'id': 'store', 'name': 'tt.store', 'kind': 'soft-memory',
             'operands': [port('pout', pointer_space=1), port('b', shape=(16, 8))],
             'results': [],
             'semantic_roles': {'store-value': [{'side': 'operand', 'index': 1}]}},
        ])
        space = self.make_space(catalog)
        rules, summary = space._detect_structures()
        self.assertIn(('transpose-io-frontier', ('trans',)), rules['load'])
        self.assertIn(('transpose-io-frontier', ('trans',)), rules['store'])
        self.assertEqual(summary['transpose-io'], 1)

    def test_extended_motifs_cover_chain_metadata_local_collective_and_fanout(self):
        def typed(value, shape=(16, 16), element_type='f16', bits=16, pointer_space=None):
            p = port(value, shape=shape)
            p['element_type'] = element_type
            p['element_bits'] = bits
            if pointer_space is not None:
                p['pointer_address_space'] = pointer_space
            return p
        catalog = graph([
            {'id': 'payload', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [typed('pp', pointer_space=1)], 'results': [typed('payloadv')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'scale', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [typed('ps', pointer_space=1)], 'results': [typed('scalev', shape=(16, 1), element_type='f32', bits=32)],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'local', 'name': 'ttg.local_load', 'kind': 'soft-memory',
             'operands': [typed('shared', pointer_space=3)], 'results': [typed('localv')],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'dot1', 'name': 'tt.dot', 'kind': 'coupled-compute',
             'operands': [typed('payloadv'), typed('scalev', shape=(16, 1), element_type='f32', bits=32), typed('localv')],
             'results': [typed('dot1v')],
             'semantic_roles': {'mma-result': [{'side': 'result', 'index': 0}]}},
            {'id': 'dot2', 'name': 'tt.dot', 'kind': 'coupled-compute',
             'operands': [typed('dot1v'), typed('payloadv')],
             'results': [typed('dot2v')],
             'semantic_roles': {'mma-result': [{'side': 'result', 'index': 0}]}},
            {'id': 'atomic', 'name': 'tt.atomic_add', 'kind': 'hard-atomic',
             'operands': [typed('dot2v')], 'results': [typed('atomicv')]},
            {'id': 'store0', 'name': 'tt.store', 'kind': 'soft-memory',
             'operands': [typed('out0', pointer_space=1), typed('atomicv')], 'results': [],
             'semantic_roles': {'store-value': [{'side': 'operand', 'index': 1}]}},
            {'id': 'store1', 'name': 'tt.store', 'kind': 'soft-memory',
             'operands': [typed('out1', pointer_space=1), typed('atomicv')], 'results': [],
             'semantic_roles': {'store-value': [{'side': 'operand', 'index': 1}]}},
        ])
        space = self.make_space(catalog)
        rules, summary = space._detect_structures()
        self.assertGreaterEqual(summary['dot-chain'], 1)
        self.assertGreaterEqual(summary['payload-metadata'], 1)
        self.assertGreaterEqual(summary['local-compute'], 1)
        self.assertGreaterEqual(summary['collective-boundary'], 1)
        self.assertEqual(summary['fanout-sink'], 0)  # Do not walk backwards through atomic.
        self.assertTrue(any(family == 'dot-chain-frontier' for family, _ in rules['dot1']))
        self.assertTrue(any(family == 'payload-metadata-frontier' for family, _ in rules['dot1']))
        self.assertTrue(any(family == 'local-compute-frontier' for family, _ in rules['dot1']))

    def test_gather_stream_frontier_separates_index_and_payload_roots(self):
        data = port('data'); data['element_type'] = 'f16'; data['element_bits'] = 16
        index = port('index'); index['element_type'] = 'i32'; index['element_bits'] = 32
        catalog = graph([
            {'id': 'data_load', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [port('dp', pointer_space=1)], 'results': [data],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'index_load', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [port('ip', pointer_space=1)], 'results': [index],
             'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}},
            {'id': 'gather', 'name': 'tt.gather', 'kind': 'constrained-collective',
             'operands': [data, index], 'results': [port('gathered')]},
        ])
        space = self.make_space(catalog)
        rules, summary = space._detect_structures()
        self.assertEqual(summary['gather-stream'], 1)
        self.assertIn(('gather-stream-frontier', ('gather', 'index_load')), rules['data_load'])
        self.assertIn(('gather-stream-frontier', ('gather', 'data_load')), rules['index_load'])

    def test_preserve_operations_is_an_explicit_frontier(self):
        catalog = graph([
            {'id': 'root', 'name': 'tt.load', 'kind': 'soft-memory',
             'operands': [port('p', pointer_space=1)], 'results': [port('v')]},
            {'id': 'edge', 'name': 'tt.trans', 'kind': 'transfer',
             'operands': [port('v')], 'results': [port('w')]},
        ])
        def infer(operation, side, index, encoding):
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': operation, 'operands': [encoding],
                                        'results': [encoding]}]}
        result = prop.derive_complete_plan(
            catalog, prop.InferenceMemo(infer), ('root', 'result', 0, '#new'),
            policy=prop.PropagationPolicy(preserve_operations=('edge',)))
        ops = {op['id']: op for op in result.specification['operations']}
        self.assertEqual(ops['root']['results'], ['#new'])
        self.assertEqual(ops['edge']['operands'], ['#base'])
        self.assertTrue(result.boundary_conversions)


if __name__ == '__main__':
    unittest.main()

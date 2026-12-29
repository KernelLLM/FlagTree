"""Complete packing endpoint combinations and the source-family boundary."""
import importlib
import unittest
from _support import PACKAGE_NAME, load_package

load_package()
space = importlib.import_module(PACKAGE_NAME + '.candidate_space')
propagation = importlib.import_module(PACKAGE_NAME + '.propagation')


def packing_graph(mode='all'):
    def port(value, encoding='#base'):
        return {'tensor': True, 'value_id': value, 'shape': [1024], 'encoding': encoding,
                'element_type': 'f32', 'element_bits': 32, 'candidates': [
                    {'encoding': '#field', 'family': 'memory-register-group-16'},
                    {'encoding': '#transaction', 'family': 'memory-register-group-4'},
                    {'encoding': '#half', 'family': 'memory-register-group-8'}]}
    operations = []
    groups = []
    for i in range(2):
        operations.append({'id': 'load' + str(i), 'name': 'tt.load', 'kind': 'soft-memory',
                           'operands': [port('p' + str(i))], 'results': [port('x' + str(i))],
                           'packing_ids': ['group' + str(i)],
                           'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}})
        groups.append({'tag': 'hcu.layout.packing.group' + str(i), 'kind': 'load',
                       'field_count': 16, 'token_extent': 64})
    operations += [
        {'id': 'compute', 'name': 'arith.addf', 'kind': 'transfer',
         'operands': [port('x0'), port('x1')], 'results': [port('y')]},
        {'id': 'store', 'name': 'tt.store', 'kind': 'soft-memory', 'packing_ids': ['group2'],
         'operands': [port('out'), port('y')], 'results': [],
         'semantic_roles': {'store-value': [{'side': 'operand', 'index': 1}]}},
    ]
    groups.append({'tag': 'hcu.layout.packing.group2', 'kind': 'store',
                   'field_count': 16, 'token_extent': 64})
    if mode == 'inputs':
        groups.pop(); operations[-1].pop('packing_ids')
    catalog = {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936', 'num_warps': 1,
               'wave_size': 64, 'module_fingerprint': 'packed', 'layout_links': [],
               'operations': operations, 'structural_mode': mode, 'structural_proof': {'groups': groups}}
    def infer(op, side, index, encoding):
        node = next(x for x in operations if x['id'] == op)
        return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                'configurations': [{'id': op, 'operands': [encoding] * len(node['operands']),
                                    'results': [encoding] * len(node['results'])}]}
    memo = propagation.InferenceMemo(infer)
    closure = propagation.close_layout_candidates(catalog, memo, domain_cap=None)
    return space.LocalCandidateSpace(catalog, closure, memo)


class ExperienceFrontierTests(unittest.TestCase):
    def test_field_inputs_and_transaction_output_coexist_in_one_complete_plan(self):
        candidate_space = packing_graph()
        plans = [spec for spec, _ in candidate_space.iter_specifications()]
        def has_output(encoding):
            for spec in plans:
                ops = {op['id']: op for op in spec['operations']}
                if all(ops['load' + str(i)]['results'] == ['#field'] for i in range(2)) and \
                        ops['store']['operands'][1] == encoding:
                    return True
            return False
        self.assertTrue(has_output('#transaction'))
        self.assertTrue(has_output('#base'))
        self.assertTrue(has_output('#field'))
        self.assertLess(len(plans), 12)  # Templates, not the three-port product.

    def test_packing_corridor_omits_unmotivated_generic_grains(self):
        candidate_space = packing_graph()
        self.assertFalse(any(root[3] == '#half' for root, _ in candidate_space.roots))
        self.assertFalse(any(root[0].startswith('load') and root[3] == '#transaction'
                             for root, _ in candidate_space.roots))
        self.assertTrue(candidate_space.statistics['source_family_omissions'])

    def test_half_field_neighbour_keeps_original_output(self):
        candidate_space = packing_graph('inputs')
        found = []
        for spec, family in candidate_space.iter_specifications():
            ops = {op['id']: op for op in spec['operations']}
            if all(ops['load' + str(i)]['results'] == ['#half'] for i in range(2)):
                found.append(ops['store']['operands'][1])
        self.assertEqual(found, ['#base'])

    def test_terminal_projection_pins_other_anchors(self):
        candidate_space = packing_graph()
        root = ('store', 'operand', 1, '#compact')
        candidate_space.root_recipes[root] = {'guided-terminal-projection-compact:soft-memory:0:operand:1'}
        intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
        candidate_space.source_intents[root] = {intents.SourceIntent(root, intents.adapt_family('guided-terminal-projection-compact'), native_family='guided-terminal-projection-compact')}
        policies = candidate_space._cohort_policies([root])
        self.assertEqual(len(policies), 1)
        self.assertTrue(policies[0][1].preserve_other_anchors)

    def test_canonical_index_frontier_survives_a_baseline_seed_alias(self):
        candidate_space = packing_graph()
        load = candidate_space.catalog['operations'][0]
        load['results'][0]['index_canonical'] = '#base'
        specification = propagation.clone_specification(candidate_space.baseline)
        specification['operations'][0]['results'][0] = '#field'
        restored = candidate_space._coalesced_index_frontier(specification)
        self.assertEqual(restored['operations'][0]['results'], ['#base'])
        self.assertEqual(specification['operations'][0]['results'], ['#field'])

    def test_joint_field_templates_do_not_multiply_metadata_ownership(self):
        candidate_space = packing_graph()
        # A metadata frontier is independently available, but must not create
        # field-load x index-layout combinations around every joint template.
        candidate_space.catalog['operations'][0]['results'][0]['index_canonical'] = '#half'
        plans = [spec for spec, _ in candidate_space.iter_specifications()]
        metadata_changes = [spec for spec in plans if spec['operations'][0]['results'] == ['#half']]
        self.assertEqual(len(metadata_changes), 1)
        self.assertNotEqual(metadata_changes[0]['operations'][1]['results'], ['#field'])
        self.assertTrue(any(spec['operations'][0]['results'] == ['#field'] and
                            spec['operations'][1]['results'] == ['#field'] for spec in plans))

    def test_replicated_warp_neighbour_keeps_other_anchors(self):
        candidate_space = packing_graph()
        root = ('compute', 'result', 0, '#replicated')
        candidate_space.root_recipes[root] = {'mma-replication-warp-step:coupled-compute:0:result:0'}
        intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
        candidate_space.source_intents[root] = {intents.SourceIntent(root, intents.adapt_family('mma-replication-warp-step'), native_family='mma-replication-warp-step')}
        policies = candidate_space._policies_for_root(root)
        self.assertEqual(len(policies), 1)
        self.assertTrue(policies[0][1].preserve_other_anchors)

    def test_matrix_source_keeps_joint_interfaces_without_frontier_subsets(self):
        candidate_space = packing_graph()
        root = ('compute', 'result', 0, '#matrix')
        candidate_space.root_recipes[root] = {'mma-load-balanced:coupled-compute:0:result:0'}
        intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
        candidate_space.source_intents[root] = {intents.SourceIntent(root, intents.adapt_family('mma-load-balanced'), native_family='mma-load-balanced')}
        candidate_space.structural_rules['compute'] = [
            ('mma-load-survivor', ('load0', 'load1')),
            ('dot-chain-frontier', ('next-dot',)),
            ('local-compute-frontier', ('shared',)),
        ]
        policies = candidate_space._policies_for_root(root)
        self.assertEqual(len(policies), 2)
        self.assertFalse(policies[0][1].preserve_operations)
        self.assertEqual(set(policies[1][1].preserve_operations),
                         {'load0', 'load1', 'next-dot', 'shared'})


if __name__ == '__main__':
    unittest.main()

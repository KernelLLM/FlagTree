"""Focused graph/coordination regressions; no model, device or answer corpus."""
import copy
import importlib
import unittest
from _support import PACKAGE_NAME, load_package
from test_structural_candidate_rules import graph, port
load_package()
prop = importlib.import_module(PACKAGE_NAME + '.propagation')
spaces = importlib.import_module(PACKAGE_NAME + '.candidate_space')
flow_mod = importlib.import_module(PACKAGE_NAME + '.structural_graph')


def load(name, value, **kw):
    p = port(value, **kw)
    p.update(element_type='f16', element_bits=16)
    return {'id': name, 'name': 'tt.load', 'kind': 'soft-memory',
            'operands': [port(name + '_ptr', pointer_space=1)], 'results': [p],
            'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}}


def store(name, value):
    return {'id': name, 'name': 'tt.store', 'kind': 'soft-memory',
            'operands': [port(name + '_ptr', pointer_space=1), port(value)], 'results': [],
            'semantic_roles': {'store-value': [{'side': 'operand', 'index': 1}]}}


def transfer(name, source, result, opname='arith.addf'):
    return {'id': name, 'name': opname, 'kind': 'transfer',
            'operands': [port(source)], 'results': [port(result)]}


def space(ops, **extra):
    obj = object.__new__(spaces.LocalCandidateSpace)
    obj.catalog = graph(ops); obj.catalog.update(extra)
    obj.graph = prop.GraphIndex(obj.catalog)
    obj._producer_load_cache = {}
    obj._producer_memory_cache = {}
    obj.ownership = flow_mod.compute_ownership(obj.catalog, obj.graph)
    facts = importlib.import_module(PACKAGE_NAME + '.candidate_regions')
    obj.facts = facts.CandidateFacts(obj.catalog, obj.graph, obj.ownership)
    return obj


class StructuralDataflowTests(unittest.TestCase):
    def test_long_real_ssa_path_has_no_24_or_64_node_cutoff(self):
        ops = [load('load', 'v0')]
        ops += [transfer('cast' + str(i), 'v' + str(i), 'v' + str(i+1)) for i in range(100)]
        obj = space(ops)
        self.assertEqual(obj._producer_loads('v100'), ('load',))

    def test_unknown_boundary_is_not_transparent(self):
        unknown = transfer('unknown', 'v', 'out', 'custom.side_effect')
        unknown['kind'] = 'boundary'
        obj = space([load('load', 'v'), unknown])
        self.assertEqual(obj._producer_loads('out'), ())
        self.assertTrue(obj.dataflow.unknown_boundaries)

    def test_scf_directed_fields_are_followed_without_crossing_initializers(self):
        loop = {'id': 'loop', 'name': 'scf.for', 'kind': 'boundary',
                'operands': [port('init')], 'results': [port('loop.result0')]}
        body = transfer('body', 'loop.region0.block0.arg1', 'yielded')
        obj = space([load('init_load', 'init'), load('other', 'unrelated'), loop, body],
                    control_dataflow=[['init', 'loop.region0.block0.arg1'],
                                      ['yielded', 'loop.region0.block0.arg1'],
                                      ['yielded', 'loop.result0']])
        self.assertEqual(obj._producer_loads('loop.result0'), ('init_load',))
        self.assertEqual(obj._producer_loads('init'), ('init_load',))
        self.assertNotEqual(obj.dataflow.component('unrelated'), obj.dataflow.component('init'))

    def test_load_count_is_not_row_column_access_proof(self):
        a, b = load('a', 'av'), load('b', 'bv')
        dot = {'id': 'dot', 'name': 'tt.dot', 'kind': 'coupled-compute',
               'operands': [port('av'), port('bv')], 'results': [port('c')],
               'semantic_roles': {'mma-result': [{'side': 'result', 'index': 0}]}}
        for access, expected in [({}, 0), ({'shape': [16, 32], 'contiguity': [16, 1]}, 1)]:
            a['memory_access'] = {'shape': [16, 32], 'contiguity': [1, 32]}
            b['memory_access'] = access
            _, counts = space([a, b, dot])._detect_structures()
            self.assertEqual(counts['asymmetric-access'], expected)

    def test_casts_do_not_erase_source_metadata_signature(self):
        a, b = load('payload', 'av'), load('scale', 'bv')
        b['results'][0].update(element_type='f32', element_bits=32)
        cast = transfer('cast', 'bv', 'cv', 'arith.truncf')
        dot = {'id': 'dot', 'name': 'tt.dot', 'kind': 'coupled-compute',
               'operands': [dict(port('av'), element_bits=16, element_type='f16'),
                            dict(port('cv'), element_bits=16, element_type='f16')],
               'results': [port('d')]}
        _, counts = space([a, b, cast, dot])._detect_structures()
        self.assertEqual(counts['payload-metadata'], 1)

    def test_dead_transpose_branch_does_not_label_direct_store(self):
        trans = transfer('trans', 'v', 'unused', 'tt.trans')
        trans['attributes'] = {'order': 'array<i32: 1, 0>'}
        obj = space([load('load', 'v'), trans, store('store', 'v')])
        _, counts = obj._detect_structures()
        self.assertEqual(counts['transpose-io'], 0)
        trans['attributes'] = {'order': 'array<i32: 0, 1>'}
        _, counts = space([load('load', 'v'), trans, store('store', 'unused')])._detect_structures()
        self.assertEqual(counts['transpose-io'], 0)

    def test_shape_path_through_arithmetic_and_indirect_fanout(self):
        trans = transfer('trans', 'v', 't', 'tt.trans')
        obj = space([load('load', 'v'), trans, transfer('cast', 't', 'c'),
                     store('s0', 'c'), store('s1', 'c')])
        rules, counts = obj._detect_structures()
        self.assertEqual(counts['transpose-io'], 1)
        self.assertEqual(counts['fanout-sink'], 1)
        self.assertIn(('transpose-io-frontier', ('trans',)), rules['s1'])

    def test_store_pointer_and_mask_are_not_payload_fanout(self):
        s = store('s', 'other')
        s['operands'][0] = port('v', pointer_space=1)
        obj = space([load('load', 'v'), store('real', 'v'), s])
        self.assertEqual(obj._detect_structures()[1]['fanout-sink'], 0)

    def test_equal_shapes_in_scalar_separated_phases_do_not_cohere(self):
        a, b = load('a', 'av'), load('b', 'bv')
        reduce = {'id': 'r', 'name': 'tt.reduce', 'kind': 'reduction-input',
                  'operands': [port('av')], 'results': [port('scalar', tensor=False)]}
        use = transfer('use', 'bv', 'out')
        use['operands'].append(port('scalar', tensor=False))
        obj = space([a, b, reduce, use])
        self.assertNotEqual(obj.dataflow.component('av'), obj.dataflow.component('bv'))

    def test_co_producer_grains_are_zipped_not_cartesian(self):
        obj = space([load('a', 'av'), load('b', 'bv')])
        obj.late_pipeline = False; obj.statistics = {'co_producer_proposals': 0}
        obj.structural_cohorts = [(('a', 'b'), ('dot',))]
        obj.roots = []; obj.root_recipes = {}; obj.source_intents = {}
        for width in (1, 2, 4, 8, 16):
            for name in ('a', 'b'):
                r = (name, 'result', 0, '#' + name + str(width))
                family = 'memory-register-group-' + str(width) + ':soft-memory:0:result:0'
                obj.roots.append((r, family)); obj.root_recipes[r] = {family}
                from importlib import import_module
                intents = import_module(PACKAGE_NAME + '.candidate_intents')
                obj.source_intents[r] = {intents.adapt_source(obj.graph.operations[name], obj.graph.port(*r[:3]), r, 'memory-register-group-' + str(width))}
        proposals = list(obj._joint_producer_roots())
        self.assertEqual(len(proposals), 5)  # not 5 x 5
        for root, peers, _, policies in proposals:
            self.assertEqual(root[3][2:], peers[0][3][2:])
            self.assertEqual(policies[0][1].preserve_operations, ('dot',))

    def test_policy_aliases_survive_effective_boundary_deduplication(self):
        obj = space([load('a', 'av')]); obj.statistics = {'equivalent_policies': 0}
        policies = [('all', prop.PropagationPolicy()),
                    ('loads', prop.PropagationPolicy(preserve_global_loads=True))]
        groups = obj._distinct_policies(policies, [('a', 'result', 0, '#x')])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][0], ('all', 'loads'))


if __name__ == '__main__':
    unittest.main()

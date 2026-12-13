"""Focused candidate-rule invariants, without model/bootstrap/GPU dependencies."""
import copy
import importlib
import importlib.util
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

NAME = '_hcu_candidate_rules_under_test'
ROOT = Path(__file__).resolve().parents[3] / 'backend/layout_search'
if NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(NAME, ROOT / '__init__.py', submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[NAME] = module
    spec.loader.exec_module(module)
p = importlib.import_module(NAME + '.physical_layout')
c = importlib.import_module(NAME + '.contracts')


def physical():
    return {'register': [[1]], 'lane': [[2], [4], [8], [16], [32], [64]],
            'warp': [[128], [0]], 'block': []}


def catalog():
    port = {'tensor': True, 'shape': [256], 'element_type': 'f32', 'encoding': '#blocked',
            'encoding_kind': 'blocked', 'physical': physical(), 'value_id': 'value',
            'candidates': [{'encoding': '#linear', 'encoding_kind': 'linear',
                            'physical': physical(), 'family': 'equivalent-linear'}]}
    return {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936', 'wave_size': 64,
            'num_warps': 4, 'module_fingerprint': 'same-module', 'layout_links': [],
            'operations': [{'id': 'load', 'name': 'tt.load', 'kind': 'soft-memory',
                'operands': [], 'results': [port],
                'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}}]}


class PhysicalKeyTests(unittest.TestCase):
    def test_local_interning_preserves_full_key_equality(self):
        cat = catalog()
        changed = copy.deepcopy(physical()); changed['lane'][:2] = reversed(changed['lane'][:2])
        replicated = copy.deepcopy(physical()); replicated['warp'].append([0])
        port = cat['operations'][0]['results'][0]
        port['candidates'].extend([
            dict(encoding='#swapped', encoding_kind='linear', physical=changed, family='ordered'),
            dict(encoding='#replicated', encoding_kind='linear', physical=replicated, family='replica')])
        transfer = copy.deepcopy(cat['operations'][0]); transfer.update(id='transfer', name='arith.addf', kind='transfer')
        transfer['results'][0]['value_id'] = 'transfer-value'; cat['operations'].append(transfer)
        baseline = importlib.import_module(NAME + '.native').baseline_materialization(cat)
        index = p.PhysicalLayoutIndex(cat)
        values = []
        for encoding in ('#blocked', '#linear', '#swapped', '#replicated', '#unknown'):
            for other in ('#blocked', '#unknown-transfer'):
                for waves in (2, 4):
                    spec = copy.deepcopy(baseline); spec['num_warps'] = waves
                    spec['operations'][0]['results'][0] = encoding
                    spec['operations'][1]['results'][0] = other
                    values.append((index.specification_key(spec), index.local_specification_key(spec)))
        for left in values:
            for right in values:
                self.assertEqual(left[0] == right[0], left[1] == right[1])
        other_index = p.PhysicalLayoutIndex(cat)
        self.assertNotEqual(index.local_specification_key(baseline), other_index.local_specification_key(baseline))

    def test_equivalent_plain_encodings_have_same_request_key(self):
        index = p.PhysicalLayoutIndex(catalog())
        self.assertEqual(index.request_key(('load', 'result', 0, '#blocked')),
                         index.request_key(('load', 'result', 0, '#linear')))

    def test_basis_order_and_zero_multiplicity_are_not_normalized(self):
        original = physical()
        swapped = copy.deepcopy(original); swapped['lane'][:2] = reversed(swapped['lane'][:2])
        shortened = copy.deepcopy(original); shortened['warp'].pop()
        self.assertNotEqual(p.ordered_physical_key([256], original), p.ordered_physical_key([256], swapped))
        self.assertNotEqual(p.ordered_physical_key([256], original), p.ordered_physical_key([256], shortened))

    def test_shape_and_execution_topology_remain_part_of_identity(self):
        from importlib import import_module
        baseline = import_module(NAME + '.native').baseline_materialization(catalog())
        index = p.PhysicalLayoutIndex(catalog())
        other = copy.deepcopy(baseline); other['num_warps'] = 2
        self.assertNotEqual(index.specification_key(baseline), index.specification_key(other))
        self.assertNotEqual(p.ordered_physical_key([256], physical()), p.ordered_physical_key([128], physical()))

    def test_unknown_encoding_does_not_borrow_another_shapes_evidence(self):
        index = p.PhysicalLayoutIndex(catalog())
        port = dict(catalog()['operations'][0]['results'][0], shape=[512])
        self.assertEqual(index.port_key(port, '#linear'), ('encoding', '#linear'))

    def test_coupled_slice_or_mma_is_not_erased_by_plain_mapping(self):
        cat = catalog(); cat['operations'][0]['results'][0]['candidates'][0]['encoding_kind'] = 'slice'
        index = p.PhysicalLayoutIndex(cat)
        self.assertNotEqual(index.request_key(('load', 'result', 0, '#blocked')),
                            index.request_key(('load', 'result', 0, '#linear')))

    def test_rank_zero_mapping_keeps_execution_resource_replication(self):
        scalar = {'register': [], 'lane': [[] for _ in range(6)], 'warp': [[], []], 'block': []}
        fewer = copy.deepcopy(scalar); fewer['warp'].pop()
        self.assertNotEqual(p.ordered_physical_key([], scalar), p.ordered_physical_key([], fewer))

    def test_malformed_and_conflicting_native_evidence_fails_closed(self):
        for broken in ({'lane': []}, dict(physical(), lane=[[1, 0]])):
            with self.assertRaises(c.ContractError): p.ordered_physical_key([256], broken)
        cat = catalog()
        cat['operations'][0]['results'][0]['candidates'].append({
            'encoding': '#linear', 'encoding_kind': 'linear', 'physical': dict(physical(), warp=[[0], [128]])})
        with self.assertRaises(c.ContractError): p.PhysicalLayoutIndex(cat)

    def test_physical_root_aliases_preserve_all_generation_recipes(self):
        prop = importlib.import_module(NAME + '.propagation')
        space_module = importlib.import_module(NAME + '.candidate_space')
        cat = catalog()
        def infer(op, side, index, encoding):
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': op, 'operands': [], 'results': [encoding]}]}
        memo = prop.InferenceMemo(infer)
        closure = prop.close_layout_candidates(cat, memo, domain_cap=None)
        space = space_module.LocalCandidateSpace(cat, closure, memo)
        # The ordered basis proves physical equality after propagation.
        # The two encodings can still have different native relations.
        self.assertEqual({root[-1] for root, _ in space.roots}, {'#blocked', '#linear'})
        self.assertEqual(space.statistics['equivalent_roots'], 0)
        self.assertEqual(sum(map(len, space.root_recipes.values())), 2)
        plans = list(space.iter_specifications())
        self.assertEqual(len(plans), 1)
        aliases = space.recipe_aliases[c.identity(plans[0][0])]
        self.assertTrue(any('equivalent-linear' in x for x in aliases))

    def test_structured_seeds_form_one_cohort_not_independent_anchor_product(self):
        prop = importlib.import_module(NAME + '.propagation')
        spaces = importlib.import_module(NAME + '.candidate_space')
        cat = catalog()
        first = cat['operations'][0]
        candidate = first['results'][0]['candidates'][0]
        candidate['family'] = 'guided-resource-lane-endpoint-exchange'
        candidate['physical']['lane'].reverse()
        second = copy.deepcopy(first); second['id'] = 'other-load'
        second['results'][0]['value_id'] = 'other-value'
        # A real shared tensor consumer, not equal shapes alone, joins the
        # ownership corridor. Native inference still owns legality.
        cat['operations'].append(second)
        cat['operations'].append({'id': 'add', 'name': 'arith.addf', 'kind': 'transfer',
            'operands': [copy.deepcopy(first['results'][0]), copy.deepcopy(second['results'][0])],
            'results': [dict(copy.deepcopy(first['results'][0]), value_id='sum', candidates=[])]})
        def infer(op, side, index, encoding):
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': op, 'operands': [encoding] * len(next(x for x in cat['operations'] if x['id'] == op)['operands']), 'results': [encoding]}]}
        memo = prop.InferenceMemo(infer)
        closure = prop.close_layout_candidates(cat, memo, domain_cap=None)
        space = spaces.LocalCandidateSpace(cat, closure, memo)
        plans = list(space.iter_specifications())
        self.assertEqual(len(plans), 2)
        self.assertTrue(all(op['results'] == ['#linear'] for op in plans[1][0]['operations']))
        self.assertEqual(space.statistics['coherent_cohorts'], 1)
        self.assertEqual(space.statistics['coherent_roots'], 2)
        aliases = space.recipe_aliases[c.identity(plans[1][0])]
        self.assertTrue(any(':soft-memory:0:' in x for x in aliases))
        self.assertTrue(any(':soft-memory:1:' in x for x in aliases))
        self.assertTrue(all(':coherent:' in x for x in aliases))

    def test_natural_memory_roots_share_only_proven_typed_storage(self):
        prop = importlib.import_module(NAME + '.propagation')
        spaces = importlib.import_module(NAME + '.candidate_space')
        for shared in (True, False):
            with self.subTest(shared=shared):
                cat = catalog()
                first = cat['operations'][0]
                first['results'][0]['candidates'] = []
                second = copy.deepcopy(first); second['id'] = 'other-load'
                cat['operations'].append(second)
                for i, op in enumerate(cat['operations']):
                    root = 0 if shared else i
                    result = op['results'][0]; result['value_id'] = 'data' + str(i)
                    result['source_roots'] = [root]
                    pointer = copy.deepcopy(result)
                    pointer.update(element_type='!tt.ptr<f32>', value_id='pointer' + str(i))
                    op['operands'] = [pointer]
                    op['semantic_roles']['address'] = [{'side': 'operand', 'index': 0}]
                def infer(op, side, index, encoding):
                    return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                            'configurations': [{'id': op, 'operands': [encoding], 'results': [encoding]}]}
                memo = prop.InferenceMemo(infer)
                closure = prop.close_layout_candidates(cat, memo, domain_cap=None)
                space = spaces.LocalCandidateSpace(cat, closure, memo)
                with patch.object(spaces, 'derive_complete_plan', wraps=prop.derive_complete_plan) as derive:
                    list(space.iter_specifications())
                # Typed ABI-storage copies coordinate a complete transport
                # profile without becoming a value/physical equivalence.
                self.assertEqual(derive.call_count, 1 if shared else 2)
                self.assertEqual(space.statistics['natural_memory_cohorts'], 0)
                self.assertTrue(all(len(call.kwargs['additional_roots']) == (1 if shared else 0)
                                    for call in derive.call_args_list))

    def test_models_not_loaded_by_candidate_rules_or_frontend(self):
        import subprocess
        script="import importlib.util,sys;from pathlib import Path;root=Path(sys.argv[1]);"            "spec=importlib.util.spec_from_file_location('_isolated_layout',root/'__init__.py',submodule_search_locations=[str(root)]);"            "module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module);"            "import _isolated_layout.frontend;assert not any(n.startswith('cost_model_ttgir') or n.endswith('.model_adapter') for n in sys.modules)"
        result=subprocess.run([sys.executable,'-B','-c',script,str(Path(sys.modules[NAME].__file__).parent)],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr[-2000:])


if __name__ == '__main__': unittest.main()

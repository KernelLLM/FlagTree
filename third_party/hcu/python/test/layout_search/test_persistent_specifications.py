import importlib
import json
import unittest

from _support import PACKAGE_NAME, load_package

load_package()
p = importlib.import_module(PACKAGE_NAME + '.propagation')
c = importlib.import_module(PACKAGE_NAME + '.contracts')
physical = importlib.import_module(PACKAGE_NAME + '.physical_layout')
from test_candidate_collection import fixture


class PersistentSpecificationTests(unittest.TestCase):
    def test_seed_keeps_assignment_edits_private_and_tracks_changed_bases(self):
        catalog, _, _ = fixture(3)
        graph = p.GraphIndex(catalog)
        canonical = graph.canonical_specification
        first = graph.seed_assignments(canonical)
        second = graph.seed_assignments(canonical)
        original = first.pop('op0')
        self.assertIs(second['op0'], original)
        canonical['operations'][0]['operands'][0] = '#changed'
        fresh = graph.seed_assignments(canonical)
        self.assertEqual(fresh['op0']['operands'], ['#changed'])
        self.assertEqual(original['operands'], ['#base'])
        alternate = p.clone_specification(canonical)
        alternate['operations'][0]['extra'] = {'items': [1]}
        foreign = graph.seed_assignments(alternate)
        foreign['op0']['extra']['items'].append(2)
        self.assertEqual(alternate['operations'][0]['extra']['items'], [1])

    def test_shared_and_legacy_results_have_identical_complete_contracts(self):
        catalog, memo, _ = fixture(4)
        graph = p.GraphIndex(catalog)
        for encoding in ('#base', '#new'):
            for index in range(4):
                root = ('op%d' % index, 'result', 0, encoding)
                mutable = p.derive_complete_plan(catalog, memo, root, graph=graph)
                shared = p.derive_complete_plan(catalog, memo, root, graph=graph, share_immutable=True)
                self.assertEqual(shared, mutable)
                self.assertEqual(c.identity(shared.specification), c.identity(mutable.specification))
                self.assertEqual(json.dumps(shared.specification, sort_keys=True),
                                 json.dumps(mutable.specification, sort_keys=True))

    def test_unchanged_assignments_are_shared_and_cannot_corrupt_other_plans(self):
        catalog, memo, _ = fixture(3)
        graph = p.GraphIndex(catalog)
        first = p.derive_complete_plan(catalog, memo, ('op0', 'result', 0, '#new'),
                                      graph=graph, share_immutable=True).specification
        second = p.derive_complete_plan(catalog, memo, ('op1', 'result', 0, '#new'),
                                       graph=graph, share_immutable=True).specification
        self.assertIs(first['operations'][2], second['operations'][2])
        with self.assertRaises(TypeError):
            first['operations'][2]['operands'][0] = '#corrupt'
        with self.assertRaises(TypeError):
            first['operations'][2]['results'] = ['#corrupt']
        private = p.clone_specification(first)
        private['operations'][2]['operands'][0] = '#private'
        self.assertEqual(second['operations'][2]['operands'], ['#base'])
        self.assertEqual(graph.canonical_specification['operations'][2]['operands'], ['#base'])

    def test_exact_identity_reuses_frozen_subtrees_without_changing_schema(self):
        catalog, memo, _ = fixture(3)
        graph = p.GraphIndex(catalog)
        spec = p.derive_complete_plan(catalog, memo, ('op0', 'result', 0, '#new'),
                                     graph=graph, share_immutable=True).specification
        index = physical.PhysicalLayoutIndex(catalog)
        self.assertEqual(index.specification_identity(spec), c.identity(spec))
        self.assertEqual(index.local_specification_key(spec),
                         index.local_specification_key(p.clone_specification(spec)))

    def test_legacy_callers_still_receive_private_mutable_assignments(self):
        catalog, memo, _ = fixture(2)
        spec = p.derive_complete_plan(catalog, memo, ('op0', 'result', 0, '#new')).specification
        spec['operations'][1]['operands'][0] = '#private'
        self.assertEqual(catalog['operations'][1]['operands'][0]['encoding'], '#base')


if __name__ == '__main__':
    unittest.main()

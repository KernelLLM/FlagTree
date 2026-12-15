import importlib
import unittest
from unittest.mock import patch

from _support import PACKAGE_NAME, load_package

load_package()
s = importlib.import_module(PACKAGE_NAME + '.candidate_space')
p = importlib.import_module(PACKAGE_NAME + '.propagation')
from test_candidate_collection import fixture


class ClosedFrontierTests(unittest.TestCase):
    def test_changed_closed_memory_frontier_matches_general_constructor(self):
        catalog, memo, closure = fixture(3)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        requests = [('op0', 'result', 0, '#new'), ('op2', 'result', 0, '#new')]
        expected = p.derive_complete_plan(catalog, memo, requests[0],
            additional_roots=requests[1:],
            policy=p.PropagationPolicy(preserve_operations=('op1',)),
            graph=space.graph, baseline=space.baseline).specification
        with patch.object(s, 'derive_complete_plan', side_effect=AssertionError('unnecessary graph walk')):
            actual = space._replay_frontier(space.baseline, requests, freeze_others=True)
        self.assertEqual(actual, expected)
        self.assertEqual(space.statistics['direct_frozen_frontiers'], 1)
        self.assertEqual(space.baseline['operations'][0]['results'], ['#base'])

    def test_conflicting_root_relations_use_the_general_rejection_path(self):
        catalog, memo, closure = fixture(1)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        requests = [('op0', 'result', 0, '#new'), ('op0', 'result', 0, '#base')]
        self.assertIsNone(space._replay_frontier(space.baseline, requests, freeze_others=True))
        self.assertEqual(space.statistics['direct_frozen_frontiers'], 0)

    def test_complete_unchanged_relations_do_not_rebuild_the_kernel(self):
        catalog, memo, closure = fixture(2)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        requests = [('op0', 'result', 0, '#base'), ('op1', 'result', 0, '#base')]
        with patch.object(s, 'derive_complete_plan', side_effect=AssertionError('unnecessary full replay')):
            result = space._replay_frontier(space.baseline, requests, freeze_others=True)
        self.assertIs(result, space.baseline)
        self.assertEqual(space.statistics['unchanged_frontiers'], 1)

    def test_matching_value_does_not_hide_pointer_or_mask_changes(self):
        catalog, memo, closure = fixture(1)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        spec = p.clone_specification(space.baseline)
        spec['operations'][0]['results'][0] = '#new'
        result = space._replay_frontier(spec, [('op0', 'result', 0, '#new')], freeze_others=True)
        self.assertEqual(result['operations'][0]['operands'], ['#new'])
        self.assertEqual(space.statistics['unchanged_frontiers'], 0)
        self.assertEqual(spec['operations'][0]['operands'], ['#base'])

    def test_closed_frontier_still_checks_control_field_equalities(self):
        catalog, memo, closure = fixture(2)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        spec = p.clone_specification(space.baseline)
        spec['operations'][0]['operands'] = ['#new']
        spec['operations'][0]['results'] = ['#new']
        space.links = (('op0:result:0', 'op1:result:0'),)
        self.assertIsNone(space._replay_frontier(
            spec, [('op0', 'result', 0, '#new')], freeze_others=True))

    def test_port_copies_never_share_mutable_lists_with_native_evidence(self):
        original = {'id': 'op0', 'operands': ['#base', None], 'results': ['#base']}
        private = p.clone_configuration(original)
        private['operands'][0] = '#new'
        private['results'].clear()
        self.assertEqual(original, {'id': 'op0', 'operands': ['#base', None], 'results': ['#base']})


if __name__ == '__main__':
    unittest.main()

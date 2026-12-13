import copy
import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
p = importlib.import_module(PACKAGE_NAME + '.composition')
c = importlib.import_module(PACKAGE_NAME + '.contracts')


class CompositionTests(unittest.TestCase):
    def specification(self, a='#base', b='#base', c='#base'):
        return {'schema': 'hcu-kernel-materialization.v1', 'module_fingerprint': 'snapshot', 'num_warps': 4,
            'block_arguments': {}, 'operations': [{'id': key, 'operands': [value], 'results': [value]}
                                                for key, value in zip(('loadA', 'loadB', 'store'), (a, b, c))]}

    def test_explicit_pins_override_propagation_collateral_in_both_directions(self):
        baseline = self.specification()
        a = self.specification('#A', '#collateral-A')
        b = self.specification('#collateral-B', '#B')
        left = p.PlanIntent(a, {'loadA': a['operations'][0]}, 'load')
        right = p.PlanIntent(b, {'loadB': b['operations'][1]}, 'load')
        before = copy.deepcopy((baseline, a, b))
        for preference in ('left', 'right'):
            result = p.compose_specifications(baseline, left, right,
                {'loadA': 'tt.load', 'loadB': 'tt.load', 'store': 'tt.store'}, prefer=preference)
            self.assertEqual([op['results'] for op in result.specification['operations'][:2]], [['#A'], ['#B']])
        self.assertEqual((baseline, a, b), before)

    def test_baseline_anchor_pins_are_not_lost_as_noop_edits(self):
        baseline = self.specification()
        left = p.PlanIntent(baseline, {'loadA': baseline['operations'][0]}, 'natural')
        variant = self.specification('#collateral', '#B')
        right = p.PlanIntent(variant, {'loadB': variant['operations'][1]}, 'new')
        result = p.compose_specifications(baseline, left, right,
            {'loadA': 'tt.load', 'loadB': 'tt.load', 'store': 'tt.store'})
        self.assertEqual(result.specification['operations'][0]['results'], ['#base'])
        self.assertEqual(result.specification['operations'][1]['results'], ['#B'])

    def test_conflicting_explicit_roots_not_silently_dropped(self):
        base = self.specification(); a = self.specification('#A'); b = self.specification('#B')
        left = p.PlanIntent(a, {'loadA': a['operations'][0]}, 'a')
        right = p.PlanIntent(b, {'loadA': b['operations'][0]}, 'b')
        self.assertIsNone(p.compose_specifications(base, left, right,
            {'loadA': 'tt.load', 'loadB': 'tt.load', 'store': 'tt.store'}))
        foreign = copy.deepcopy(b); foreign['num_warps'] = 8
        with self.assertRaises(c.ContractError):
            p.compose_specifications(base, left, p.PlanIntent(foreign, right.pins, 'foreign'), {})

    def test_third_composition_retains_all_previous_pins(self):
        base = self.specification(); names = {'loadA': 'tt.load', 'loadB': 'tt.load', 'store': 'tt.store'}
        intents = []
        for index, key in enumerate(names):
            spec = self.specification(*['#new' if i == index else '#base' for i in range(3)])
            intents.append(p.PlanIntent(spec, {key: spec['operations'][index]}, key))
        first = p.compose_specifications(base, intents[0], intents[1], names)
        final = p.compose_specifications(base, first, intents[2], names)
        self.assertEqual(set(final.pins), set(names))
        self.assertTrue(all(op['results'] == ['#new'] for op in final.specification['operations']))


if __name__ == '__main__': unittest.main()

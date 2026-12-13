import importlib
import itertools
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package, selection_evidence
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
p = importlib.import_module(PACKAGE_NAME + '.diagnostics.planner')
s = importlib.import_module(PACKAGE_NAME + '.selection')


class JointPlanTests(unittest.TestCase):
    def fixtures(self):
        t = c.TensorSpec('a', (64,), 'f32', (1,), 'shared-storage')
        calls = tuple(c.KernelCall(name, 'callee', ('a',), (1, 1, 1), 'source') for name in ('site0', 'site1'))
        graph = c.OperatorGraph('source', calls, (), ('site0', 'site1'), (t,))
        base = c.KernelPlan('callee', 'cat', c.Topology(4), (c.PortChoice('load', ('#a',), ('#a',)),), ('load',))
        opt = c.KernelPlan('callee', 'cat', c.Topology(4), (c.PortChoice('load', ('#b',), ('#b',)),), ('load',))
        domain = (p.VariantChoice(base, 'baseline'), p.VariantChoice(opt, 'consumer-owned'))
        return graph, base, opt, {'site0': domain, 'site1': domain}

    def test_pool_contains_coordinated_edits_under_tight_budget(self):
        graph, base, opt, domains = self.fixtures()
        pool = p.generate_operator_plans(graph, domains, max_plans=2)
        self.assertEqual(len(pool.plans), 2)
        self.assertTrue(pool.truncated)
        self.assertIn({'site0': opt.id, 'site1': opt.id}, [dict(x.assignments) for x in pool.plans])
        self.assertFalse(pool.uncovered_families)

    def test_small_product_is_complete(self):
        graph, base, opt, domains = self.fixtures()
        pool = p.generate_operator_plans(graph, domains, max_plans=4)
        self.assertEqual(pool.theoretical_product, 4)
        self.assertEqual(len(pool.plans), 4)
        self.assertFalse(pool.truncated)
        for plan in pool.plans: plan.validate(graph, pool.variants)

    def test_complete_joint_prediction_not_local_greedy(self):
        graph, base, opt, domains = self.fixtures()
        pool=p.generate_operator_plans(graph,domains,max_plans=4)
        winner=next(x.id for x in pool.plans if all(v==opt.id for _,v in x.assignments))
        prediction={'schema':'ttgir-selection.v1','selection_strategy':'independent-score',
            'candidate_count':len(pool.plans),'selected_candidate':winner,'best_candidate_set':[winner], 'unjudged_layouts':{}}
        prediction.update(selection_evidence(winner,[winner],[x.id for x in pool.plans]))
        choice=s.select_prediction(tuple(x.id for x in pool.plans),prediction,baseline=pool.plans[0].id)
        self.assertEqual(choice.plan_id,winner)

    def test_no_prediction_means_explicit_complete_baseline(self):
        self.assertEqual(s.select_prediction(('a','b'),None,baseline='b').plan_id,'b')
        self.assertEqual(s.select_prediction(('a','b'),None,baseline='b').status,'fallback_insufficient')

    def test_ties_and_unknown_use_model_representative_without_pairwise_gate(self):
        prediction={'schema':'ttgir-selection.v1','selection_strategy':'independent-score','candidate_count':3,
            'selected_candidate':'b','best_candidate_set':['a','b'],'unjudged_layouts':{'c':{'reason':'missing'}}}
        prediction.update(selection_evidence('b',['a','b'],('a','b','c')))
        choice=s.select_prediction(('a','b','c'),prediction,baseline='a')
        self.assertEqual(choice.plan_id,'b');self.assertEqual(choice.unjudged_layouts,('c',))

    def test_foreign_or_incomplete_prediction_rejected(self):
        prediction={'schema':'ttgir-selection.v1','selection_strategy':'independent-score','candidate_count':2,
            'selected_candidate':'foreign','best_candidate_set':['foreign'],'unjudged_layouts':{}}
        with self.assertRaises(c.ContractError):s.select_prediction(('a','b'),prediction,baseline='a')

    def test_new_topologies_not_starved_by_the_original_family(self):
        from dataclasses import replace
        graph, base, opt, _ = self.fixtures()
        originals = tuple(p.VariantChoice(replace(opt, compilation_identity='original-%d' % i), 'a-original') for i in range(8))
        new_wave = p.VariantChoice(replace(opt, topology=c.Topology(1)), 'z-new-topology')
        domain = (p.VariantChoice(base, 'baseline'),) + originals + (new_wave,)
        pool = p.generate_operator_plans(graph, {'site0': domain, 'site1': domain}, max_plans=3)
        self.assertIn({'site0': new_wave.plan.id, 'site1': new_wave.plan.id}, [dict(plan.assignments) for plan in pool.plans])
        self.assertNotIn('z-new-topology', pool.uncovered_families)

    def test_large_domains_never_construct_plans_after_the_generation_budget(self):
        from dataclasses import replace
        graph, base, opt, _ = self.fixtures()
        variants = tuple(p.VariantChoice(replace(opt, compilation_identity=str(i)), 'coordinated')
                         for i in range(1000))
        domain = (p.VariantChoice(base, 'baseline'),) + variants
        with patch.object(p, 'OperatorPlan', wraps=c.OperatorPlan) as constructors:
            pool = p.generate_operator_plans(graph, {'site0': domain, 'site1': domain}, max_plans=8)
        self.assertEqual(len(pool.plans), 8)
        self.assertLessEqual(constructors.call_count, 8)
        self.assertIn({'site0': variants[-1].plan.id, 'site1': variants[-1].plan.id},
                      [dict(plan.assignments) for plan in pool.plans])


if __name__ == '__main__': unittest.main()

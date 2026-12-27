import importlib
import unittest
from _support import PACKAGE_NAME, load_package, selection_evidence
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
s = importlib.import_module(PACKAGE_NAME + '.selection')


class JointPlanTests(unittest.TestCase):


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

    def test_cost_model_traffic_decision_survives_fast_transport(self):
        from cost_model_ttgir.execution import fast_prediction
        from cost_model_ttgir.selection import select

        def row(local, service):
            high = max(local, service)
            traffic = dict(same_local_clock_ticks=local, proved_backing_score=local,
                           proved_backing_scenario_ticks={'MEMORY_HBM': 0},
                           feasible_channel_ticks={'MEMORY_HBM': service})
            return dict(status='scored', score=high, comparability_key='common',
                        stage_replay=[dict(point_ticks=high, opaque_traffic=traffic)])

        rows = {'a': row(8, 0), 'b': row(3, 8)}
        request = {'id': 'two', 'candidates': [dict(id=k, layout_identity=k, ttgir={}) for k in rows]}
        prediction = select(request, lambda candidate: rows[candidate['id']])
        self.assertEqual(prediction['selection_strategy'], 'independent-score')
        for output in (prediction, fast_prediction(prediction)):
            choice = s.select_prediction(tuple(rows), output)
            self.assertEqual(choice.plan_id, 'b')
            self.assertIn('minimax', choice.reason)


if __name__ == '__main__': unittest.main()


class SerialCompositionTests(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        self.refine = importlib.import_module(PACKAGE_NAME + '.serial_composition')
        self.graph = SimpleNamespace(id='serial', calls=[SimpleNamespace(id='a'), SimpleNamespace(id='b')],
                                     schedule=['b', 'host', 'a'], requires_common_prefix=False)
        self.plans = {}
        rows = {}
        for a, b, prices in [('a0', 'b0', (8, 13)), ('a1', 'b0', (8, 5)), ('a0', 'b1', (3, 13))]:
            plan = c.OperatorPlan('serial', (('a', a), ('b', b)))
            self.plans[plan.id] = plan
            rows[plan.id] = dict(status='scored', execution_status='completed', comparability_key='D',
                                 score=sum(prices), stage_replay=[dict(point_ticks=t) for t in prices])
        self.ids = list(self.plans)
        self.prediction = dict(candidate_scores=rows, selected_candidate=self.ids[1],
                               winner_scope='full_pool_model_evidence')

    def trial(self, **kw):
        return self.refine.propose(self.graph, self.plans, self.prediction, 'D',
                                   pool_size=kw.get('pool_size', len(self.plans)))

    def test_schedule_order_and_immutable_inputs(self):
        import copy
        before = copy.deepcopy(self.prediction)
        plan, parents = self.trial()
        self.assertEqual(plan.assignments, (('a', 'a1'), ('b', 'b1')))
        self.assertEqual(parents, dict(a=self.ids[1], b=self.ids[2]))
        self.assertEqual(self.prediction, before)
        self.assertNotIn(plan.id, self.plans)
        self.assertIsNone(self.trial(pool_size=self.refine.DOMAIN_SIZE))

    def test_no_proposal_with_cross_launch_state_or_missing_comparable_evidence(self):
        row = self.prediction['candidate_scores'][self.ids[2]]
        for key, value in [('score', 9), ('execution_status', 'timed_out'),
                           ('comparability_key', 'foreign'), ('stage_replay', [None, None]),
                           ('inter_stage_cache', {'priced_cache_credit': True})]:
            with self.subTest(key=key):
                original = row.copy()
                row[key] = value
                self.assertIsNone(self.trial())
                row.clear()
                row.update(original)
        row['stage_replay'][0]['loop_rate'] = {'fixed_ticks': 3, 'iteration_ticks': 5}
        self.assertIsNone(self.trial())
        del row['stage_replay'][0]['loop_rate']
        self.prediction['winner_scope'] = 'judged_subset'
        self.assertIsNone(self.trial())

    def test_proposal_is_not_a_synthetic_winner(self):
        proposed, _ = self.trial()
        self.plans[proposed.id] = proposed
        self.assertIsNone(self.trial())
        rows = self.prediction['candidate_scores']
        rows[proposed.id] = dict(rows[self.ids[0]], score=8, stage_replay=[
            dict(point_ticks=3), dict(point_ticks=5)])
        self.assertIsNone(self.trial())

import importlib
import itertools
import unittest
from unittest.mock import patch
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


if __name__ == '__main__': unittest.main()

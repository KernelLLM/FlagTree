"""MoE routing semantics reject corruption but allow expert-local ordering."""
import importlib.util
from pathlib import Path
import unittest

tool=Path(__file__).resolve().parents[3]/'tools/layout_search/evaluate_operator.py'
spec=importlib.util.spec_from_file_location('_moe_evaluation',tool)
evaluation=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluation)


class MoEOutputContractTests(unittest.TestCase):
    def fixture(self):
        import torch
        return dict(topk_ids=torch.tensor([1,0,1,0,2]),
            sorted_token_ids=torch.tensor([3,1,2,0,4,5,5,5]),
            expert_ids=torch.tensor([0,1,2,0]),block_size=2,num_experts=3,
            total_tokens_post_pad=torch.tensor([6]))

    def test_expert_local_permutation_is_valid(self):
        evaluation.check_moe_alignment(**self.fixture())

    def test_duplicate_missing_and_wrong_expert_tokens_are_rejected(self):
        for position,value in [(0,1),(0,0),(4,-1)]:
            with self.subTest(position=position,value=value):
                data=self.fixture();data['sorted_token_ids'][position]=value
                with self.assertRaises(evaluation.NumericalError):evaluation.check_moe_alignment(**data)

    def test_wrong_padding_block_owner_and_length_are_rejected(self):
        for kind in ['padding','expert','length']:
            with self.subTest(kind=kind):
                data=self.fixture()
                if kind=='padding':data['sorted_token_ids'][7]=6
                if kind=='expert':data['expert_ids'][0]=2
                if kind=='length':data['total_tokens_post_pad'][0]=8
                with self.assertRaises(evaluation.NumericalError):evaluation.check_moe_alignment(**data)


if __name__=='__main__':unittest.main()

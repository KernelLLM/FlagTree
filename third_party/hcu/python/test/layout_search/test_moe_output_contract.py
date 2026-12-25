"""MoE routing semantics reject corruption but allow expert-local ordering."""
import unittest
from _support import load_package

load_package()
from _hcu_layout_search_under_test.benchmark_state import AdapterError, NumericalError


def check_moe_alignment(topk_ids,sorted_token_ids,expert_ids,*,block_size,num_experts,total_tokens_post_pad=None):
    """Original MoE contract: expert grouping is stable, order within it is not.

    The repository's test_moe_align_block_size groups token multisets by
    expert. Check the same contract directly against input routing IDs, including
    complete coverage, padding and expert-block ownership.
    """
    import torch
    routing=topk_ids.detach().cpu().reshape(-1).long()
    tokens=sorted_token_ids.detach().cpu().reshape(-1).long()
    experts=expert_ids.detach().cpu().reshape(-1).long()
    if block_size<1 or num_experts<1 or bool(((routing<0)|(routing>=num_experts)).any()):
        raise AdapterError('Invalid MoE routing domain')
    counts=torch.bincount(routing,minlength=num_experts)
    padded=((counts+block_size-1)//block_size)*block_size
    length=int(padded.sum());blocks=length//block_size;sentinel=routing.numel()
    if length>tokens.numel() or blocks>experts.numel():
        raise NumericalError('MoE output capacity is insufficient')
    if total_tokens_post_pad is not None and int(total_tokens_post_pad.detach().cpu().reshape(-1)[0])!=length:
        raise NumericalError('MoE padded token count is incorrect')
    expected_experts=torch.repeat_interleave(torch.arange(num_experts),padded//block_size)
    if not torch.equal(experts[:blocks],expected_experts):
        raise NumericalError('MoE block-to-expert mapping is incorrect')
    offset=0
    for expert in range(num_experts):
        span=int(padded[expert]);values=tokens[offset:offset+span]
        valid=values[values<sentinel]
        expected=(routing==expert).nonzero().reshape(-1)
        if not torch.equal(valid.sort().values,expected):
            raise NumericalError('MoE token multiset differs for expert '+str(expert))
        if bool((values[values>=sentinel]!=sentinel).any()):
            raise NumericalError('MoE padding sentinel is incorrect')
        offset+=span
    if bool((tokens[length:]!=sentinel).any()):
        raise NumericalError('MoE output tail was modified')


class MoEOutputContractTests(unittest.TestCase):
    def fixture(self):
        import torch
        return dict(topk_ids=torch.tensor([1,0,1,0,2]),
            sorted_token_ids=torch.tensor([3,1,2,0,4,5,5,5]),
            expert_ids=torch.tensor([0,1,2,0]),block_size=2,num_experts=3,
            total_tokens_post_pad=torch.tensor([6]))

    def test_expert_local_permutation_is_valid(self):
        check_moe_alignment(**self.fixture())

    def test_duplicate_missing_and_wrong_expert_tokens_are_rejected(self):
        for position,value in [(0,1),(0,0),(4,-1)]:
            with self.subTest(position=position,value=value):
                data=self.fixture();data['sorted_token_ids'][position]=value
                with self.assertRaises(NumericalError):check_moe_alignment(**data)

    def test_wrong_padding_block_owner_and_length_are_rejected(self):
        for kind in ['padding','expert','length']:
            with self.subTest(kind=kind):
                data=self.fixture()
                if kind=='padding':data['sorted_token_ids'][7]=6
                if kind=='expert':data['expert_ids'][0]=2
                if kind=='length':data['total_tokens_post_pad'][0]=8
                with self.assertRaises(NumericalError):check_moe_alignment(**data)


if __name__=='__main__':unittest.main()

from _support import load_package
load_package()
import unittest
from collections import Counter

from cost_model_ttgir.inputs import validate_request
from cost_model_ttgir.selection import select


def request(n=3):
    return {'schema': 'ttgir-request.v1', 'id': 'pool', 'instance': {'sizes': {'N': 64}},
            'read_contract': {}, 'candidates': [{'id': str(i), 'layout_identity': str(i).zfill(4),
                                                'ttgir': {}} for i in range(n)]}


def good(score, domain='common', **kw):
    return dict(status='scored', score=score, comparability_key=domain, **kw)


def bad(reason='missing'):
    return dict(status='unscorable', score=None, reason=reason)


class CompilerPoolTests(unittest.TestCase):
    def test_large_compile_pool_requests_one_score_per_candidate(self):
        pool = request(137)
        validate_request(pool, verify_hashes=False)
        visited = Counter()

        def score(candidate):
            cid = candidate['id']
            visited[cid] += 1
            return good(137 - int(cid))

        result = select(pool, score)
        self.assertEqual(result['selected_candidate'], '136')
        self.assertEqual(result['analysis_counts']['score_requests'], 137)
        self.assertEqual(set(visited.values()), {1})

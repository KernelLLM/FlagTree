import unittest
from concurrent.futures import ThreadPoolExecutor, as_completed

from test_model_boundary import select, request, good


class BatchSelectionTests(unittest.TestCase):
    def test_completion_order_does_not_change_selection(self):
        pool = request(8)
        def score(candidate):
            return good((7-int(candidate['id'])) // 2)
        def batch(candidates):
            with ThreadPoolExecutor(max_workers=4) as workers:
                tasks = {workers.submit(score, c): c['id'] for c in reversed(candidates)}
                return {tasks[future]: future.result() for future in as_completed(tasks)}
        self.assertEqual(select(pool, score), select(pool, score, score_batch=batch))

    def test_missing_batch_rows_are_rejected(self):
        with self.assertRaises(ValueError):
            select(request(), None, score_batch=lambda _: {'0': good(1.)})

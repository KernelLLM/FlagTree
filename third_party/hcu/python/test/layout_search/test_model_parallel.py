import unittest
import importlib
from concurrent.futures import ThreadPoolExecutor, as_completed

from test_model_boundary import select, request, good
from _support import PACKAGE_NAME

worker = importlib.import_module(PACKAGE_NAME + '.model_worker')


class BatchSelectionTests(unittest.TestCase):
    def test_late_batch_winner_uses_full_domain(self):
        pool = request(5)
        batches = []
        def score(candidate):
            return good(5 - int(candidate['id']))
        def group(candidates):
            return {c['id']: score(c) for c in reversed(candidates)}
        def batch(candidates):
            return worker.score_in_batches(candidates, group, 2, batches.append)
        actual = select(pool, None, score_batch=batch)
        self.assertEqual(actual, select(pool, score))
        self.assertEqual(actual['selected_candidate'], '4')
        self.assertEqual([b['remaining'] for b in batches], [3, 1, 0])

    def test_batch_cannot_answer_for_another_batch(self):
        with self.assertRaisesRegex(ValueError, 'own candidates'):
            worker.score_in_batches(request(3)['candidates'], lambda _: {'2': good(1)}, 1, lambda _: None)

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

"""CTA conservation and shared-quantity proofs for width scenarios."""

from collections import Counter
from itertools import permutations, product
from math import inf, nextafter
import unittest

from triton.backends.hcu.layout_opt.models.control import launch_distribution, width_service
from triton.backends.hcu.layout_opt.models.control.grid_completion import _batches
from triton.backends.hcu.layout_opt.models.control.shared_loop_cost import Bounds


def _interval(value):
    low, high = value if isinstance(value, tuple) else (value, value)
    return Bounds(low, high, low)


def _term(left, right, *, shared=False):
    a, b = _interval(left), _interval(right)
    delta = 0. if shared else (a.low - b.high, a.high - b.low)
    return dict(reference=a, candidate=b, delta=_interval(delta))


def _row(compute, *, local=(0., 0.), issue=(0., 0.), link=0., ready=0.):
    return dict(compute=_term(*compute), local=_term(*local), issue=_term(*issue),
                link=_term(link, link, shared=True), ready=_term(ready, ready, shared=True))


def _batch_maxima(values, plan):
    start, result = 0, 0
    for batch in plan:
        size = batch["ctas"]
        for _ in range(batch["repeat"]):
            result += max(values[start:start + size])
            start += size
    return result


class TestWidthCoupling(unittest.TestCase):
    def test_equal_waves_survive_alternative_rounding_orders(self):
        for value in (0.1, 0.8, 2.7):
            lo, hi = width_service._compute([(3, _interval(value))], 3, 3, 1, 4)
            self.assertLessEqual(lo, value)
            self.assertGreaterEqual(hi, value)
        with self.assertRaises(ValueError):
            width_service._compute([(3, _interval((2., 1.)))], 3, 3, 1, 4)

    def test_residuals_use_scale_before_cancellation(self):
        plan = _batches(3, 1, 3)
        for link in (0.25, 1., 32.):
            issue = nextafter(link, inf)
            rows = [(3, _row((0., 0.), issue=(issue, issue), link=link))]
            result = width_service._project(rows, [plan, plan], (4, 1), 4)
            for mode in ("ordered", "overlap"):
                lo, hi = result[mode]["delta"]
                self.assertLessEqual(lo, 0.)
                self.assertGreaterEqual(hi, 0.)

    def test_rare_class_cannot_be_reused_in_each_batch(self):
        for popular, partitions in product(range(3, 7), range(2, 5)):
            with self.subTest(popular=popular, partitions=partitions):
                widths = partitions, 1
                rows = [(popular, _row((12. * partitions, 1.))), (1, _row((0., 15.)))]
                plan = _batches(popular + 1, 1, 1)
                previous = width_service._project_independent(rows, [plan, plan], widths, partitions)
                coupled = width_service._project(rows, [plan, plan], widths, partitions)
                expected = popular * (12. - 1.) - 15.
                for mode in ("ordered", "overlap"):
                    self.assertLess(previous[mode]["delta"][0], 0.)
                    for value in coupled[mode]["delta"]:
                        self.assertAlmostEqual(value, expected)
                permuted = width_service._project(rows[::-1], [plan, plan], widths, partitions)
                self.assertEqual(permuted, coupled)

    def test_mismatched_batches_still_share_total_link_and_may_tie(self):
        for cus, old, new, tail in ((2, 2, 3, 1), (3, 2, 4, 2), (4, 3, 5, 1)):
            with self.subTest(cus=cus, old=old, new=new, tail=tail):
                grid = cus * new + tail
                plans = [_batches(grid, cus, q) for q in (old, new)]
                rows = [(grid - tail, _row((400., 1.), link=(1., 10000.), ready=(0., 4.))),
                        (tail, _row((200., 2.), link=(1., 10000.)))]
                old_bounds = width_service._project_independent(rows, plans, (3, 2), 3)
                result = width_service._project(rows, plans, (3, 2), 3, budget=0)
                self.assertLess(old_bounds["ordered"]["delta"][0], 0.)
                self.assertGreater(result["ordered"]["delta"][0], 0.)
                self.assertLessEqual(result["overlap"]["delta"][0], 0.)
                self.assertGreaterEqual(result["overlap"]["delta"][1], 0.)

    def test_threshold_bounds_cover_all_permutations_and_unknown_activity(self):
        for size, active, cus in ((5, 2, 1), (6, 3, 2), (7, 4, 3)):
            plans = [_batches(size, cus, q) for q in (1, 2)]
            rows = [(active, _interval((0, 3))), (size - active, _interval(1))]
            dl, dh = launch_distribution.shared_max_difference(rows, plans)
            for flags in product((0, 3), repeat=active):
                orders = set(permutations((*flags, *([1] * (size - active)))))
                visited = [[_batch_maxima(order, plan) for order in orders] for plan in plans]
                for plan, actual in zip(plans, visited, strict=True):
                    lo, hi = launch_distribution.maximum_sum(rows, plan)
                    self.assertLessEqual(lo, min(actual))
                    self.assertGreaterEqual(hi, max(actual))
                self.assertLessEqual(dl, min(visited[0]) - max(visited[1]))
                self.assertGreaterEqual(dh, max(visited[0]) - min(visited[1]))

    def test_mixed_batches_cover_exhaustive_common_placement(self):
        rows = [(3, _row((15., 3.), local=(2., 5.), issue=(8., 1.), link=2., ready=1.)),
                (2, _row((5., 8.), local=(2., 1.), issue=(3., 3.), link=6., ready=4.)),
                (1, _row((0., 12.), local=(4., 10.), link=9.))]
        parts, widths = 3, (3, 2)
        for cus, q in product(range(1, 4), range(1, 4)):
            plan = _batches(sum(n for n, _ in rows), cus, q)
            dispatches = set(permutations(idx for idx, (n, _) in enumerate(rows) for _ in range(n)))
            result = width_service._project(rows, [plan, plan], widths, parts)
            for order in dispatches:
                start = 0
                totals = {mode: [0., 0.] for mode in result}
                for batch in plan:
                    size = batch["ctas"]
                    for _ in range(batch["repeat"]):
                        slots = Counter(order[start:start + size])
                        cohort = [(n, rows[idx][1]) for idx, n in slots.items()]
                        a, b = [width_service._exposure(cohort, batch, width, parts, side) for width, side in
                                zip(widths, ("reference", "candidate"), strict=True)]
                        paired = width_service._batch_pair(cohort, batch, a, b, widths, parts)
                        for mode in totals:
                            for i in (0, 1):
                                totals[mode][i] += paired[mode]["delta"][i]
                        start += size
                for mode, (low, high) in totals.items():
                    self.assertLessEqual(result[mode]["delta"][0], low + 1.e-9)
                    self.assertGreaterEqual(result[mode]["delta"][1], high - 1.e-9)

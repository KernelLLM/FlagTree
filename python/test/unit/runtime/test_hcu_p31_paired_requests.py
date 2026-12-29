from itertools import product
import unittest

from triton.backends.hcu.layout_opt.models import paired_requests as paired


class TestPairedRequests(unittest.TestCase):
    def test_logical_inventory_ignores_only_verified_module_width(self):
        def minimal(width, other=4):
            text = ('module attributes {"ttg.num-warps" = %d : i32, extra = %d : i32} {\n'
                    '  tt.func public @f() {\n    tt.return\n  }\n}') % (width, other)
            def node(i, name, attrs, regions, block):
                return dict(id=i, operation=name, integer_attributes=attrs, region_count=regions,
                            block=block, inputs=[], outputs=[], memory_effect="none")
            graph = dict(values=[], nodes=[
                node(0, "builtin.module", {"ttg.num-warps": width, "extra": other}, 1, None),
                node(1, "tt.func", {}, 1, 0), node(2, "tt.return", {}, 0, 1),
            ], blocks=[
                dict(id=i, parent_operation=i, arguments=[], region_index=0, operations=[i+1]) for i in (0, 1)
            ])
            return graph, text

        a = paired._logical_inventory(*minimal(1), 1)
        b = paired._logical_inventory(*minimal(4), 4)
        c = paired._logical_inventory(*minimal(4, other=8), 4)
        self.assertEqual(a["logical"], b["logical"])
        self.assertNotEqual(a["logical"], c["logical"])
        with self.assertRaisesRegex(ValueError, "unbound"):
            paired._logical_inventory(*minimal(1), 4)

    def test_invariant_populations_remove_owner_replication(self):
        row = dict(active=[0, 32], elements=32, window=dict(must=(0, 5), may=(0, 24)))
        receipt = dict(kind="load", maximum_element_request_slots=128, has_ssa_mask=True)
        fact = dict(kind="load", data_dependent_address=False,
                    known_active_element_slots=32, potential_active_element_slots=72)
        self.assertEqual(paired._population_bounds(row, receipt, fact), (8, 18))
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            paired._population_bounds(row, receipt, fact | {"potential_active_element_slots": 130})

    def test_common_link_cancels_without_an_independent_cross_product(self):
        a = ([12., 14.], [2., 100.])
        b = ([10., 11.], [2., 100.])
        self.assertEqual(paired._difference(a, b, 0., 1.), 0.)
        self.assertLess(paired._difference(a, b, 0., 1.10), 0.)
        self.assertAlmostEqual(paired._minimum_speedup(a, b, 0.), 1.)

    def test_bottleneck_switch_bounds_every_shared_choice(self):
        states = [(a, l, b, l + duplicate)
                  for a, b, l, duplicate in product(range(7, 12), range(5, 10), range(2, 15), range(3))]
        marg_a = ([7, 11], [2, 14])
        marg_b = ([5, 9], [2, 16])
        for threshold in (0.8, 1., 1.10, 1.4):
            expected = min(max(a, l) - threshold * max(b, m) for a, l, b, m in states)
            self.assertLessEqual(paired._difference(marg_a, marg_b, -2, threshold), expected)

    @staticmethod
    def _arm(name, logical="contract", active=(4, 16)):
        accesses = dict(logical=logical, sites=[dict(masked=True)], limits=set(),
                        layouts=[("tensor<16xf32>",)], conversions=0)
        requests = [dict(region="root", elements=16, element_bytes=4, segment_bytes=32, mask="ssa-mask",
                         copies=1, packets=1, active=[0, 16], active_groups=[0, 1],
                         projected_segments=[0, 2], projected_bytes=[0, 64], issue_capacity=2,
                         payload_capacity=64, segment_capacity=32)]
        return dict(context="launch", normal=name, access=accesses, requests=requests,
                    populations=[active], native_activity_sites=1)

    @staticmethod
    def _price(base, link=0.05):
        return dict(request_recipe=dict(ready_base_ns=[base, base], packet_ns=1.,
                                       latency_ns=1., link_ns_per_byte=link))

    def test_direction_and_strict_adoption_margin_are_distinct(self):
        ref, cand = self._arm("a"), self._arm("b", active=(6, 12))
        result = paired.compare(ref, cand, self._price(107), self._price(100))
        self.assertEqual(result["activity_populations"], [{"sites": [0], "active": [6, 12]}])
        self.assertEqual(result["link_charge_difference_bytes"], [0, 0])
        self.assertTrue(result["improvement_direction"])
        self.assertFalse(result["qualifies"])
        faster = paired.compare(ref, cand, self._price(120), self._price(100))
        self.assertTrue(faster["qualifies"])
        self.assertGreater(faster["minimum_speedup"], 1.10)

    def test_scalarization_can_block_an_improvement_under_paired_vector_projection(self):
        ref, cand = self._arm("a"), self._arm("b", active=(6, 12))
        result = paired.compare(ref, cand, self._price(120, 0.5), self._price(100, 0.5))
        self.assertGreater(result["paired_minimum_speedup"], 1.10)
        self.assertLess(result["scalarized_minimum_speedup"], 1.)
        self.assertTrue(result["improvement_direction"])
        self.assertFalse(result["scalarized_improvement_direction"])
        self.assertFalse(result["qualifies"])
        self.assertEqual(result["candidate"]["scalarized_sites"], [
            {"site": 0, "active_upper": 12, "native_segment_cap": 32,
             "bounded_segment_cap": 24, "upper_charge_bytes": 768},
        ])

    def test_shared_sparse_population_can_pass_under_scalarization(self):
        ref, cand = self._arm("a"), self._arm("b", active=(2, 3))
        # The overlap makes the original reference range [4, 16]
        # infeasible. Use a shared reference range admitting these masks.
        ref["populations"] = [(1, 16)]
        result = paired.compare(ref, cand, self._price(120, 0.5), self._price(100, 0.5))
        self.assertTrue(result["scalarized_improvement_direction"])
        self.assertTrue(result["qualifies"])
        self.assertEqual(result["candidate"]["scalarized_link_upper_bytes"], 192)
        self.assertLess(result["candidate"]["scalarized_sites"][0]["bounded_segment_cap"], 32)

    def test_unproved_logical_pair_does_not_get_a_price(self):
        ref, cand = self._arm("a"), self._arm("b", logical="different-offset")
        with self.assertRaisesRegex(ValueError, "unproved paired logical requests"):
            paired.compare(ref, cand, self._price(120), self._price(100))
        with self.assertRaisesRegex(ValueError, "different logical mask populations"):
            paired.compare(self._arm("a", active=(12, 16)), self._arm("b", active=(4, 10)),
                           self._price(120), self._price(100))

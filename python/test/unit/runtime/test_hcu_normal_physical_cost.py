import unittest

from triton.backends.hcu.layout_normal_scan_cost import scan_prices
from triton.backends.hcu.layout_normal_spill_cost import compare_uncovered_pressure, observe_spill_work, price_spill_words
from triton.backends.hcu.layout_transport_estimate import _explicit_local_interval, lds_phase


class NormalPhysicalCostTest(unittest.TestCase):
    def test_spill_sites_charge_their_own_regions_and_keep_zero_endpoint(self):
        pressure = {
            "footprints": [dict(value=0, alias_group=0, materialized_tensor=True, definition_operation=3,
                                use_operations=[9, 11, 11], packed_words=128, unpacked_words=256)],
            "live_points": [dict(operation=7, packed_words=300, unpacked_words=512, live_values=[0])],
        }
        sites = {"3": "outer", "7": "inner", "9": "inner", "11": "tail"}
        modeled = observe_spill_work(pressure, sites, 256)
        self.assertEqual(modeled["scenarios"]["none"], {})
        self.assertEqual(modeled["scenarios"]["packed-plan"], {
            "outer": {"store": 44, "reload": 0}, "inner": {"store": 0, "reload": 44},
            "tail": {"store": 0, "reload": 44}})
        self.assertEqual(modeled["scenarios"]["unpacked-observed-values"]["inner"]["reload"], 256)
        self.assertFalse(modeled["is_hardware_spill_count"])
        tariff = {"issue": {"store": 1., "reload": 2.}, "dependent": {"store": 3., "reload": 5.}}
        self.assertEqual(price_spill_words({"store": 0, "reload": 4}, 4, 2, tariff, "issue-ready"), (16., 8.))
        self.assertEqual(price_spill_words({"store": 0, "reload": 4}, 4, 2, tariff, "serial-ready"), (40., 20.))

    def test_spill_priority_uses_static_loop_frequency_and_splits_words(self):
        footprint = [dict(value=i, alias_group=i, materialized_tensor=True, definition_operation=i + 1,
                          use_operations=[8+i], packed_words=128, unpacked_words=128) for i in range(2)]
        pressure = dict(footprints=footprint,
                        live_points=[dict(operation=10, packed_words=300, unpacked_words=300, live_values=[0, 1])])
        region = "f/0.0"
        inside = f"{region}/scf.for.0/0.0"
        places = {"1": inside, "2": region, "8": inside, "9": inside, "10": inside}
        visits = [dict(region=region, kind="scf.for", exact_trips=32)]
        modeled = observe_spill_work(pressure, places, 256, controls=visits)
        self.assertEqual(modeled["scenarios"]["packed-plan"][region], {"store": 44, "reload": 0})
        self.assertEqual(modeled["scenarios"]["packed-plan"][inside], {"store": 0, "reload": 44})

    def test_incomplete_pressure_is_compared_on_source_tokens(self):
        old = {"pressure_by_normal_region":{"foreign-old": [10, 20, 4, 5]}}
        new = {"pressure_by_normal_region":{"foreign-new": [8, 18, 4, 5]}}
        maps = tuple({"region_map": {side: [{"token": "common-source"}]}}
                     for side in ("foreign-old", "foreign-new"))
        self.assertTrue(compare_uncovered_pressure(old, new, maps)["nonincrease"])
        new["pressure_by_normal_region"]["foreign-new"][2] = 7
        self.assertFalse(compare_uncovered_pressure(old, new, maps)["nonincrease"])

    def test_semantic_packets_do_not_protect_entire_tensor_at_a_single_use(self):
        values = tuple(dict(value=i, alias_group=i, materialized_tensor=True, definition_operation=i+1,
                            use_operations=[6], packed_words=180, unpacked_words=180,
                            element_bits=32, unique_register_elements=180) for i in range(2))
        at = dict(operation=6, packed_words=360, unpacked_words=360, live_values=[0, 1])
        pressure = dict(footprints=values, live_points=[at],
                        allocation_site_schema="normal-ssa-allocation-sites-v1",
                        allocation_sites=[dict(operation=6, name="arith.addf", pointwise_packets=True,
                                               reads=[0], writes=[1], block=0)])
        regions = {"1": "define", "2": "define", "6": "use"}
        plan = observe_spill_work(pressure, regions, 256)
        self.assertEqual(plan["packed_unaccounted_pressure_words"], 0)
        self.assertEqual(plan["scenarios"]["packed-plan"]["use"]["reload"], 104)
        pressure["allocation_sites"][0]["pointwise_packets"] = False
        self.assertEqual(observe_spill_work(pressure, regions, 256)["packed_unaccounted_pressure_words"], 104)

    def test_loop_home_prices_init_and_each_carried_write_separately(self):
        value = dict(value=0, alias_group=0, materialized_tensor=False, definition_operation=None,
                     loop_slice_home=dict(entry=2, backedge=7), use_operations=[6],
                     packed_words=120, unpacked_words=120)
        pressure = dict(footprints=[value],
                        live_points=[dict(operation=5, packed_words=300, unpacked_words=300, live_values=[0])],
                        allocation_site_schema="normal-ssa-allocation-sites-v1",
                        allocation_sites=[dict(operation=oid, name="scf.for" if oid==2 else "scf.yield",
                                               pointwise_packets=False, reads=[], writes=[], block=0)
                                          for oid in (2,7)])
        plan = observe_spill_work(pressure, {"2": "entry", "5": "body", "6": "body", "7": "edge"}, 256)
        self.assertEqual(plan["loop_carried_groups"], 1)
        self.assertEqual(plan["scenarios"]["packed-plan"], {
            "entry": {"store": 44, "reload": 0}, "edge": {"store": 44, "reload": 0},
            "body": {"store": 0, "reload": 44}})

    def test_independent_lds_price_keeps_cta_window_distinct_from_one_wave(self):
        packet = dict(vector_bits=16, logical_bank_rounds=16, read=False, physical_waves=4, vector_groups=2)
        profile = dict(lds={}, caps={"wave_size": 64}, parameters={"shared_bandwidth": 1024.})
        with self.assertRaisesRegex(ValueError, "unpriced"):
            lds_phase(packet, profile, 4)
        issue_lo, ready_lo, _ = lds_phase(packet, profile | {"normal_lds_endpoint": 0}, 4)
        issue_hi, ready_hi, _ = lds_phase(packet, profile | {"normal_lds_endpoint": 1}, 4)
        self.assertLess(issue_lo, issue_hi)
        self.assertLess(ready_lo, ready_hi)
        self.assertAlmostEqual(issue_hi, 2 * 38.66666666666667)
        self.assertAlmostEqual(ready_hi, 4 * (40 + 5.833333333333333))

    def test_high_conflict_word_store_uses_frozen_width_domain(self):
        packet = dict(vector_bits=32, logical_bank_rounds=32, read=False, physical_waves=8, vector_groups=4)
        profile = dict(lds={}, caps={"wave_size": 64}, parameters={"shared_bandwidth": 1024.},
                       normal_width=8, normal_lds_endpoint=0)
        issue, ready, _ = lds_phase(packet, profile, 4)
        self.assertGreater(issue, 50)
        self.assertGreater(ready, 66)
        shorter = packet | {"vector_groups": 2, "relative_mapping": [
            {"dimension": name, "bases": [[value] for value in basis]} for name, basis in
            (("register", (16,)), ("lane", (1, 32, 64, 128, 256, 512)), ("warp", (2, 4, 8)))]}
        short_issue, short_ready, _ = lds_phase(shorter, profile, 4)
        long_issue, long_ready, _ = lds_phase(shorter, profile | {"normal_lds_endpoint": 1}, 4)
        self.assertEqual((short_issue, short_ready), (35., 370.))
        self.assertEqual((long_issue, long_ready), (37.5, 373.75))
        self.assertIsNone(lds_phase(shorter, profile, 4, include_single_wave=True)[3])
        with self.assertRaisesRegex(ValueError, "unpriced"):
            lds_phase(packet, profile | {"normal_width": 4}, 4)

    def test_native_halfword_overlap_is_bound_to_exact_cta_quote(self):
        profile = dict(lds={}, caps={"wave_size": 64}, parameters={"shared_bandwidth": 1024.},
                       normal_width=8, normal_lds_endpoint=1, normal_single_resident=True)
        packet = dict(vector_bits=16, logical_bank_rounds=16, read=False, physical_waves=8, vector_groups=8,
                      relative_mapping=[{"dimension": name, "bases": [[value] for value in basis]}
                                        for name, basis in (("register", (32, 64, 128)),
                                        ("lane", (1, 2, 256, 512, 1024, 2048)), ("warp", (4, 8, 16)))])
        self.assertEqual(lds_phase(packet, profile, 4, include_single_wave=True), (493.75, 710., 1, None))
        packet["relative_mapping"][1]["bases"][0] = [4]
        self.assertIsNotNone(lds_phase(packet, profile, 4, include_single_wave=True)[3])

    def test_measured_explicit_lds8_keeps_dependency_and_reverts_without_binding(self):
        profile = dict(target="gfx936", arch="gfx936", caps={"wave_size": 64}, normal_width=4,
                       normal_lds_endpoint=0, normal_resident_ctas_in_price=1,
                       parameters={"shared_bandwidth": 34.436},
                       lds={("read",8,2): {"completion_ns": 20., "issue_ns": 5.}})
        bases = (("register", (1,2,16,32,64,2048)), ("lane", (132,264,528,1056,4,8)), ("warp", (0,0)))
        packet = dict(operation_name="ttg.local_load", transport_kind="explicit-local", read=True,
                      vector_bits=64, logical_bank_rounds=2, physical_waves=4, vector_groups=16,
                      relative_mapping=[dict(dimension=name, bases=[[element] for element in basis])
                                        for name, basis in bases])
        low, high = _explicit_local_interval(packet, profile, 4, 4096)
        self.assertEqual(low["issue_ns"], 0.)
        self.assertAlmostEqual(low["dependency_ns"], 171.6666666667)
        self.assertEqual(high["dependency_ns"], 173.75)
        incompatible = profile | {"normal_resident_ctas_in_price": 2}
        self.assertNotEqual(_explicit_local_interval(packet, incompatible, 4, 4096)[0], low)
        incompatible = profile | {"arch": "gfx942"}
        self.assertNotEqual(_explicit_local_interval(packet, incompatible, 4, 4096)[0], low)
        packet["relative_mapping"][1]["bases"][0] = [1]
        self.assertNotEqual(_explicit_local_interval(packet, profile, 4, 4096)[0], low)

    def test_scan_missing_cross_wave_phases_is_not_free(self):
        row = dict(dtype="f32", physical_waves=4, axis_warps=4,
                   chunks_per_lane=2, axis_lanes=4, scratch_bytes=256, stages=[])
        profile = {"caps": {"wave_size": 64}}
        with self.assertRaisesRegex(ValueError, "scan phases"):
            scan_prices(row, profile, 4, 256)


if __name__ == "__main__":
    unittest.main()

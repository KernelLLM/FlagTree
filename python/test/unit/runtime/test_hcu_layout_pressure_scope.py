import json
import os
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from triton.backends.hcu import layout_lds_versions, layout_matrix_pressure as pressure
from triton.backends.hcu.layout_analytic import digest


class PressureScope(TestCase):

    def test_opt_in_compares_same_and_smaller_widths_without_width_tie(self):
        cases = [(4, 0, (320, 360)), (1, 0, (250, 260)), (2, 0, (250, 258)),
                 (4, 1, (250, 257)), (8, 0, (250, 257))]
        old, before = self.choose(cases, "local-lds")
        self.assertEqual((old["num_warps"], old["trial"]), (8, 0))
        for contenders in (cases, cases[:1] + list(reversed(cases[1:]))):
            winner, evidence = self.choose(contenders, "local-lds-all-widths")
            tie = sorted((digest(f"{w}:0"), w) for w in (1, 2))
            self.assertEqual((winner["num_warps"], winner["trial"]), (tie[0][1], 0))
            scores = {(item["num_warps"], item["trial"]): item for item in evidence["scores"]}
            self.assertEqual(set(scores), {(1, 0), (2, 0), (4, 1), (8, 0)})
            self.assertTrue(all(item["rejection"] is None for item in scores.values()))
            self.assertEqual(scores[8, 0], before["scores"][0])

    def test_tied_default_and_uncrossed_capacity_keep_existing_layout(self):
        cases = [(4, 0, (320, 360)), (4, 1, (320, 360)), (1, 0, (320, 360))]
        winner, evidence = self.choose(cases, "local-lds-all-widths")
        self.assertIsNone(winner)
        self.assertEqual(evidence["rejection"], "no-qualified-matrix-layout")
        self.assertEqual([row["rejection"] for row in evidence["scores"]],
                         ["live-register-overflow-reduction-below-minimum",
                          "packed-register-demand-still-exceeds-capacity"])

    @staticmethod
    def choose(cases, mode):
        rows = []
        for w, t, peaks in cases:
            text = f"{w}:{t}"
            rows.append(dict(num_warps=w, trial=t, materialized_input_sha256=digest(text), text=text, peaks=peaks))
        caps = {name: dict(value=value) for name, value in (
            ("compute_units", 80), ("max_waves_per_cu", 32), ("shared_allocation_bytes_per_cta", 256),
            ("shared_bytes_per_cu", 65536),
        )}
        payload = json.dumps(dict(hardware_profile=dict(target="gfx936", wave_size=64, resources=caps)))
        binding = '{"grid":[1,1,1]}'
        options = SimpleNamespace(layout_analytic_resource_fallback_profile=payload, arch="gfx936", num_stages=2,
                                  matrix_instr_nonkdim=16, kpack=1, mmac_layout_force=None,
                                  layout_execution_context=binding)

        def load_normal(row):
            mod = SimpleNamespace(str_nodebug=lambda: row["text"], get_tensordesc_metadata=lambda: None, peaks=row["peaks"])
            return mod, digest(row["text"])

        def facts(mod, _pressure):
            signature = dict(service="bf16_f32_16x16x16", lhs_shape=[16, 16], rhs_shape=[16, 16],
                             result_shape=[16, 16], services_per_cta=1, available=True)
            peak = dict(zip(pressure.PRESSURE_FIELDS, mod.peaks)) | {"available": True}
            return json.dumps(dict(input_unchanged=True, input_sha256=digest(mod.str_nodebug()),
                                   complete=True, dots=[signature], encoded_register_pressure=peak))

        native = SimpleNamespace(projected_mmac_replica_facts=facts)
        native.project_layout_transport_closure = lambda *_: '{"resources":{"lds_current":{"available":true,"allocated_bytes":256}}}'
        native.projected_structural_service = lambda *_: json.dumps(dict(
            available=True, execution_context_sha256=digest(binding), profile_payload_sha256=digest(payload),
            service_demand_ns=100, eight_trip_demand_ns=100,
        ))

        with (patch.dict(os.environ, FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE=mode),
              patch.object(pressure, "project"), patch.object(pressure, "bundled_layout_price", return_value="{}"),
              patch.object(pressure, "LDS_PRICE_SHA", digest("{}")),
              patch.object(layout_lds_versions, "score_local_versioned_lds", return_value={"qualified": True}),
              patch.object(layout_lds_versions, "compare_local_versioned_lds", return_value=None)):
            return pressure.choose(rows[0], rows, options, (1, 1, 1), native, load_normal,
                                   lambda row: (load_normal(row)[0], options))


if __name__ == "__main__":
    main()

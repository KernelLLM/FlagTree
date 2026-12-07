import json
import unittest
from types import SimpleNamespace

import pytest


scoring = pytest.importorskip("triton.backends.hcu.layout_unified_scoring")


def row(warps, trial, times, *, critical_path=(None, None), resource_demand=(None, None),
        valu_demand=(None, None), reason=None):
    return {
        "num_warps": warps,
        "trial": trial,
        "input_sha256": str((warps, trial)),
        "materialized_input_sha256": str((warps, trial)),
        "scenarios": [
            {
                "predicted_ns": time_ns,
                "critical_path_ns": critical_ns,
                "resource_demand_ns": resource_ns,
                "valu_partition_demand_ns": valu_ns,
                "deployment_ineligible_reason": reason,
            }
            for time_ns, critical_ns, resource_ns, valu_ns in zip(
                times, critical_path, resource_demand, valu_demand, strict=True)
        ],
    }


def evaluate(*rows, single_cta=False, partition_issue_bounds=False):
    profile_table = SimpleNamespace(
        profiles=[("", "nominal", ""), ("", "sensitivity", "")],
        partition_saturated_single_cta=single_cta,
        has_partition_issue_bounds=partition_issue_bounds,
        partitions=4,
    )
    return scoring.freeze_pool(rows, 4, profile_table)


def test_unified_accepts_advantage_above_minimum_in_both_scenarios():
    baseline = row(4, 0, (100, 160))
    faster = row(2, 0, (88, 140))
    result = evaluate(faster, baseline)
    assert result["unified_proposal"] is faster
    assert result["unified_decision"] == "candidate-faster-in-all-model-scenarios"


@pytest.mark.parametrize("sensitivity", [100, 101])
def test_unified_requires_advantage_above_minimum_in_every_scenario(sensitivity):
    baseline = row(4, 0, (110, 110))
    faster = row(2, 0, (90, sensitivity))
    result = evaluate(faster, baseline)
    assert result["unified_proposal"] is None
    assert result["unified_decision"] == "candidate-advantage-below-minimum"


def test_unified_skips_sensitivity_reversal_and_admits_comparable_alternative():
    baseline = row(4, 0, (100, 160))
    reverses = row(2, 0, (70, 161))
    second = row(4, 1, (80, 120))
    result = evaluate(second, reverses, baseline)
    assert result["frozen_ranking"][0]["input_sha256"] == reverses["input_sha256"]
    assert result["unified_admitted"] == [second]
    assert result["unified_proposal"] is second


def test_unified_keeps_independent_scores_when_the_default_is_unpriced():
    baseline = row(4, 0, (None, 160))
    faster = row(2, 0, (70, 120))
    result = evaluate(baseline, faster)
    assert result["unified_proposal"] is None
    assert result["frozen_ranking"][0]["predicted_ns"] == 70
    assert result["unified_decision"] == "compiler-default-missing-comparable-score"


def test_unified_keeps_default_on_tie_and_retains_restricted_diagnostics():
    baseline = row(4, 0, (100, 160))
    tied = row(2, 0, (100, 160))
    reason = "shared-buffer-read-composition-unvalidated"
    restricted = row(4, 1, (110, 170), reason=reason)
    result = evaluate(restricted, tied, baseline)
    assert result["unified_proposal"] is None
    assert [entry["input_sha256"] for entry in result["frozen_ranking"]] == [
        baseline["input_sha256"], tied["input_sha256"], restricted["input_sha256"]
    ]
    reported = next(entry for entry in result["unified_rows"] if entry["trial"] == 1)
    assert reported["scenarios"][0]["deployment_ineligible_reason"] == reason


@pytest.mark.parametrize("restricted_trial", [0, 1])
def test_unified_scan_without_validated_services_is_diagnostic_only(restricted_trial):
    baseline = row(4, 0, (100, 150))
    faster = row(8, 1, (60, 90))
    other = row(4, 2, (80, 120))
    restricted = baseline if restricted_trial == 0 else faster
    restricted["scenarios"][1]["deployment_ineligible_reasons"] = [
        "buffer-address-basis-composition", scoring.UNVALIDATED_SCAN_SERVICES,
    ]
    other["scenarios"][0]["deployment_ineligible_reasons"] = ["buffer-address-basis-composition"]

    result = evaluate(baseline, faster, other)
    assert result["frozen_ranking"][0]["input_sha256"] == faster["input_sha256"]
    assert result["unified_admission"][0]["rejection"] == scoring.UNVALIDATED_SCAN_SERVICES
    if restricted is baseline:
        assert result["unified_proposal"] is None
        assert result["unified_admitted"] == []
        assert result["unified_decision"] == scoring.UNVALIDATED_SCAN_SERVICES
    else:
        assert result["unified_admitted"] == [other]


def test_cross_w_read_window_review_cannot_admit_unvalidated_scan():
    from triton.backends.hcu.layout_r17_mechanisms import compare_read_windows

    ir = 'module attributes {"ttg.num-warps" = 4 : i32} {}'
    row = dict(num_warps=4, trial=0, input_sha256=scoring.digest(ir))
    module = SimpleNamespace(verify=lambda: True, str_nodebug=lambda: ir, get_int_attr=lambda _: 4)
    raw = dict(score_available=True, deployment_ineligible_reasons=[scoring.UNVALIDATED_SCAN_SERVICES])
    native = SimpleNamespace(score_early_layout=lambda *args: json.dumps(raw))
    options = SimpleNamespace(layout_execution_context="{}", layout_analytic_allow_assumptions=False)

    selected, evidence = compare_read_windows([row], ["{}"], options, [1, 1, 1], native, lambda _: module)
    assert selected is None
    score, = evidence["scores"]
    assert score["rejection"] == scoring.UNVALIDATED_SCAN_SERVICES
    assert score["predicted_ns"] == []


def test_unified_rejects_wider_layout_without_independent_service_advantage():
    baseline = row(4, 0, (140, 200), critical_path=(60, 70), resource_demand=(110, 110))
    wider = row(8, 0, (100, 150), critical_path=(60, 70), resource_demand=(90, 100))

    result = evaluate(wider, baseline, single_cta=True)
    assert result["unified_proposal"] is None
    assert result["unified_decision"] == "single-cta-service-advantage-below-minimum"
    admission, = result["unified_admission"]
    assert admission["supported_service_speedups"] == [110 / 90, 1.10]
    assert evaluate(wider, baseline)["unified_proposal"] is wider


def test_unified_accepts_wider_layout_with_independent_service_advantage():
    baseline = row(4, 0, (140, 200), critical_path=(60, 90), resource_demand=(110, 100))
    wider = row(8, 0, (100, 150), critical_path=(60, 80), resource_demand=(90, 100))
    result = evaluate(wider, baseline, single_cta=True)
    assert result["unified_proposal"] is wider
    admission, = result["unified_admission"]
    assert admission["supported_service_speedups"] == [110 / 90, 90 / 80]


@pytest.fixture
def unversioned_projection(monkeypatch):
    monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_COLLECT_PRICE_KEYS", raising=False)
    options = SimpleNamespace(
        arch="gfx936", num_warps=4, layout_execution_context="{}",
        layout_analytic_project_layouts=True, layout_analytic_allow_assumptions=False,
        layout_analytic_profile="{}", layout_analytic_comparison_profiles=(),
        layout_analytic_unified_task_budget=1_000_000,
    )
    ir = 'module attributes {"ttg.num-warps" = 4 : i32} {}'
    candidate = dict(num_warps=4, trial=0, input_sha256=scoring.digest(ir),
                     materialized_input_sha256=scoring.digest(ir))
    module = SimpleNamespace(str_nodebug=lambda: ir, get_int_attr={"ttg.num-warps": 4}.__getitem__)
    return options, candidate, module


@pytest.mark.parametrize("revision", [None, "legacy-layout-projection"])
def test_unified_live_projected_search_rejects_stale_report(tmp_path, unversioned_projection, revision):
    options, candidate, module = unversioned_projection
    fixed_sha = "0" * 64
    trial = dict(trial=0, ir_legal=True, backend_compilable=None,
                 materialized_input_sha256=candidate["materialized_input_sha256"],
                 scored_input_sha256=candidate["input_sha256"],
                 score={"score_available": False, "failure": "unpriced"})
    report = dict(fixed_program_sha256=fixed_sha, backend_lowering_calls=0, ir_committed=False, trials=[trial])
    if revision is not None:
        report["scoring_projection"] = revision
    branches = [dict(num_warps=4, report=report)]

    with pytest.raises(ValueError, match="unified native scoring projection revision mismatch"):
        scoring.score_search_pool(branches, tmp_path, lambda _: module, options, [1, 1, 1], None, fixed_sha)

    options.layout_analytic_project_layouts = False
    result = scoring.score_search_pool(branches, tmp_path, lambda _: module, options, [1, 1, 1], None, fixed_sha)
    assert "unified_scoring_projection" not in result

    options.layout_analytic_project_layouts = True
    report["scoring_projection"] = scoring.UNIFIED_SCORE_PROJECTION_VERSION
    result = scoring.score_search_pool(branches, tmp_path, lambda _: module, options, [1, 1, 1], None, fixed_sha)
    assert result["unified_scoring_projection"] == scoring.UNIFIED_SCORE_PROJECTION_VERSION
    assert result["unified_rows"][0]["input_sha256"] == candidate["input_sha256"]


def test_unified_frozen_replay_accepts_unversioned_projection(unversioned_projection):
    options, candidate, module = unversioned_projection
    scored_modules = []

    def score(module, *_args, **_kwargs):
        scored_modules.append(module)
        return json.dumps({"score_available": False, "failure": "unpriced"})

    native = SimpleNamespace(score_early_layout=score)
    result = scoring.replay_frozen_pool([candidate], lambda _: module, options, [1, 1, 1], native)
    scored, = result["unified_rows"]
    assert scored["input_sha256"] == candidate["input_sha256"]
    assert scored["scenarios"][0]["failure"] == "unpriced"
    assert scored_modules == [module]

    corrupt = dict(candidate, input_sha256="0" * 64)
    with pytest.raises(ValueError, match="frozen scored layout identity mismatch"):
        scoring.replay_frozen_pool([corrupt], lambda _: module, options, [1, 1, 1], native)
    assert scored_modules == [module]


def test_unified_removes_embedded_legacy_price_overrides():
    from triton.backends.hcu.layout_analytic import unified_event_profile

    raw = json.dumps({"buffer_concurrency": {
        "cases": [1], "read_windows": {"values": [2]}, "compact_cases": [3],
    }})
    result = unified_event_profile(raw)
    assert json.loads(result) == {"buffer_concurrency": {"cases": [1]}}
    assert unified_event_profile(result) == result
    assert "read_windows" in raw


def test_unified_deduplicates_effective_scenarios():
    from triton.backends.hcu.layout_analytic import unified_profile_set

    primary = '{"buffer_concurrency":{"cases":[1],"read_windows": {"x":2}}}'
    identical = '{"buffer_concurrency":{"cases":[1],"read_windows":{"x":3}}}'
    different = '{"buffer_concurrency":{"cases":[2]}}'
    assert unified_profile_set(primary, (identical, different, identical)) == (
        '{"buffer_concurrency":{"cases":[1]}}', different)

def test_cross_w_review_excludes_same_width_and_non_near_admissions():
    first = row(2, 3, (88, 88))
    same_width = row(2, 4, (88.1, 88.1))
    near = row(1, 5, (89, 89))
    distant = row(8, 0, (90, 90))
    default = row(4, 0, (105, 105))
    result = evaluate(default, distant, near, first, same_width)
    assert scoring.cross_w_review_pool(result["unified_admitted"]) == [first, near]
    assert scoring.cross_w_review_pool([first, same_width, distant]) == []


def test_cross_w_resource_compares_against_the_admitted_event_winner(monkeypatch):
    first = row(2, 3, (88, 88))
    near = row(1, 5, (89, 89))
    report = evaluate(row(4, 0, (105, 105)), first, near)
    options = SimpleNamespace(layout_analytic_resource_fallback_profile="profile")

    def resource(pool, options, grid, native, fixed_sha, raw, projected, *, review):
        assert pool is report
        assert review == [first, near]
        return {"admitted": [near | {"candidate_projection_sha256": near["input_sha256"],
                                      "baseline_projection_sha256": first["input_sha256"]}]}

    monkeypatch.setattr(scoring, "score_resource_fallback", resource)
    selected, evidence = scoring.review_cross_w(report, options, (), None, "", None, None)
    assert selected is near
    assert evidence["decision"] == "cross-w-resource"


def test_cross_w_review_preserves_event_winner_without_pair_evidence(monkeypatch):
    first = row(2, 0, (88, 88))
    near = row(1, 0, (89, 89))
    report = evaluate(row(4, 0, (105, 105)), first, near)
    options = SimpleNamespace(layout_analytic_resource_fallback_profile="profile",
                              layout_analytic_read_window_review_profiles=(),
                              layout_analytic_r17_special_prices="")
    monkeypatch.setattr(scoring, "score_resource_fallback", lambda *args, **kwargs: {
        "admitted": [near | {"candidate_projection_sha256": near["input_sha256"],
                             "baseline_projection_sha256": report["unified_baseline"]["input_sha256"]}]})
    selected, evidence = scoring.review_cross_w(report, options, (), None, "", None, None)
    assert selected is None
    assert evidence["decision"] == "event-order-retained"


def calendar_row(warps, trial, ns, path, demand):
    return dict(num_warps=warps, trial=trial, input_sha256=f"{warps}/{trial}",
                materialized_input_sha256=f"{warps}/{trial}", scenarios=[
                    dict(predicted_ns=ns, critical_path_ns=path, resource_demand_ns=demand)])


class TestCalendarConflict(unittest.TestCase):
    def setUp(self):
        self.baseline = calendar_row(4, 0, 100, 15, 30)
        self.evaluator = SimpleNamespace(partition_saturated_single_cta=False, has_partition_issue_bounds=False,
                                         partitions=4, profiles=[])

    def freeze(self, *alternatives):
        return scoring.freeze_pool([self.baseline, *alternatives], 4, self.evaluator)

    def test_veto_same_w_when_both_bounds_increase(self):
        report = self.freeze(calendar_row(4, 1, 70, 16, 31))
        self.assertIsNone(report["unified_proposal"])
        self.assertEqual(report["unified_decision"], "calendar-advantage-conflicts-with-service-bounds")
        self.assertEqual(report["frozen_ranking"][0]["trial"], 1)

    def test_advantage_with_conflicting_service_directions(self):
        candidate = calendar_row(4, 1, 70, 14, 31)
        self.assertEqual(self.freeze(candidate)["unified_proposal"], candidate)

    def test_numerical_roundoff_does_not_count_as_increase(self):
        candidate = calendar_row(4, 1, 70, 16, 30 + 1e-11)
        self.assertEqual(self.freeze(candidate)["unified_proposal"], candidate)

    def test_missing_and_invalid_bounds_are_not_conflicts(self):
        for bound in (None, 0, float("inf"), float("nan")):
            with self.subTest(bound=bound):
                candidate = calendar_row(4, 1, 70, 16, bound)
                self.assertIsNotNone(self.freeze(candidate)["unified_proposal"])

    def test_a_second_candidate_keeps_admission(self):
        first = calendar_row(4, 1, 70, 16, 31)
        second = calendar_row(2, 1, 80, 16, 29)
        report = self.freeze(first, second)
        self.assertEqual(report["unified_proposal"], second)
        self.assertEqual(report["unified_admitted"], [second])

    def test_conflict_reason_survives_lower_margin_rejection(self):
        report = self.freeze(calendar_row(4, 1, 70, 16, 31), calendar_row(2, 1, 99, 12, 28))
        self.assertEqual(report["unified_decision"], "calendar-advantage-conflicts-with-service-bounds")

    def test_one_conflicting_scenario_rejects(self):
        self.baseline["scenarios"].append(dict(self.baseline["scenarios"][0]))
        candidate = calendar_row(2, 1, 70, 14, 32)
        candidate["scenarios"].extend(calendar_row(2, 1, 70, 16, 31)["scenarios"])
        self.assertIsNone(self.freeze(candidate)["unified_proposal"])


@pytest.mark.parametrize("warps", [2, 4, 8])
def test_throughput_bound_rejects_calendar_only_gain_across_candidate_widths(warps):
    baseline = row(4, 0, (100, 110), critical_path=(35, 40), resource_demand=(60, 65), valu_demand=(60, 64))
    candidate = row(warps, 1, (65, 69), critical_path=(15, 18), resource_demand=(60, 64))
    result = evaluate(baseline, candidate, partition_issue_bounds=True)
    assert result["unified_proposal"] is None
    assert result["unified_decision"] == scoring.THROUGHPUT_ADVANTAGE_UNSUPPORTED
    assert result["unified_admission"][0]["throughput_bound_speedups"] == [1.0, 65 / 64]


def test_throughput_bound_preserves_cross_w_with_a_service_envelope_gain():
    baseline = row(4, 0, (100, 110), critical_path=(32, 38), resource_demand=(70, 80), valu_demand=(70, 80))
    faster = row(2, 1, (76, 81), critical_path=(25, 28), resource_demand=(58, 66))
    result = evaluate(baseline, faster, partition_issue_bounds=True)
    assert result["unified_proposal"] is faster


def test_throughput_bound_checks_every_resource_limited_scenario_only():
    baseline = row(4, 0, (100, 130), critical_path=(65, 55), resource_demand=(50, 100), valu_demand=(50, 95))
    faster = row(8, 1, (70, 88), critical_path=(35, 40), resource_demand=(50, 96))
    result = evaluate(baseline, faster, partition_issue_bounds=True)
    assert result["unified_proposal"] is None
    assert result["unified_admission"][0]["throughput_bound_speedups"] == [None, 100 / 96]


def test_throughput_bound_keeps_latency_limited_calendar_gain():
    baseline = row(4, 0, (100, 110), critical_path=(65, 75), resource_demand=(50, 55), valu_demand=(49, 54))
    faster = row(8, 1, (65, 75), critical_path=(38, 43), resource_demand=(52, 57))
    assert evaluate(baseline, faster, partition_issue_bounds=True)["unified_proposal"] is faster


def test_throughput_bound_keeps_bandwidth_limited_overlap_gain():
    baseline = row(4, 0, (100, 110), critical_path=(35, 40), resource_demand=(60, 65), valu_demand=(20, 22))
    faster = row(8, 1, (70, 78), critical_path=(22, 24), resource_demand=(60, 65))
    assert evaluate(baseline, faster, partition_issue_bounds=True)["unified_proposal"] is faster


def test_valu_partition_demand_excludes_other_resource_kinds():
    report = {"resource_demands": [
        {"resource": "global_device", "demand_lower_bound_ns": 120},
        {"resource": "cu0:valu", "demand_lower_bound_ns": 100},
        {"resource": "cu0:partition1:valu", "demand_lower_bound_ns": 52},
        {"resource": "cu2:partition3:valu", "demand_lower_bound_ns": 76},
        {"resource": "cu2:partition3:mmac", "demand_lower_bound_ns": 84},
    ]}
    assert scoring.valu_partition_demand(report) == 76


def test_gfx936_bundled_default_prices(monkeypatch):
    import os
    from triton.backends.hcu import layout_analytic as analytic
    for key in list(os.environ):
        if key.startswith(("FLAGTREE_EARLY_ANALYTIC_", "FLAGTREE_LAYOUT_TUNING_")):
            monkeypatch.delenv(key)
    assert analytic.unified_deployment({})
    options = analytic.bind_analytic_options({})
    assert options["layout_analytic_deployment"] == "unified"
    assert options["layout_analytic_profile"] == analytic.unified_event_profile(analytic.bundled_layout_price("nominal.json"))
    assert options["layout_analytic_resource_fallback_profile"] == analytic.bundled_layout_price("PROFILE.json")
    assert options["layout_analytic_r17_special_prices"] == analytic.bundled_layout_price("PRICE.json")
    assert len(options["layout_analytic_read_window_review_profiles"]) == 4
    assert options["layout_analytic_project_layouts"]
    assert not options["layout_analytic_hoist_loop_offsets"]
    disabled = analytic.bind_analytic_options({"layout_analytic_resource_fallback_profile": ""})
    assert not disabled["layout_analytic_r17_special_prices"]
    assert not disabled["layout_analytic_read_window_review_profiles"]
    assert not analytic.unified_deployment({"layout_analytic_deployment": "guarded"})


def test_wave_physical_budget_deduplicates_within_width(monkeypatch):
    from triton.backends.hcu.wave_generator import registered
    from triton.backends.hcu.wave_generator.wave_policy import GENERATOR

    rows = [dict(depth=i + 1, early_sha256=str(i)) for i in range(16)]
    def lower(row):
        index = row["depth"] - 1
        if index == 2:
            raise ValueError("rejected by suffix")
        return str(max(0, index - 1)).encode(), {}
    monkeypatch.setattr(registered, "exec_identity", lambda elf, metadata: elf.decode())
    retained, receipt = registered.physical_members(4, rows, lower, GENERATOR["x"], default_fingerprint="0")
    assert len(retained) == 13
    assert [r["early_sha256"] for r in retained] == ["0", *map(str, range(3, 15))]
    assert receipt[0]["trial"] == 0 and "trial" not in receipt[1]
    assert "failure" in receipt[2] and "trial" not in receipt[-1]


def test_wave_normal_ttgir_budget_retains_first_distinct_trial():
    from triton.backends.hcu.layout_wave_pipeline import _ttgir_members

    candidates = [{"early_sha256": name} for name in ("t0", "same", "invalid", "first", "extra")]

    def normalize(row):
        name = row["early_sha256"]
        if name == "invalid":
            raise ValueError("invalid normal TTGIR")
        return "t0" if name == "same" else name

    kept, checked = _ttgir_members(4, candidates, normalize, limit=1)
    assert [row["early_sha256"] for row in kept] == ["t0", "first"]
    assert checked[0]["trial"] == 0
    assert checked[1]["normal_ttgir_sha256"] == "t0" and "trial" not in checked[1]
    assert checked[2]["failure"] == "invalid normal TTGIR"
    assert checked[3]["trial"] == 1 and "trial" not in checked[4]

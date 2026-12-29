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

def test_unified_keeps_fixed_reference_for_close_cross_width_candidates():
    first = row(2, 3, (88, 90))
    near = row(1, 5, (89, 89))
    default = row(4, 0, (105, 105))
    result = scoring.freeze_unified_costs(evaluate(default, near, first))
    assert result["reference"] == [4, 0]
    assert [scoring.candidate_key(item) for item in result["admitted"]] == [(1, 5), (2, 3)]


def test_unified_rejects_reusing_resource_cost_for_priced_event_candidate():
    default = row(4, 0, (105, 105))
    slow = row(1, 5, (100, 100))
    proposed = dict(num_warps=1, trial=5, reference_scenarios_ns=[("nominal", 200)],
                    candidate_scenarios_ns=[("nominal", 80)], rejected=[])
    resource = {"admitted": [slow], "evidence": {"candidate_admission": [proposed]}}
    result = scoring.freeze_unified_costs(evaluate(default, slow), resource)
    assert result["admitted"] == []
    assert result["decisions"][0]["source"] == "unified-event-calendar"


def test_unified_requires_resource_admission_proof():
    default = row(4, 0, (105, 105))
    unknown = row(1, 5, (None, None))
    proposed = dict(num_warps=1, trial=5, reference_scenarios_ns=[("nominal", 200)],
                    candidate_scenarios_ns=[("nominal", 80)], rejected=[])
    resource = {"admitted": [], "evidence": {"candidate_admission": [proposed]}}
    result = scoring.freeze_unified_costs(evaluate(default, unknown), resource)
    assert result["admitted"] == []
    assert result["decisions"][0]["rejection"] == "resource-missing-admission-proof"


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
    assert options["layout_analytic_read_window_review_profiles"] == ()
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


@pytest.mark.parametrize("condition", ["ordinary-wins", "sensitivity-loses", "different-reference",
                                      "same-graph", "same-body", "unavailable-normal", "bad-abi",
                                      "no-ordinary-price", "optional-trace-error"])
def test_reprice_explicit_event_candidate_from_verified_ordinary(monkeypatch, condition):
    baseline = row(4, 0, (100, 140))
    original = row(2, 1, (62, 90))
    other = row(2, 2, (70, 95))
    later = row(2, 3, (95, 125))

    def parsed(text):
        return SimpleNamespace(str_nodebug=lambda: text)

    baseline["input_sha256"] = scoring.digest("default")
    original["first_visible_wave_budget"] = 1
    normal = parsed("ordinary")
    default = parsed("wrong reference" if condition == "different-reference" else "default")
    ordinary = {scoring.candidate_key(baseline): (default, None),
                scoring.candidate_key(original): (normal, {"shape": [4, 8]})}
    identities = {key: scoring.ordinary_event_identity(*value) for key, value in ordinary.items()}
    key = scoring.candidate_key(original)
    if condition == "unavailable-normal":
        ordinary.pop(key)
    if condition == "same-body":
        original["input_sha256"] = identities[key]["normal_sha256"]
    if condition == "bad-abi":
        ordinary[key] = (normal, None)
    requested, created, loaded = [], [], []
    times = {"sensitivity-loses": (60, 130), "no-ordinary-price": (None, None)}
    changed = row(2, 1, times.get(condition, (60, 80)))

    def new_price(load, fingerprint):
        assert load() is normal and fingerprint == scoring.digest("ordinary")
        requested.append(fingerprint)
        return changed["scenarios"]

    evaluator = SimpleNamespace(evaluate=new_price, profiles=[("", "nominal", ""), ("", "sensitivity", "")],
                                partition_saturated_single_cta=False, has_partition_issue_bounds=False, partitions=4)

    def build_evaluator(*_):
        created.append(True)
        return evaluator

    monkeypatch.setattr(scoring, "UnifiedEvaluator", build_evaluator)
    if condition == "optional-trace-error":
        def fail_inventory(*_):
            raise ValueError("optional inventory receipt unavailable")

        monkeypatch.setenv("FLAGTREE_EARLY_ANALYTIC_COLLECT_PRICE_KEYS", "1")
        monkeypatch.setattr(scoring, "collect_pool_price_keys", fail_inventory)
    module = normal if condition == "same-graph" else parsed("early projection")
    native = SimpleNamespace(same_scored_layout=lambda *_: False)

    def load(item):
        loaded.append(scoring.candidate_key(item))
        return ordinary.get(scoring.candidate_key(item))

    def reprice(rows):
        return scoring.reprice_verified_event_winners(
            evaluate(*rows), native, SimpleNamespace(num_warps=4), (1024, 1, 1),
            lambda _row: module, lambda item: identities.get(scoring.candidate_key(item)), load)

    result = reprice([baseline, original, other])
    assert "ordinary_event_binding" not in original
    if condition == "different-reference":
        assert not result and not requested and not created and not loaded
        return
    counts = result["ordinary_event_reprice_counts"]
    if condition in ("same-graph", "same-body", "unavailable-normal"):
        assert not requested and not created and "unified_admitted" not in result
        assert counts["same_layout" if condition == "same-graph" else
                      "same_hash" if condition == "same-body" else "unavailable"] >= 1
        if condition == "same-body":
            assert not loaded
        return
    diagnostic = result["ordinary_event_repricing"][0]
    if condition == "bad-abi":
        assert not requested and counts["identity_conflicts"] == 1
        rejected = scoring.freeze_unified_costs(result)["decisions"][0]
        assert rejected["rejection"] == "ordinary-event-preview-identity-mismatch"
        assert rejected["blocked"] and not rejected["admitted"]
        assert result["unified_admitted"] == [other]
        return
    if condition == "sensitivity-loses":
        assert diagnostic["adopted_for_event"] and not diagnostic["admitted"]
        assert diagnostic["rejection"] == "candidate-advantage-below-minimum"
        assert counts["ordinary_rejected"] == 1
        resource = dict(admitted=[original], evidence=dict(candidate_admission=[dict(
            num_warps=2, trial=1, reference_scenarios_ns=[("nominal", 100.)],
            candidate_scenarios_ns=[("nominal", 50.)], rejected=[])]))
        pool = scoring.freeze_unified_costs(result, resource)
        assert [entry["trial"] for entry in pool["admitted"]] == [other["trial"]]
        rejected = pool["decisions"][0]
        assert rejected["source"] == "unified-event-calendar" and rejected["blocked"]
        assert rejected["ordinary_event_binding"]["normal_sha256"] == scoring.digest("ordinary")
        assert [2, 1] not in pool["uncovered"]
        return
    if condition == "no-ordinary-price":
        assert not diagnostic["adopted_for_event"] and not diagnostic["admitted"]
        assert "unified_admitted" not in result and counts["ordinary_rejected"] == 0
        assert evaluate(baseline, original, other)["unified_admitted"] == [original, other]
        return
    if condition == "optional-trace-error":
        assert result["ordinary_event_price_keys_failure"] == "optional inventory receipt unavailable"
        assert result["unified_admitted"][0]["ordinary_event_binding"]["normal_sha256"] == scoring.digest("ordinary")
    assert diagnostic["admitted"] and len(created) == 1 and loaded == [key]
    binding = scoring.freeze_unified_costs(result)["admitted"][0]["ordinary_event_binding"]
    assert binding["early_input_sha256"] == original["input_sha256"]
    assert binding["materialized_input_sha256"] == original["materialized_input_sha256"]
    assert binding["normal_sha256"] == scoring.digest("ordinary")
    assert binding["normal_with_abi_sha256"] != scoring.ordinary_event_identity(normal, None)["normal_with_abi_sha256"]
    assert result["frozen_ranking"][0]["input_sha256"] == binding["normal_sha256"]
    extended = reprice([baseline, original, other, later])
    assert extended["unified_admitted"] == result["unified_admitted"]


@pytest.mark.parametrize("fault", [None, "replay", "identity", "price", "single"])
def test_verified_ordinary_reprice_executor_isolated_and_deterministic(monkeypatch, fault):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, get_ident

    baseline, first, second = row(4, 0, (100, 140)), row(2, 1, (62, 90)), row(2, 2, (70, 95))
    baseline["input_sha256"] = scoring.digest("default")
    options = SimpleNamespace(num_warps=4)
    owner = get_ident()
    completed, loads = [], []
    second_finished = Event()

    def parsed(name, context):
        return SimpleNamespace(name=name, context=context, str_nodebug=lambda: name, verify=lambda: True)

    originals = {(4, 0): parsed("default", owner),
                 (2, 1): parsed("ordinary one", owner), (2, 2): parsed("ordinary two", owner)}
    identities = {key: scoring.ordinary_event_identity(module, None) for key, module in originals.items()}

    def build_evaluator(*_):
        def quote(load, fingerprint):
            module = load()
            assert module.context == get_ident() and fingerprint == scoring.digest(module.name)
            if module.name == "ordinary one" and module.context != owner and fault not in ("replay", "identity"):
                assert second_finished.wait(5)
            if module.context != owner:
                completed.append(module.name)
                if module.name == "ordinary two":
                    second_finished.set()
            if module.name == "ordinary two" and fault == "price":
                raise RuntimeError("missing price evidence")
            return row(2, 1, (65, 73) if module.name.endswith("one") else (85, 130))["scenarios"]

        return SimpleNamespace(evaluate=quote, profiles=[("", "nominal", ""), ("", "sensitivity", "")],
                               partition_saturated_single_cta=False, has_partition_issue_bounds=False, partitions=4)

    def stage(item, original):
        assert get_ident() == owner and original.context == owner
        loads.append(scoring.candidate_key(item))
        name = original.name

        def load():
            assert get_ident() != owner
            if name.endswith("two") and fault == "replay":
                raise OSError("detached parse failed")
            return parsed("detached wrong module" if name.endswith("two") and fault == "identity" else name,
                          get_ident())

        return load

    def run(executor=None):
        rows = (baseline, first) if fault == "single" else (baseline, first, second)
        return scoring.reprice_verified_event_winners(
            evaluate(*rows), SimpleNamespace(same_scored_layout=lambda *_: False), options, (1024, 1, 1),
            lambda _: parsed("early", owner), lambda item: identities[scoring.candidate_key(item)],
            lambda item: (originals[scoring.candidate_key(item)], None), calendar_executor=executor,
            stage_parallel_normal=stage)

    monkeypatch.setattr(scoring, "UnifiedEvaluator", build_evaluator)
    serial = run()
    with ThreadPoolExecutor(max_workers=2) as executor:
        parallel = run(executor)
    serial.pop("ordinary_event_reprice_seconds")
    parallel.pop("ordinary_event_reprice_seconds")
    if fault == "single":
        assert not loads and not completed and "ordinary_event_parallel_projections" not in parallel
    else:
        assert parallel.pop("ordinary_event_parallel_projections") == 2
        assert loads == [(2, 1), (2, 2)]
        assert completed == (["ordinary one"] if fault in ("replay", "identity") else
                             ["ordinary two", "ordinary one"])
    assert serial == parallel

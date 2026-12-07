from dataclasses import dataclass
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest


width_preselection = pytest.importorskip("triton.backends.hcu.layout_wave_width_preselection")


def score(width, predicted_ns, **details):
    return {
        "num_warps": width,
        "scenarios": [dict(profile_sha256="primary", predicted_ns=predicted_ns, **details)],
    }


@pytest.mark.parametrize("runner_ns,expected", [
    (110.0, "single-width"),
    (109.9999, "below-margin"),
    (100.0, "below-margin"),
    (None, "missing-comparable-t0"),
    (float("inf"), "missing-comparable-t0"),
])
def test_width_preselection_uses_score_margin(runner_ns, expected):
    evaluator = SimpleNamespace(profiles=[(None, "primary", None)])
    result = width_preselection.choose_width([score(2, 100.0), score(4, runner_ns)], (2, 4), evaluator)
    assert result["state"] == expected


def test_scored_width_ignores_admission_checks_during_preselection():
    evaluator = SimpleNamespace(profiles=[(None, "primary", None), (None, "comparison", None)])
    winner = score(8, 100.0, deployment_ineligible_reason="decomposed-scan-services-unvalidated",
                   critical_path_ns=90.0, resource_demand_ns=94.0)
    runner = score(4, 125.0, critical_path_ns=80.0, resource_demand_ns=88.0)
    result = width_preselection.choose_width([runner, winner], (4, 8), evaluator)
    assert result["state"] == "single-width"
    assert (result["best"], result["second"]) == (8, 4)


def test_missing_allowed_width_keeps_full_search():
    evaluator = SimpleNamespace(profiles=[(None, "primary", None)])
    result = width_preselection.choose_width([score(4, 130.0), score(8, 100.0)], (2, 4, 8), evaluator)
    assert result["state"] == "missing-comparable-t0"



@pytest.mark.parametrize("default_ns,expected_widths", [(None, [4]), (120.0, [4, 1, 2, 8])])
def test_probes_default_before_alternates(tmp_path, monkeypatch, default_ns, expected_widths):
    from triton.runtime import _layout_model_context

    @dataclass
    class Options:
        num_warps: int = 4
        layout_num_warps: tuple = (1, 2, 4, 8)
        layout_execution_context: str = "fixed-context"
        layout_analytic_profile: str = "{}"
        layout_analytic_comparison_profiles: tuple = ()

    evaluated = []

    class Evaluator:
        profiles = [(None, "primary", None)]

        def __init__(self, *_args):
            pass

        def evaluate(self, _load, fingerprint):
            evaluated.append(int(fingerprint))
            value = default_ns if fingerprint == "4" else 100.0 + int(fingerprint)
            return score(int(fingerprint), value)["scenarios"]

    def project(_native, _parse, _candidates, _trace, options, *_args, **_kwargs):
        fingerprint = str(options.num_warps)
        return {"trials": [dict(scored_input_sha256=fingerprint, materialized_input_sha256=fingerprint)]}

    monkeypatch.setattr(_layout_model_context, "parse_context", lambda _context: {"grid": (2, 1, 1)})
    monkeypatch.setattr(width_preselection, "UnifiedEvaluator", Evaluator)
    monkeypatch.setattr(width_preselection, "score_frozen_branch", project)
    (tmp_path / "fixed.ttir").write_text("fixed")
    options = Options()
    heads = {width: (None, str(width)) for width in options.layout_num_warps}
    backend = SimpleNamespace(_layout_address_options=lambda _options: {})
    receipt, rows, projections = width_preselection.preselect_widths(
        tmp_path / "preselection", heads, options, backend, parse_module=None)

    assert evaluated[0] == 4
    assert sorted(evaluated) == sorted(expected_widths)
    assert sorted(projections) == sorted(expected_widths)
    assert [row["num_warps"] for row in rows] == sorted(expected_widths)
    if default_ns is None:
        assert receipt["state"] == "missing-comparable-t0"
        assert receipt["skipped_alternate_widths"] == [1, 2, 8]


def test_reuses_exact_seed_projection(tmp_path):
    from triton.backends.hcu.layout_unified_scoring import FrozenSeedProjection, score_frozen_branch

    raw = tmp_path / "raw.ttgir"
    raw.write_bytes(b"raw")
    cached = tmp_path / "preselection"
    cached.mkdir()
    (cached / "scored-candidate-0.ttgir").write_bytes(b"projected")
    fingerprint = sha256(raw.read_bytes()).hexdigest()
    trial = dict(trial=0, materialized_input_sha256="canonical", scored_input_sha256="projected")
    seed = FrozenSeedProjection(fingerprint, "program", trial, cached)
    destination = tmp_path / "final"
    options = SimpleNamespace(layout_analytic_thread_locality=False)
    report = score_frozen_branch(
        None, None, [(raw, fingerprint)], destination, options, (), "program", {},
        defer_calendar=True, frozen_seed_projection=seed)
    assert report["preselection_projection_reused"]
    assert report["trials"] == [trial]
    assert (destination / "candidate-0.ttgir").read_bytes() == b"raw"
    assert (destination / "scored-candidate-0.ttgir").read_bytes() == b"projected"

    raw.write_bytes(b"changed")
    with pytest.raises(ValueError, match="does not match its manifest"):
        score_frozen_branch(
            None, None, [(raw, fingerprint)], tmp_path / "changed", options, (), "program", {},
            defer_calendar=True, frozen_seed_projection=seed)



def test_keeps_exact_default_event_failure_without_rescoring(monkeypatch):
    from triton.backends.hcu import layout_unified_scoring as scoring

    def branch(width, fingerprint):
        trial = dict(trial=0, ir_legal=True, backend_compilable=None, event_score_deferred=True,
                     materialized_input_sha256=fingerprint, scored_input_sha256=fingerprint)
        return dict(num_warps=width, report=dict(fixed_program_sha256="program", backend_lowering_calls=0,
                                               ir_committed=False, trials=[trial],
                                               scoring_projection=scoring.UNIFIED_SCORE_PROJECTION_VERSION))

    def unexpected_load(*_args, **_kwargs):
        pytest.fail("the exact failed default should be reused before scoring alternates")

    monkeypatch.setattr(scoring, "load_candidate", unexpected_load)
    options = SimpleNamespace(num_warps=4, arch="gfx936", layout_analytic_allow_assumptions=False,
                              layout_analytic_project_layouts=True, layout_execution_context="{}",
                              layout_analytic_profile="{}", layout_analytic_comparison_profiles=())
    scenario = dict(profile_sha256=sha256(b"{}").hexdigest(), predicted_ns=None, task_budget=1_000_000,
                    failure="missing price")
    seed = dict(num_warps=4, input_sha256="default", materialized_input_sha256="default",
                scenarios=[scenario], deferred_only=True)
    result = scoring.score_search_pool(
        [branch(2, "alternate"), branch(4, "default")],
        None, None, options, (8, 1, 1), None, "program",
        deployment_only=True, frozen_seed_scores=[seed])

    assert result["preselection_scores_reused"] == 1
    assert result["unified_baseline"]["scenarios"] == [scenario]
    assert result["event_calendar_candidates_skipped"] == 1
    assert result["unified_decision"] == "compiler-default-missing-comparable-score"



def test_does_not_reuse_exact_time_above_calendar_cutoff(monkeypatch):
    from triton.backends.hcu import layout_unified_scoring as scoring

    options = SimpleNamespace(num_warps=4, arch="gfx936", layout_analytic_allow_assumptions=False,
                              layout_analytic_project_layouts=True, layout_execution_context="{}",
                              layout_analytic_profile="{}", layout_analytic_comparison_profiles=())
    profile_sha = sha256(b"{}").hexdigest()
    candidates = [(4, "default", 100.0), (1, "first", 95.0), (2, "within", 70.0), (8, "above", 110.0)]
    branches, seeds, inputs = [], [], {}
    for width, name, predicted in candidates:
        fingerprint = sha256(name.encode()).hexdigest()
        inputs[fingerprint] = name
        trial = dict(trial=0, ir_legal=True, backend_compilable=None, event_score_deferred=True,
                     materialized_input_sha256=fingerprint, scored_input_sha256=fingerprint)
        branches.append(dict(num_warps=width, report=dict(
            fixed_program_sha256="program", backend_lowering_calls=0, ir_committed=False, trials=[trial],
            scoring_projection=scoring.UNIFIED_SCORE_PROJECTION_VERSION)))
        scenario = dict(profile_sha256=profile_sha, predicted_ns=predicted, task_budget=1_000_000, failure=None)
        seeds.append(dict(num_warps=width, input_sha256=fingerprint, materialized_input_sha256=fingerprint,
                          scenarios=[scenario], deferred_only=True))

    def load(_root, row, _parse, *, scored):
        return SimpleNamespace(str_nodebug=lambda: inputs[row["input_sha256"]])

    def evaluate(module, *_args, calendar_limit_ns, **_kwargs):
        assert module.str_nodebug() == "above"
        assert calendar_limit_ns == pytest.approx(100 / 1.10)
        return json.dumps(dict(failure="resource demand exceeds event admission limit",
                               calendar_demand_pruned=99.0))

    monkeypatch.setattr(scoring, "load_candidate", load)
    native = SimpleNamespace(score_early_layout=evaluate)
    result = scoring.score_search_pool(
        branches, None, None, options, (8, 1, 1), native, "program",
        deployment_only=True, frozen_seed_scores=seeds)

    assert result["preselection_scores_reused"] == 3
    assert result["unified_rows"][-1]["scenarios"][0]["calendar_demand_pruned"] == 99.0
    assert result["unified_proposal"]["num_warps"] == 2

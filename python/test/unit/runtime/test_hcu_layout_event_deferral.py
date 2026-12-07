from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest


scoring = pytest.importorskip("triton.backends.hcu.layout_unified_scoring")


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("deployment_only,default_score,expected_calls", [
    (True, None, ["default"]),
    (True, 100.0, ["default", "alternative", "dominated"]),
    (False, None, ["alternative", "default", "dominated"]),
])
def test_event_scoring_checks_default_before_comparing_layouts(
        monkeypatch, deployment_only, default_score, expected_calls, parallel):
    calls = []

    class Evaluator:
        task_budget = 1_000_000
        profiles = [("", "profile", "model")]
        partition_saturated_single_cta = False
        has_partition_issue_bounds = False

        def __init__(self, native, options, grid):
            pass

        def evaluate(self, load, fingerprint, nominal, *, limits=()):
            assert nominal is None
            assert load() == fingerprint
            calls.append(fingerprint)
            if fingerprint == "dominated" and deployment_only and default_score is not None:
                assert limits == pytest.approx((default_score / scoring.MINIMUM_SPEEDUP,))
                return [{"predicted_ns": None, "failure": "too much work", "calendar_demand_pruned": 110.}]
            value = {"default": default_score, "alternative": 70.0, "dominated": 110.}[fingerprint]
            return [{"predicted_ns": value, "failure": "missing price" if value is None else None}]

    def branch(warps, fingerprint):
        trial = dict(ir_legal=True, backend_compilable=None, event_score_deferred=True,
                     trial=0, scored_input_sha256=fingerprint, materialized_input_sha256=fingerprint)
        return dict(num_warps=warps, report=dict(fixed_program_sha256="program", backend_lowering_calls=0,
                                               ir_committed=False, trials=[trial],
                                               scoring_projection=scoring.UNIFIED_SCORE_PROJECTION_VERSION))

    monkeypatch.setattr(scoring, "UnifiedEvaluator", Evaluator)
    monkeypatch.setattr(scoring, "load_candidate", lambda root, row, parse, scored: row["input_sha256"])
    monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_COLLECT_PRICE_KEYS", raising=False)
    options = SimpleNamespace(num_warps=4, layout_analytic_project_layouts=True)
    branches = [branch(2, "alternative"), branch(4, "default"), branch(8, "dominated")]
    shared_projection = parallel and deployment_only and default_score is not None
    if shared_projection:
        trials = branches[-1]["report"]["trials"]
        trials.append(trials[0] | {"trial": 1})
    with ThreadPoolExecutor(max_workers=2) as executor:
        result = scoring.score_search_pool(
            branches, None, None, options, (8, 1, 1), None, "program",
            deployment_only=deployment_only, calendar_executor=executor if parallel else None)

    assert calls == expected_calls
    assert len(result["unified_rows"]) == 3 + shared_projection
    if shared_projection:
        assert result["parallel_calendar_projections"] == 1
        assert result["unified_rows"][-1]["scenarios"] == result["unified_rows"][-2]["scenarios"]
    assert result["unified_baseline"]["num_warps"] == 4
    if default_score is None:
        assert result["unified_decision"] == "compiler-default-missing-comparable-score"
        assert result["unified_admitted"] == []
        assert result.get("event_calendar_candidates_skipped", 0) == 2 * int(deployment_only)
        assert result["unified_baseline"]["scenarios"][0]["failure"] == "missing price"
    else:
        assert result["unified_proposal"]["num_warps"] == 2

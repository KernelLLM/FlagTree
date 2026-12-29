"""Read archived HCU decisions without importing a native backend in the summary."""

import copy
import gzip
import json
import subprocess
import sys

import pytest

from triton.backends.hcu.layout_opt.diagnostics.summary import decision_summary


def test_selected_summary_uses_deployed_source_and_recorded_coverage():
    report = dict(
        deployment_action="analytic-layout", selected_num_warps=4, selected_trial=0,
        selection_policy="ordinary-register-reduction-v1",
        unified_decision_trace=dict(
            reference=(8, 0), counts={"reference": 1, "deployed": 1, "providers-exhausted": 1},
            entries=[
                dict(num_warps=8, trial=0, source=None, comparable=False),
                dict(num_warps=4, trial=0, source="unified-event-calendar", comparable=True, admitted_rank=0),
                dict(num_warps=4, trial=1, source="unified-event-calendar", comparable=False),
            ],
        ),
        backend_attempts=[dict(num_warps=4, trial=0, status="backend-compilable", reason=None)],
    )
    original = copy.deepcopy(report)
    result = decision_summary(report)
    assert report == original
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result["outcome"] == "selected"
    assert result["source"] == "ordinary-register-reduction-v1"
    assert result["deployment"] == {"num_warps": 4, "trial": 0}
    assert result["reference"] == {"num_warps": 8, "trial": 0}
    assert result["coverage"] == dict(frozen_rows=3, decision_candidates=2, comparable_candidates=1,
                                      admitted_candidates=1)
    assert result["dispositions"]["providers-exhausted"] == 1


@pytest.mark.parametrize("reason,outcome", [
    ("layout-probe-unavailable", "generation-fallback"),
    ("layout-generation-failed", "generation-fallback"),
    ("online-generation-deadline-all-widths", "generation-fallback"),
    ("no-qualified-unified-cost", "static-fallback"),
    ("frozen-cost-winners-backend-rejected", "candidates-exhausted"),
])
def test_default_summary_preserves_final_reason_and_deployed_width(reason, outcome):
    result = decision_summary(dict(deployment_action="compiler-default", deployed_num_warps=8, fallback_reason=reason))
    assert result["outcome"] == outcome
    assert result["deployment"] == {"num_warps": 8, "trial": None}
    assert result["source"] == "compiler-default"
    assert result["fallback_reason"] == reason
    assert result["reference"] is None
    assert result["coverage"]["comparable_candidates"] is None


def test_summary_without_trace_uses_published_pool_and_backend_attempts():
    ref, candidate = dict(num_warps=8, trial=0), dict(num_warps=4, trial=1)
    result = decision_summary(dict(
        deployment_action="compiler-default", deployed_num_warps=8,
        fallback_reason="frozen-cost-winners-backend-rejected", unified_rows=[ref, candidate],
        unified_cost=dict(reference=[8, 0], decisions=[dict(candidate, comparable=True)], admitted=[candidate]),
        backend_attempts=[dict(candidate, selection_policy="unified-event-calendar", status="backend-rejected",
                               reason="frozen ordinary materialization changed")],
    ))
    assert result["coverage"] == dict(frozen_rows=2, decision_candidates=1, comparable_candidates=1,
                                      admitted_candidates=1)
    assert result["backend_attempts"] == [dict(candidate, source="unified-event-calendar", status="backend-rejected",
                                               reason="frozen ordinary materialization changed")]


def test_cli_reads_metadata_and_raw_reports(tmp_path):
    report = dict(deployment_action="compiler-default", deployed_num_warps=8,
                  fallback_reason="layout-generation-failed")
    for document in (report, {"num_warps": 8, "layout_analytic_search": report}):
        path = tmp_path / "kernel.json"
        original = json.dumps(document)
        path.write_text(original, encoding="utf-8")
        result = subprocess.run([sys.executable, "-m", "triton.backends.hcu.layout_opt", str(path)],
                                capture_output=True, text=True, check=True)
        assert json.loads(result.stdout) == decision_summary(report)
        assert path.read_text(encoding="utf-8") == original


def test_cli_reads_compressed_replay(tmp_path):
    path = tmp_path / "kernel.json.gz"
    report = dict(deployment_action="analytic-layout", selected_num_warps=2, selected_trial=0,
                  layout_opt_release="layout-opt-v1", selection_policy="normal-gather-difference")
    path.write_bytes(gzip.compress(json.dumps({"report": report}).encode()))
    result = subprocess.run([sys.executable, "-m", "triton.backends.hcu.layout_opt", str(path)],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == decision_summary(report)


@pytest.mark.parametrize("payload,error", [
    ('{"num_warps": 8}', "no layout_analytic_search record found"),
    ('{"layout_analytic_search": null}', "no layout_analytic_search record found"),
    ("[1, 2]", "expected a JSON object"),
    ("{broken", "Expecting property name"),
    (None, "missing.json"),
])
def test_cli_errors_are_actionable(tmp_path, payload, error):
    path = tmp_path / "missing.json"
    if payload is not None:
        path = tmp_path / "kernel.json"
        path.write_text(payload, encoding="utf-8")
    result = subprocess.run([sys.executable, "-m", "triton.backends.hcu.layout_opt", str(path)],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert error in result.stderr
    assert not result.stdout
    assert "Traceback" not in result.stderr

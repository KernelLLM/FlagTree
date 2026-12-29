"""Proof obligations for exact schedule sharing across buffer-phase scenarios."""

from types import SimpleNamespace
import json

import pytest

from triton.backends.hcu.layout_opt.config.experiment import InstructionDomain, profiles
from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.profiles import STAGE, model_version_for
from triton.backends.hcu.layout_opt.scheduling.phase_basis import phase_basis
from triton.backends.hcu.layout_opt.scheduling.evaluator import UnifiedEvaluator


def prices():
    return profiles(InstructionDomain(None, None, False, False))


def test_only_identical_nonphase_services_can_share_a_proof():
    full = prices()
    base = phase_basis(full[0])
    assert base is not None and base == phase_basis(full[2]) == phase_basis(full[4])
    assert base != phase_basis(full[1])
    mutated = json.loads(full[0])
    mutated["semantic_services"]["test.unverified"] = {}
    assert base != phase_basis(json.dumps(mutated))
    changed = json.loads(full[2])
    changed["buffer_phase_supplement"]["cases"][0]["completion_ns"] += .1
    assert phase_basis(json.dumps(changed)) is None
    assert phase_basis("{}") is None


def evaluator(unused=True, outcome="ok"):
    payload = prices()
    seen = []
    ctx = "context"
    module = SimpleNamespace(str_nodebug=lambda: "verified")
    sha = digest(module.str_nodebug())

    def score(ir, context, stage, profile, grid, assumptions, *, task_budget, calendar_limit_ns):
        seen.append((digest(profile), task_budget, calendar_limit_ns))
        row = dict(schema="early-analytic-score-v1", available=True, score_available=outcome == "ok",
                   time_unit="ns", pipeline_stage=STAGE, model_version=model_version_for(profile),
                   profile_payload_sha256=digest(profile), execution_context_sha256=digest(ctx),
                   input_sha256=sha, learned_model_used=False, ISA_instructions_counted=False,
                   target_candidate_timings_used=False, passes_executed=0,
                   predicted_kernel_time_ns=17., service_task_count=3)
        if unused is not None:
            row["buffer_phase_domain_unused"] = unused
        if outcome != "ok":
            row["failure"] = "missing typed semantic service"
        if outcome == "pruned":
            row["calendar_demand_pruned"] = True
        return json.dumps(row)

    options = SimpleNamespace(layout_execution_context=ctx, layout_analytic_allow_assumptions=True,
                              layout_analytic_profile=payload[0], layout_analytic_comparison_profiles=payload[1:],
                              arch="gfx936")
    ev = UnifiedEvaluator(SimpleNamespace(score_early_layout=score), options, [1000, 1, 1])
    return ev, module, sha, seen


@pytest.mark.parametrize("unused,status,calls", [(None, "ok", 6), (False, "ok", 6), (True, "ok", 2),
                                                 (True, "pruned", 6), (True, "incomplete", 6)])
def test_exact_unused_domain_proof_only(unused, status, calls):
    ev, module, sha, seen = evaluator(unused, status)
    rows = ev.evaluate(lambda: module, sha)
    assert len(rows) == 6 and len(seen) == calls
    for i, (row, (_, profile, _)) in enumerate(zip(rows, ev.profiles)):
        assert row["profile_sha256"] == row["service_receipt"]["profile_sha256"] == profile
        if i >= calls:
            assert row["schedule_reuse"]["evaluated_profile_sha256"] == rows[i % 2]["profile_sha256"]
            assert row["service_receipt"] is not rows[i % 2]["service_receipt"]
        else:
            assert "schedule_reuse" not in row


def test_do_not_share_across_cutoffs():
    ev, module, sha, seen = evaluator()
    ev.evaluate(lambda: module, sha, limits=(100., 100., 110., 110., 120., 120.))
    assert len(seen) == 6

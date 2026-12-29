"""Budget exhaustion is never a price, even when another phase is irrelevant."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.core.schedule_reuse import (
    may_share_schedule, repeat_exhausted_search, same_exhausted_search,
)


def failed():
    gap = dict(domain="budget", stage="calendar-interval-search", duration_available=False,
               limit_relaxed=False, limit=6, virtual_task_visits=17)
    raw = dict(available=False, score_available=False, failure="resource interval search budget exceeded",
               service_gap=gap, input_sha256="arm", profile_payload_sha256="first",
               execution_context_sha256="grid", buffer_phase_domain_unused=True)
    receipt = dict(status="incomplete", gap=dict(evidence=deepcopy(gap)), profile_sha256="first")
    result = dict(profile_sha256="first", predicted_ns=None, service_receipt=receipt,
                  task_budget=128, failure=raw["failure"])
    return raw, result


def test_failure_remains_a_gap_with_a_fresh_profile_binding():
    raw, prev = failed()
    assert not may_share_schedule(raw, prev)
    assert same_exhausted_search(raw, prev, "arm", "grid")
    alt = repeat_exhausted_search(prev, "second")
    assert alt["predicted_ns"] is None and alt["failure"] == prev["failure"]
    assert "schedule_reuse" not in alt
    assert alt["profile_sha256"] == alt["service_receipt"]["profile_sha256"] == "second"
    alt["service_receipt"]["gap"]["evidence"].clear()
    assert prev == failed()[1]


@pytest.mark.parametrize("scope,key,val", [
    ("raw", "buffer_phase_domain_unused", False), ("raw", "buffer_phase_supplement", {}),
    ("raw", "calendar_demand_pruned", 0), ("raw", "failure_event", "read"),
    ("raw", "available", True), ("raw", "score_available", True), ("raw", "failure", "other gap"),
    ("raw", "profile_payload_sha256", "second"), ("raw", "input_sha256", "other"),
    ("raw", "execution_context_sha256", "different"), ("gap", "limit_relaxed", True),
    ("gap", "limit", 0), ("gap", "limit", True), ("gap", "stage", "repeated-task-visits"),
    ("gap", "duration_available", True), ("gap", "domain", "memory"),
    ("receipt", "status", "scheduled"), ("result", "predicted_ns", 2.0),
    ("result", "original_task_limit_failure", "task budget"), ("evidence", "limit", 7),
])
def test_other_failure_has_no_sharing_authority(scope, key, val):
    raw, res = failed()
    rec = res["service_receipt"]
    targets = dict(raw=raw, result=res, gap=raw["service_gap"], receipt=rec, evidence=rec["gap"]["evidence"])
    targets[scope][key] = val
    if scope == "gap":
        targets["evidence"][key] = val
    assert not same_exhausted_search(raw, res, "arm", "grid")

"""The same experimental evidence must govern width pruning, event use and fallback."""
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.core.cost import DEFAULT_ADMISSION
from triton.backends.hcu.layout_opt.core.failures import LOGICAL_CHANGE, decision_gap, score_gap
from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog
from triton.backends.hcu.layout_opt.core.profiles import UNVALIDATED_SCAN_SERVICES
from triton.backends.hcu.layout_opt.core.receipts import service_receipt
from triton.backends.hcu.layout_opt.policy.eligibility import (
    MULTIPLE_RESIDENT_ROUNDS, POLICY, active_policy, audit_widths,
)
from triton.backends.hcu.layout_unified_scoring import event_evidence
from triton.backends.hcu.layout_wave_width_preselection import choose_width


def manager(policy=POLICY):
    return SimpleNamespace(has_partition_issue_bounds=False, partition_saturated_single_cta=False,
                           profiles=[("payload", "p", "v3")], partitions=4, policy=policy)


def candidate(w, ns, limits=(), extra=()):
    row = dict(predicted_ns=ns, deployment_ineligible_reasons=limits, profile_sha256="p")
    return dict(num_warps=w, trial=0, scenarios=[row, *extra], input_sha256=str(w),
                materialized_input_sha256=str(w))


def test_scenario_policy_is_explicit_and_paired():
    service = dict(schema="early-analytic-service-profile-v3", hardware_profile=dict(
        target="gfx936", wave_size=64, resources=dict(compute_units=dict(value=80))))
    active = dict(service, layout_opt_policy=POLICY)
    assert active_policy([service, service], True) is None
    assert active_policy([active, active], True) == POLICY
    with pytest.raises(ValueError):
        active_policy([active], False)
    for wrong in (service, dict(active, schema="other"), dict(active, layout_opt_policy=""),
                  dict(active, layout_opt_policy="unknown"), dict(active, hardware_profile={})):
        with pytest.raises(ValueError):
            active_policy([active, wrong], True)


@pytest.mark.parametrize("role", ["reference", "candidate"])
def test_applicability_retains_time_and_opens_only_unproved_decisions(role):
    ref, alt = candidate(8, 80), candidate(2, 100)
    row = ref if role == "reference" else alt
    row["scenarios"][0]["deployment_ineligible_reasons"] = [MULTIPLE_RESIDENT_ROUNDS]
    old = event_evidence(ref, alt, manager(None))
    assert old["comparable"] and old["blocked"]
    evidence = event_evidence(ref, alt, manager())
    assert not evidence["comparable"] and not evidence["admitted"] and not evidence["blocked"]
    assert evidence["rejection"] == "missing-" + role + "-cost"
    assert evidence["event_applicability"][role][0]["gap"] == MULTIPLE_RESIDENT_ROUNDS
    assert ref["scenarios"][0]["predicted_ns"] == 80 and alt["scenarios"][0]["predicted_ns"] == 100
    # An independent, applicable scenario still has the power to reject.
    ref["scenarios"].append(dict(profile_sha256="q", predicted_ns=100))
    alt["scenarios"].append(dict(profile_sha256="q", predicted_ns=100))
    rejected = event_evidence(ref, alt, manager())
    assert rejected["blocked"] and not rejected["admitted"]
    assert rejected["rejection"] == "candidate-advantage-below-minimum"


def test_hard_constraints_are_independent_of_residency_applicability():
    ref, alt = candidate(8, 100, [MULTIPLE_RESIDENT_ROUNDS]), candidate(2, 50, [UNVALIDATED_SCAN_SERVICES])
    evidence = event_evidence(ref, alt, manager())
    assert evidence["blocked"] and evidence["rejection"] == UNVALIDATED_SCAN_SERVICES
    alt.update(ordinary_event_identity_conflict="inconsistent ABI")
    assert event_evidence(ref, alt, manager())["rejection"] == "inconsistent ABI"


def test_one_sided_quote_and_complete_original_margin():
    ref, alt = candidate(8, None), candidate(2, 1)
    assert not event_evidence(ref, alt, manager())["admitted"]
    assert not event_evidence(ref, alt, manager())["blocked"]
    ref["scenarios"][0]["predicted_ns"] = DEFAULT_ADMISSION.minimum_speedup
    evidence = event_evidence(ref, alt, manager())
    assert evidence["blocked"] and decision_gap(evidence).terminal
    ref["scenarios"][0]["predicted_ns"] = 1.2
    evidence = event_evidence(ref, alt, manager())
    assert evidence["admitted"] and decision_gap(evidence) is None


def test_ordinary_time_cannot_bound_unseen_candidates():
    rows = [candidate(4, 80), candidate(8, 130, [MULTIPLE_RESIDENT_ROUNDS])]
    receipt = choose_width(rows, [4, 8], manager())
    assert receipt["state"] == "single-width"
    audited = audit_widths(receipt, rows, [4, 8])
    assert audited["state"] == "retained-without-width-bound"
    assert audited["width_pool"] == [4, 8] and audited["proposed_exclusions"] == [8]
    assert audited["ordinary_scenarios"][8][0]["gap"] == MULTIPLE_RESIDENT_ROUNDS


@pytest.mark.parametrize("reason, code, terminal", [
    ("resource interval search budget exceeded", "budget-exhausted", False),
    ("unresolved memory access: pointer", "unproved", False),
    ("missing typed semantic service: key", "missing-price", False),
    ("missing buffer concurrency endpoint for x", "missing-price", False),
    (LOGICAL_CHANGE, "invalid-structure", True), ("unknown", "unavailable", False),
])
def test_typed_gaps_keep_raw_reason(reason, code, terminal):
    gap = score_gap(reason)
    assert (gap.code, gap.terminal, gap.detail) == (code, terminal, reason)


def test_receipt_holds_partial_work_without_synthetic_totals():
    raw = dict(profile_payload_sha256="p", input_sha256="i", execution_context_sha256="c",
               failure="unresolved memory access: unknown address", score_available=False,
               global_buffer_linear_pricing=dict(wave_batches=3, mode="workload-v1", partial_schedule=True,
                                                 target_candidate_timings_used=False, deployment_eligible=False,
                                                 batches=[dict(method="workload-boundary", wave_batches=3)]))
    def receipt():
        return service_receipt(raw, ServiceCatalog({}), profile_sha="p", context_sha="c", input_sha="i")
    value = receipt()
    assert value["status"] == "incomplete" and value["gap"]["code"] == "unproved"
    assert value["memory"]["wave_batches"] == {"workload-boundary": 3}
    assert "predicted_ns" not in value and "scheduled_tasks" not in value
    raw["global_buffer_linear_pricing"]["wave_batches"] = 4
    with pytest.raises(ValueError):
        receipt()
    raw.update(input_sha256="other")
    with pytest.raises(ValueError, match="identity"):
        receipt()


def test_pruned_calendar_has_no_computed_time():
    value = service_receipt(dict(calendar_demand_pruned=20), ServiceCatalog({}), profile_sha="p",
                            context_sha="c", input_sha="i")
    assert value["status"] == "pruned" and value["gap"]["terminal"]
    assert "predicted_ns" not in value


def test_derived_throughput_compares_only_applicable_pairs():
    ref, alt = candidate(8, 90, [MULTIPLE_RESIDENT_ROUNDS]), candidate(2, 70)
    run = manager()
    run.has_partition_issue_bounds = True
    ref["scenarios"][0].update(critical_path_ns=20, resource_demand_ns=68, valu_partition_demand_ns=68)
    alt["scenarios"][0].update(critical_path_ns=21, resource_demand_ns=67, valu_partition_demand_ns=52)
    evidence = event_evidence(ref, alt, run)
    assert not evidence["blocked"] and not evidence["admitted"] and not evidence["comparable"]
    assert evidence["throughput_bound_speedups"] == [None]
    ref["scenarios"][0].update(deployment_ineligible_reasons=[])
    covered = event_evidence(ref, alt, run)
    assert covered["blocked"] and covered["rejection"] == "valu-throughput-bound-advantage-below-minimum"

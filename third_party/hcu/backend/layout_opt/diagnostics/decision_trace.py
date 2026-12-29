"""Account for the final decision without re-running any provider or backend."""

from collections import Counter, defaultdict

from ..core.failures import decision_gap
from ..core.identity import candidate_key
from ..core.profiles import deployment_limits
from ..policy.eligibility import POLICY, applicability


def _evidence(row):
    """Index the detailed service receipts instead of copying potentially large geometry."""
    evidence = []
    for index, scenario in enumerate(row.get("scenarios", ())):
        receipt = scenario.get("service_receipt") or {}
        gap = receipt.get("gap") or {}
        evidence.append(dict(
            scenario=index, profile_sha256=scenario.get("profile_sha256"),
            status=receipt.get("status", "not-evaluated"),
            gap=gap.get("code"), domain=gap.get("domain"), action=gap.get("next_action"),
            deployment_limits=sorted(deployment_limits(scenario)), applicability=applicability(scenario),
            assumed=receipt.get("assumed_parameters"),
            partial_evidence=bool(gap.get("evidence") or receipt.get("regions") or receipt.get("memory"))))
    return evidence


def _outcome(key, decision, *, reference, selected, attempted, removed, skipped, admitted, action):
    """The last gate reached owns the disposition, including a failed backend attempt."""
    if key == reference:
        return "default-restored" if action == "compiler-default" else "reference"
    if key == selected:
        return "deployed"
    if attempted:
        return "backend-rejected"
    if key in skipped:
        return skipped[key]
    if key in removed:
        return "risk-rejected"
    if key in admitted:
        return "qualified-not-attempted"
    if decision is None:
        return "reference-alias" if reference else "reference-unavailable"
    gap = decision_gap(decision)
    if gap is not None:
        return gap.code if gap.terminal else "providers-exhausted"
    return "not-queued"


def decision_trace(report):
    """One entry per frozen row. The reference and its aliases never become challengers."""
    pool = report.get("unified_cost") or {}
    action = report.get("deployment_action")
    reference = tuple(pool.get("reference") or ())
    selected = ((report["selected_num_warps"], report["selected_trial"])
                if action == "analytic-layout" else ())
    risk = report.get("wave_risk") or {}
    removed = {candidate_key(item): item.get("reason") for item in risk.get("removed", ())}
    retained = {tuple(v) for v in risk.get("retained", ())}
    secondary = report.get("wave_secondary") or {}
    skipped = {tuple(item["key"]): item["reason"] for item in secondary.get("skipped", ())}
    decisions = {candidate_key(item): item for item in pool.get("decisions", ())}
    admitted = {candidate_key(item): i for i, item in enumerate(pool.get("admitted", ()))}
    attempts = defaultdict(list)
    for i, attempt in enumerate(report.get("backend_attempts", ())):
        attempts[candidate_key(attempt)].append(dict(index=i, status=attempt.get("status"),
                                                      reason=attempt.get("reason")))
    entries = []
    for row in report.get("unified_rows", ()):
        key = candidate_key(row)
        decision = decisions.get(key)
        gate = _outcome(key, decision, reference=reference, selected=selected, attempted=attempts[key],
                        removed=removed, skipped=skipped, admitted=admitted, action=action)
        # Secondary eligibility is a separate, narrowly scoped retry. Its
        # skipped reason belongs to that retry, even after a prior admission.
        item = decision or {}
        entries.append(dict(num_warps=key[0], trial=key[1], input_sha256=row.get("input_sha256"),
                            materialized_input_sha256=row.get("materialized_input_sha256"),
                            scenarios=_evidence(row), source=item.get("source"),
                            providers=item.get("evidence_sources", []), comparable=bool(item.get("comparable")),
                            closed=bool(item.get("blocked")), rejection=item.get("rejection"),
                            admitted_rank=admitted.get(key), risk_reason=removed.get(key),
                            risk_reviewed=key in removed or key in retained,
                            secondary_reason=skipped.get(key), attempts=attempts[key], disposition=gate))
    return dict(schema="layout-decision-trace-v1", policy=report.get("layout_opt_policy", POLICY),
                reference=reference or None,
                profiles=report.get("unified_profiles", []), ranked=pool.get("admitted_sha256"),
                threshold=report.get("unified_minimum_speedup"), secondary=bool(secondary),
                action=action, fallback_reason=report.get("fallback_reason"), selected=selected or None,
                counts=dict(Counter(entry["disposition"] for entry in entries)), entries=entries,
                target_timings_used=False)

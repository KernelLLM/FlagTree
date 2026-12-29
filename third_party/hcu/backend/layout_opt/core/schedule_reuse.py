"""Proof and receipt for the reuse of an exact, complete schedule."""

from copy import deepcopy


def may_share_schedule(raw, result):
    return (raw.get("buffer_phase_domain_unused") is True and "buffer_phase_supplement" not in raw
            and raw.get("score_available") is True and result["predicted_ns"] is not None
            and result.get("service_receipt", {}).get("status") == "scheduled"
            and not result.get("failure") and "calendar_demand_pruned" not in raw
            and "original_task_limit_failure" not in result)


def reuse_schedule(source, profile_sha, basis):
    # Preserve the actually evaluated profile for independent audit. Receipts
    # have nested mutable members that consumers must not share across rows.
    result = deepcopy(source)
    result["schedule_reuse"] = dict(reason="unused-buffer-phase-domain",
                                    evaluated_profile_sha256=source["profile_sha256"],
                                    common_profile_sha256=basis[0], phase_domain_sha256=basis[1])
    result["profile_sha256"] = profile_sha
    result["service_receipt"]["profile_sha256"] = profile_sha
    return result


def same_exhausted_search(raw, result, fingerprint, context):
    """Only a complete, identical interval search may repeat its budget outcome.

    This is a negative result, never a duration. The caller still checks the
    entire non-phase profile, verified lookup domain, budget and cutoff. Native
    evidence is required for the phase domain to be unused on this failure.
    """
    gap = raw.get("service_gap") or {}
    receipt = result.get("service_receipt") or {}
    return (raw.get("score_available") is False and raw.get("available") is False
            and raw.get("failure") == "resource interval search budget exceeded"
            and raw.get("failure_event") is None
            and raw.get("buffer_phase_domain_unused") is True and "buffer_phase_supplement" not in raw
            and "calendar_demand_pruned" not in raw and "original_task_limit_failure" not in result
            and raw.get("input_sha256") == fingerprint and raw.get("execution_context_sha256") == context
            and raw.get("profile_payload_sha256") == result.get("profile_sha256")
            and gap.get("stage") == "calendar-interval-search" and gap.get("domain") == "budget"
            and gap.get("limit_relaxed") is False and gap.get("duration_available") is False
            and type(gap.get("limit")) is int and gap["limit"] > 0
            and receipt.get("status") == "incomplete" and result.get("predicted_ns") is None
            and (receipt.get("gap") or {}).get("evidence") == gap)


def repeat_exhausted_search(source, profile_sha):
    # Preserve independent mutable objects and the exact failure record.
    # A failed calendar has no schedule, so it must not carry schedule_reuse.
    result = deepcopy(source)
    result["profile_sha256"] = profile_sha
    result["service_receipt"]["profile_sha256"] = profile_sha
    return result

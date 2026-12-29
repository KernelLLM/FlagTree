"""Scope of a comparison. A conditional estimate never clears a physical veto."""

from ..core.cost import (
    RESOURCE_ADMISSION_SOURCE, RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_ENVELOPE_REGRESSION,
    RESOURCE_NOMINAL_MARGIN, RESOURCE_NO_INDEPENDENT_REDUCTION, RESOURCE_UNKNOWN_ALLOCATION,
    RESOURCE_UNPRICED_WORK, RESOURCE_MISSING_LDS_MODE, RESOURCE_LOST_ISSUE_PARTITIONS,
    resource_capacity_losses, valid_cost, DEFAULT_ADMISSION,
)
from ..core.profiles import UNIFIED_V2

VERSION = "scoped-evidence-v10-local-direction"
_MATRIX_PROXY = frozenset({
    RESOURCE_NOMINAL_MARGIN, RESOURCE_NO_INDEPENDENT_REDUCTION, RESOURCE_UNKNOWN_ALLOCATION,
    RESOURCE_UNPRICED_WORK, RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_ENVELOPE_REGRESSION,
})
_SUPPLEMENTAL_REASONS = _MATRIX_PROXY | {RESOURCE_MISSING_LDS_MODE}


def _missing_event_pair(previous, event):
    return (event and event.get("source") == "unified-event-calendar"
            and event.get("rejection") in {"missing-reference-cost", "missing-candidate-cost"}
            and not event.get("admitted") and not event.get("blocked") and not event.get("comparable")
            and previous.get("materialized_input_sha256")
            and previous["materialized_input_sha256"] == event.get("materialized_input_sha256")
            and (previous["num_warps"], previous["trial"]) == (event["num_warps"], event["trial"]))


def may_compare_normal_service(previous, event, *, scope):
    """Route an incomplete pair to the model that can price the missing work.

    This check grants a comparison, never admission. The matrix path can
    recheck the issue-partition proxy against actual matrix work at every
    scheduler slot. Verified launch limits and other capacity losses stay
    terminal.
    """
    if scope not in ("matrix", "nonmatrix"):
        raise ValueError("unknown Normal service scope")
    if (previous.get("admitted") or previous.get("source") != RESOURCE_ADMISSION_SOURCE
            or previous.get("whole_kernel_time") is True or not _missing_event_pair(previous, event)):
        return False
    reasons = set(previous.get("resource_rejections") or ())
    scoped = previous.get("service_scope")
    allowed = _SUPPLEMENTAL_REASONS
    if scope == "matrix":
        if scoped not in (None, "matrix"):
            return False
        allowed = allowed | {RESOURCE_LOST_ISSUE_PARTITIONS}
    elif scoped or requires_service_comparison(previous):
        return False
    return (RESOURCE_UNPRICED_WORK in reasons and reasons <= allowed
            and previous.get("rejection") in reasons | {None, "resource-comparison-unavailable"})


def requires_service_comparison(previous):
    """Partial structural gains cannot settle a different unpriced service."""
    state = previous.get("service_state")
    return (state == "matrix-comparison-required" or
            (state and state != "local-work-covered" and previous.get("service_scope") != "matrix"))


def width_authority(previous):
    """Return the scope at which a width comparison can proceed."""
    if previous["trial"] or previous.get("admitted") or requires_service_comparison(previous):
        return "terminal"
    reasons = previous.get("resource_rejections") or ()
    if resource_capacity_losses(reasons):
        return "capacity-veto"
    if not previous.get("blocked") and not previous.get("comparable"):
        return "open"
    if previous["source"] != RESOURCE_ADMISSION_SOURCE or previous.get("comparable") is not True:
        return "terminal"
    if previous.get("rejection") == RESOURCE_NOMINAL_MARGIN and list(reasons) == [RESOURCE_NOMINAL_MARGIN]:
        return "margin-only"
    if (previous.get("blocked") and previous.get("whole_kernel_time") is not True
            and previous.get("rejection") in (RESOURCE_ENVELOPE_REGRESSION, RESOURCE_CTA_DEMAND_INCREASE)
            and previous["rejection"] in reasons and RESOURCE_UNPRICED_WORK in reasons
            and set(reasons) <= _MATRIX_PROXY):
        return "matrix-proxy"
    return "terminal"


def matrix_review(policy, previous, event, reference, arm, gain, *, admission=DEFAULT_ADMISSION):
    """Only a verified, wider, unchanged dot program can replace a partial estimate.

    The ordinary width comparison has already checked all regional payload,
    synchronization, capacity and issue penalties. Require an independent feed
    check in the caller; no secondary or equal-payload retry for this path.
    """
    if (policy != UNIFIED_V2 or width_authority(previous) != "matrix-proxy"
            or event.get("rejection") != "missing-reference-cost" or event.get("blocked")
            or event.get("admitted") or event.get("comparable")
            or (event.get("num_warps"), event.get("trial")) != (previous["num_warps"], 0)
            or event.get("source") != "unified-event-calendar"
            or not previous.get("materialized_input_sha256")
            or previous["materialized_input_sha256"] != event.get("materialized_input_sha256")
            or not valid_cost(gain) or not admission.qualifies_speedup(gain)):
        return False
    return (arm["width"] == previous["num_warps"] > reference["width"]
            and bool(reference["program"]) and reference["program"] == arm["program"]
            and all(side.get("normal_sha256") and side.get("normal_with_abi_sha256")
                    for side in (reference, arm)))

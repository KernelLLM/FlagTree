"""Deployment decisions. Only an uncovered pool can enter fallback pricing."""

from dataclasses import dataclass

from ..core.cost import SECONDARY_ADMISSION, valid_cost
from ..core.identity import candidate_key

NO_PROPOSAL = "no-qualified-unified-cost"
FILTERED_ALL = "wave-risk-filtered-all"


@dataclass(frozen=True)
class WaveProposal:
    key: tuple[int, int]
    policy: str | None
    cost: dict | None = None
    normal_sha: str | None = None
    prepared: tuple | None = None  # frozen normal TTGIR and private launch metadata

    post_layout: object | None = None  # separately bound, verified normal suffix

    def backend_identity(self, row):
        # An ordinary prefix can produce several different normal layouts.
        # The descriptor-bound suffix, not its rank, identifies each retry.
        parent = row["num_warps"], row["materialized_input_sha256"]
        if self.post_layout is None:
            return parent
        return (*parent, self.post_layout.binding["normal_with_abi_sha256"])

    @classmethod
    def priced(cls, choice):
        return cls(candidate_key(choice), choice["source"], cost=choice,
                   normal_sha=choice.get("normal_projection_sha256"))


def _narrow_event(item, initial):
    gain = item.get("conservative_speedup")
    return (item["source"] == "unified-event-calendar" and item["trial"] == 0
            and item["num_warps"] < initial and item.get("comparable")
            and valid_cost(gain) and SECONDARY_ADMISSION.qualifies_speedup(gain))


def secondary_event_keys(report):
    """The existing event retry takes precedence over any width retry."""
    return [candidate_key(item) for item in report["unified_cost"]["decisions"]
            if item.get("rejection") == "candidate-advantage-below-minimum"
            and _narrow_event(item, report["initial_num_warps"])]


def secondary_request(report):
    """Only an uncovered default with an exact, margin-only t0 miss may reopen pricing."""
    from .decision import active
    if active(report):
        return None
    if (report.get("deployment_action") != "compiler-default"
            or report.get("fallback_reason") != NO_PROPOSAL
            or report.get("backend_attempts") or report["unified_cost"]["admitted"]):
        return None
    eligible = secondary_event_keys(report)
    if not eligible:
        return None
    return dict(eligible=eligible, minimum_speedup=SECONDARY_ADMISSION.minimum_speedup,
                primary_fallback=report["fallback_reason"], primary_ranking=report["frozen_ranking_sha256"],
                primary_elapsed_seconds=report["elapsed_seconds"])


def resolve_secondary(report, reviewed, attempt):
    """Try eligible, risk-retained events in frozen cost order for any budget."""
    audit = report["wave_secondary"]
    ordered = report["unified_cost"]["admitted"]
    if not ordered:
        return None, "secondary-no-qualified-cost"

    audit["first_ranked"] = candidate_key(ordered[0])
    audit["skipped"] = []
    eligible = {tuple(key) for key in audit["eligible"]}
    retained = {candidate_key(item) for item in reviewed}
    for item in ordered:
        key = candidate_key(item)
        if key not in eligible or not _narrow_event(item, report["initial_num_warps"]):
            reason = "secondary-ineligible-winner"
        elif key not in retained:
            reason = "secondary-risk-rejected"
        else:
            audit["winner"] = key
            result = attempt(WaveProposal.priced(item))
            if result is not None:
                return result, None
            del audit["winner"]
            reason = "secondary-backend-rejected"
        audit["skipped"].append(dict(key=key, reason=reason))

    # Report the furthest gate reached, even if later rows failed earlier.
    reasons = {row["reason"] for row in audit["skipped"]}
    if "secondary-backend-rejected" in reasons:
        return None, "secondary-backend-rejected"
    if "secondary-risk-rejected" in reasons:
        return None, "secondary-risk-rejected"
    return None, "secondary-ineligible-winner"


def resolve_wave(admitted, choose_r17, choose_special, attempt, *, choose_width=None):
    """Preserve the frozen order and the old one-shot fallback eligibility."""
    if admitted:
        return _attempt_queue(admitted, attempt)

    choice = choose_r17()
    if choice is not None:
        result = attempt(WaveProposal.priced(choice))
        return result, None if result is not None else "r17-mechanism-winner-backend-rejected"

    proposal = choose_special()
    if proposal is None:
        if choose_width is not None:
            queue, reason = choose_width()
            if reason:
                return None, reason
            if queue:
                return _attempt_queue(queue, attempt)
        return None, NO_PROPOSAL
    result = attempt(proposal)
    return result, None if result is not None else "special-winner-backend-rejected"


def _attempt_queue(admitted, attempt):
    for choice in admitted:
        result = attempt(choice if isinstance(choice, WaveProposal) else WaveProposal.priced(choice))
        if result is not None:
            return result, None
    return None, "frozen-cost-winners-backend-rejected"


def resolve_deployment(report, pool, queue, attempt, *, secondary, choose_r17, choose_special, choose_width):
    """A filtered queue or a rejected proposal cannot start a new fallback chain."""
    if secondary is not None:
        return resolve_secondary(report, queue, attempt)
    if pool["admitted"] and not queue:
        return None, FILTERED_ALL
    if report.get("ordinary_reference_reprice", {}).get("active") and not queue:
        return None, "ordinary-reference-no-qualified-event"
    return resolve_wave(queue, choose_r17, choose_special, attempt, choose_width=choose_width)

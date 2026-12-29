"""Stable gap kinds for native contracts, legacy diagnostics and policy receipts."""

from dataclasses import asdict, dataclass


def classify_failure(reason):
    """Classify a proof or scoring failure without discarding the original reason."""
    reason = reason.lower()
    if "budget" in reason:
        return "budget"
    if reason.startswith(("launch argument scope:", "same-axis launch argument source")):
        return "implementation"
    if "missing typed semantic service" in reason:
        return "operation"
    if reason.startswith(("missing buffer concurrency endpoint", "missing typed reduction service")):
        return "service"
    if any(term in reason for term in ("implementation contract", "unpriced semantic operation",
                                       "reduction requires", "reduction packet", "shared strategy",
                                       "service contract", "layout conversion")):
        return "implementation"
    if any(term in reason for term in ("unresolved memory", "address", "descriptor range",
                                       "lane predicate", "geometry", "control flow", "control path", "loop bound",
                                       "execution scene", "data-dependent", "mask proof")):
        return "execution"
    if "capacity" in reason:
        return "capacity"
    return "unclassified"


LOGICAL_CHANGE = "candidate changed logical shapes, types, attributes or SSA"


@dataclass(frozen=True)
class Gap:
    """A missing price never asserts a structural impossibility or a duration."""

    code: str
    domain: str
    detail: str
    next_action: str
    terminal: bool = False

    def report(self):
        return asdict(self)


def score_gap(reason, *, pruned=False, control=None):
    """Normalize legacy native text once, retaining the exact original message.

    Only an explicit proof can stop other estimates. Unknown diagnostics default
    to an open gap. The caller retains any verified work alongside this record.
    """
    message = reason or ""
    if pruned:
        return Gap("dominated-bound", "schedule", message, "stop", True)
    if message == LOGICAL_CHANGE:
        return Gap("invalid-structure", "program", message, "stop", True)
    if (control and control.get("status") == "bounded_incomparable"
            and message and control.get("failure") == message):
        return Gap("unproved", "execution", message, "independent-estimate")
    domain = classify_failure(message)
    if domain == "budget":
        return Gap("budget-exhausted", domain, message, "independent-estimate")
    if domain in ("service", "operation"):
        return Gap("missing-price", domain, message, "independent-estimate")
    if domain in ("implementation", "execution", "capacity"):
        return Gap("unproved", domain, message, "independent-estimate")
    return Gap("unavailable", domain, message, "independent-estimate")


def decision_gap(item):
    """Describe the disposition of one provider, independent of source order."""
    reason = item.get("rejection") or ""
    source = item["source"]
    if item.get("admitted"):
        return None
    if item.get("blocked"):
        if reason == LOGICAL_CHANGE:
            return score_gap(reason)
        code = "insufficient-gain" if item.get("comparable") and reason in (
            "candidate-advantage-below-minimum", "below-adoption-margin") else "constraint"
        return Gap(code, source, reason, "stop", True)
    if item.get("comparable"):
        return Gap("insufficient-gain", source, reason, "stop", True)
    return Gap("incomparable", source, reason, "next-provider")

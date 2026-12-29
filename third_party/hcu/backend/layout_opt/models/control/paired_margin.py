"""Conservative paired service margin under shared, possibly unbounded visits."""
from math import isfinite, inf

from ...core.cost import DEFAULT_ADMISSION, WaveCostComparison
from .shared_loop_cost import active_minimum, speedup_floor


def _scenario(classes, delta, candidate, threshold):
    # Activity is a property of the static interval, never filtered by the
    # actual input, the winning resource, or a posteriori visit counts.
    active = {r for r, (lo, hi) in delta.items() if lo != 0 or hi != 0}
    if candidate.keys() != delta.keys():
        raise ValueError("unpaired-visit-service")
    for r, (low, high) in candidate.items():
        a, b = delta[r]
        if not all(map(isfinite, (a, b, low, high))) or a > b or not 0 <= low <= high:
            raise ValueError("invalid-paired-margin")

    def worst(price):
        values = (active_minimum(tree, lambda r: (price(r), r in active)) for _, tree in classes)
        return min((v for v in values if v is not None), default=None)

    def evaluate(ratio):
        # R - ratio*C = (R-C) - (ratio-1)*C. Keep the common difference
        # and charge even an unchanged prologue against the gain threshold.
        return worst(lambda r: delta[r][0] - (ratio - 1.) * candidate[r][1] if r in delta else 0.)

    margin = evaluate(threshold)
    if margin is None:
        return dict(state="neutral")
    out = dict(min_margin_ns=margin if isfinite(margin) else None, negative_unbounded=margin == -inf)
    if not isfinite(margin) or margin <= 0:
        return dict(out, state="unproved-active-margin")
    denominator = worst(lambda r: candidate[r][0] if r in candidate else 0.)
    if denominator is None or not isfinite(denominator) or denominator <= 0:
        return dict(out, state="unproved-positive-candidate")
    ratio = speedup_floor(evaluate, threshold)
    if ratio is None or ratio <= threshold:
        return dict(out, state="unproved-speedup-floor")
    return dict(out, state="proved", speedup_floor=ratio)


def prove(classes, scenarios, candidates, admission=DEFAULT_ADMISSION):
    """Conditional on the priced inventory. Physical admission remains separate."""
    if not classes or not scenarios or scenarios.keys() != candidates.keys():
        raise ValueError("missing-paired-margin-scenarios")
    threshold = admission.minimum_speedup
    if threshold < 1.:
        raise ValueError("invalid-paired-margin-threshold")
    details = {name: _scenario(classes, prices, candidates[name], threshold)
               for name, prices in sorted(scenarios.items())}
    ratios = [(k, v["speedup_floor"]) for k, v in details.items() if v["state"] == "proved"]
    reason = next((s["state"] for s in details.values() if s["state"] not in ("neutral", "proved")), None)
    if not ratios and not reason:
        reason = "no-active-price-difference"
    return dict(scenarios=details, minimum_speedup=threshold, reason=reason,
                scope="active-cta-visits", proved=reason is None)


def compare(proof, *, admission=DEFAULT_ADMISSION):
    """Called only after the local safety and residency guards have passed."""
    if not proof["proved"]:
        return WaveCostComparison(False, False, proof["reason"])
    return admission.compare_speedups(tuple(
        (name, d["speedup_floor"]) for name, d in sorted(proof["scenarios"].items()) if d["state"] == "proved"))

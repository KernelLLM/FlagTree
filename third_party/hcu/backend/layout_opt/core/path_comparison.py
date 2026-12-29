"""Bounds for mutually exclusive branches shared by two frozen layouts."""
from math import fsum, isfinite
from .cost import DEFAULT_ADMISSION, valid_cost
from .decision_evidence import EvidenceResult


def _nonnegative(v):
    return type(v) in (float, int) and (v == 0 or valid_cost(v))


def _interval(pairs, index, grid):
    return [fsum(n * op(p[index] for p in parts) for n, parts in pairs) / grid for op in (min, max)]


def _compare(grouped, grid, uncertain, point, admission):
    # Every group partitions the very same CTAs on both arms. No distribution
    # or independence assumption is needed for the resulting outer bounds.
    if not isinstance(grouped, (list, tuple)) or not grouped:
        return None
    rows = []
    for group in grouped:
        if not isinstance(group, (list, tuple)) or len(group) != 2:
            return None
        n, paths = group
        if (type(n) is not int or n < 1 or not isinstance(paths, (list, tuple)) or len(paths) not in (1, 2)
                or not all(isinstance(p, (list, tuple)) and len(p) == 2 and all(map(_nonnegative, p))
                           and p[0] >= p[1] for p in paths)):
            return None
        rows.append((n, paths))
    if (sum(n for n, _ in rows) != grid or sum(n for n, p in rows if len(p) == 2) != uncertain
            or any(_interval(rows, index, grid) != list(point.get(name) or ())
                   for index, name in enumerate(("reference_bounds", "candidate_bounds")))):
        return None
    # The witness is derived from the very same joint paths, never from a
    # midpoint or independently sampled predicate on the two layouts.
    improving = (sum(n for n, paths in rows if all(x > y for x, y in paths)),
                 sum(n for n, paths in rows if any(x > y for x, y in paths)))
    if "improving_ctas" in point and point["improving_ctas"] != list(improving):
        return None
    lo, hi = point["candidate_bounds"]
    if not valid_cost(lo) or not valid_cost(hi):
        return None
    def delta(k, op):
        return fsum(n * op(x - k * y for x, y in paths) for n, paths in rows) / grid
    # Minimize the signed difference BEFORE aggregating. The positive
    # lower saving divided by the largest candidate is a safe ratio floor.
    low, high = delta(1, min), delta(1, max)
    margin = delta(admission.minimum_speedup, min)
    lower = 1.0 + low / hi
    if not all(map(isfinite, (low, high, margin, lower))):
        return None
    return low, high, margin, lower, improving


def _evaluate_paths(proof, expected_pair, admission):
    grid, uncertain = proof.get("grid"), proof.get("uncertain_ctas")
    points = proof.get("scenarios") or {}
    if (type(grid) is not int or grid <= 0 or type(uncertain) is not int or not 0 <= uncertain <= grid
            or not isinstance(expected_pair, dict)
            or not all(isinstance(expected_pair.get(side), dict)
                       and expected_pair[side].get("normal_sha256")
                       and expected_pair[side].get("normal_with_abi_sha256")
                       for side in ("reference", "candidate"))
            or proof.get("paired_identity") != expected_pair or not points
            or proof.get("expected_scenarios") != sorted(points)
            or not all(isinstance(k, str) and k for k in points)):
        return EvidenceResult(reason="unmatched-coupled-visit-proof"), ()
    entries = []
    for name, point in sorted(points.items()):
        check = _compare(point.get("coupled_paths"), grid, uncertain, point, admission)
        if not check:
            return EvidenceResult(reason="uncovered-coupled-path"), ()
        entries.append((name, *check))
    low = min(x[1] for x in entries)
    high = max(x[2] for x in entries)
    margin = min(x[3] for x in entries)
    floor = min(x[4] for x in entries)
    qualifies = admission.qualifies_speedup(floor) and margin > 0
    result = EvidenceResult(comparable=True, qualifies=qualifies, minimum_speedup=floor,
                            improving_ctas=(min(x[5][0] for x in entries), max(x[5][1] for x in entries)),
                            direction="faster" if low > 0 else "non-regressing" if high > 0 else "tie",
                            delta_ns=(low, high), margin_ns=margin,
                            reason=None if qualifies else "below-adoption-margin",
                            scenario_speedups=tuple((x[0], x[4]) for x in entries))
    return result, entries


def compare_paths(proof, expected_pair, *, admission=DEFAULT_ADMISSION):
    """Return a direction and a conditional price separately from structural authority."""
    result, _ = _evaluate_paths(proof, expected_pair, admission)
    return result


def bound_scenario_paths(proof, expected_pair, check, *, admission=DEFAULT_ADMISSION):
    """Recheck the same joint path partitions before exposing per-scenario bounds."""
    try:
        result, entries = _evaluate_paths(proof, expected_pair, admission)
    except (AttributeError, TypeError, ValueError, ArithmeticError):
        return None
    if not result.comparable or result != check:
        return None
    partitions = {
        tuple((count, len(paths)) for count, paths in point["coupled_paths"])
        for point in proof["scenarios"].values()
    }
    if len(partitions) != 1:
        return None
    return {name: [low, high] for name, low, high, *_ in entries}

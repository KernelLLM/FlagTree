"""Relations for certified differences (reference minus candidate).

The caller supplies a complete, bound set of scenarios. A positive upper
endpoint is not a witness. Never round an adverse lower bound up to zero.
"""
from math import isfinite


def comparison(intervals):
    """One loss convention for durations, signed differences and ratio margins.

    Inputs are matched savings [reference-candidate] or [ratio-threshold]
    in one unit/basis. For each scenario the largest possible loss is -low.
    A positive upper saving alone is never a witness of improvement.
    """
    worst = best = possible = None
    try:
        for low, high in intervals:
            if (not all(type(x) in (int, float) and isfinite(x) for x in (low, high))
                    or high < low):
                return None
            worst = -low if worst is None else max(worst, -low)
            best = -low if best is None else min(best, -low)
            possible = -high if possible is None else min(possible, -high)
    except (TypeError, ValueError, OverflowError):
        return None
    if worst is None:
        return None
    direction = ("strict" if worst < 0 else "weak" if worst == 0 and best < 0 else
                 "equivalent" if worst == best == possible == 0 else "uncertain")
    return dict(worst=worst, best=best, possible=possible, dominance=direction)


def classify(intervals):
    verdict = comparison(intervals)
    return verdict["dominance"] if verdict else "uncertain"


def unique_winner(proofs):
    """Choose a sole weak offer or one that dominates *every* peer.

    Bounds in distinct domains have no common unit of comparison. A tie
    between identical services may be resolved by a smaller resource
    footprint only when every component has a non-increasing cost.
    """
    def dominates(a, b):
        if a["domain"] != b["domain"] or a["bounds"].keys() != b["bounds"].keys():
            return False
        x, y = a["bounds"], b["bounds"]
        gaps = [x[k][0] - y[k][1] for k in x]
        if any(d < 0 for d in gaps):
            return False
        if any(d > 0 for d in gaps):
            return True
        # Equal envelopes with an uncertain interior do not prove a tie.
        if not all(x[k][1] == y[k][0] for k in x):
            return False
        p, q = a.get("resources"), b.get("resources")
        return (bool(p) and bool(q) and p.keys() == q.keys()
                and all(type(v) is int and v >= 0 for v in (*p.values(), *q.values()))
                and all(p[k] <= q[k] for k in p) and p != q)

    winners = [k for k, p in proofs.items() if all(j == k or dominates(p, q) for j, q in proofs.items())]
    return winners[0] if len(winners) == 1 else None

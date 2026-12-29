"""Fixed-reference decisions for independently calibrated ordinary phases."""

from ..core.cost import MINIMUM_SPEEDUP, WaveAdmission, WaveCost
from ..core.identity import candidate_key
from ..models.calibrated import PAGED, RECURRENCE


def _stable_recurrence(points):
    """The conditional phase requires agreement of all calibrated processes."""
    if not points:
        return None
    states = tuple(name for name, _ in points[0].scenarios)
    if not states or any(tuple(k for k, _ in t.scenarios) != states for t in points):
        return None
    stable = set()
    for i in range(len(states)):
        best = min(points, key=lambda t: t.scenarios[i][1])
        close = [t.key for t in points if t.key[0] == best.key[0]
                 and t.scenarios[i][1] <= 1.01 * best.scenarios[i][1]]
        stable.add(min(close, key=lambda key: key[1]))
    return next(iter(stable)) if len(stable) == 1 else None


def _cost(point, source, *, reference):
    cost = point.as_cost(source, point.facts["calibration_sha256"])
    if source != RECURRENCE:
        return cost
    # For the disjoint remainder the conservative margin is an interval
    # comparison. Typical process observations are only the stability test.
    interval = point.facts["lower_ns" if reference else "upper_ns"]
    return WaveCost(cost.basis, tuple((state, value) for (state, _), value
                                      in zip(cost.scenarios_ns, interval, strict=True)))


def compare_phase(source, terms, rows, reference, *, minimum=MINIMUM_SPEEDUP):
    """Return paired evidence, never mix a one-sided phase price with a proxy."""
    keys = {candidate_key(row): row for row in rows}
    points = {term.key: term for term in terms}
    if (len(points) != len(terms) or len(keys) != len(rows) or not set(points) <= set(keys)
            or any(t.kind != "kernel" or not t.normal_sha or not t.facts.get("normal_with_abi_sha256")
                   for t in terms)):
        raise ValueError("invalid physical scope for calibrated comparison")
    if reference not in points:
        return []
    base = points[reference]
    before = _cost(base, source, reference=True)
    policy = WaveAdmission(minimum)
    stable = None
    if source == RECURRENCE:
        if set(keys) != set(points):
            return []
        stable = _stable_recurrence(terms)
    comparisons = []
    for key, point in points.items():
        if key == reference:
            continue
        row = keys[key]
        after = _cost(point, source, reference=False)
        result = policy.compare(before, after)
        rejection = result.reason
        comparable = result.comparable
        if result.comparable and source == PAGED:
            if point.facts["calibrated_reference"] != base.facts["physical_key"]:
                comparable, rejection = False, "calibrated-reference-mismatch"
            elif not point.facts["independent_robust_gain"]:
                rejection = "independent-cache-comparison-failed"
        if source == RECURRENCE and key != stable and result.comparable:
            rejection = "unstable-recurrence-process-order"
        admitted = comparable and not rejection and result.qualifies
        comparisons.append(dict(
            num_warps=key[0], trial=key[1], source=source,
            materialized_input_sha256=row["materialized_input_sha256"],
            first_visible_wave_budget=row.get("first_visible_wave_budget", key[1]),
            baseline_normal_sha256=base.normal_sha, normal_projection_sha256=point.normal_sha,
            normal_pair=dict(reference=base.facts["normal_with_abi_sha256"],
                             candidate=point.facts["normal_with_abi_sha256"]),
            admitted=admitted, comparable=comparable, blocked=comparable and not admitted,
            rejection=rejection, calibration_sha256=point.facts["calibration_sha256"],
            scope=point.scope, basis=before.basis, minimum_speedup=policy.minimum_speedup,
            scenario_speedups=dict(result.scenario_speedups) if comparable else {},
            conservative_speedup=result.minimum_speedup if comparable else None))
    return comparisons

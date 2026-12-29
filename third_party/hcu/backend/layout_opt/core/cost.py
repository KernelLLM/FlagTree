"""Candidate-local cost semantics shared by static layout scoring paths."""

import math
from dataclasses import dataclass


MINIMUM_SPEEDUP = 1.10


RESOURCE_ADMISSION_SOURCE = "unified-resource-traffic-tie-issue"
RESOURCE_UNPRICED_WORK = "unpriced-dot-atomic-or-layout"
RESOURCE_UNKNOWN_ALLOCATION = "incomparable-live-or-LDS-allocation"
RESOURCE_MISSING_LDS_MODE = "missing-projected-LDS-mode-proof"
RESOURCE_LOST_ISSUE_PARTITIONS = "lost-issue-partitions"
RESOURCE_LOST_RESIDENT_WAVES = "lost-resident-waves"
RESOURCE_LOST_PROJECTED_WAVES = "lost-projected-resident-waves"
RESOURCE_ENVELOPE_REGRESSION = "shared-scenarios-regression"
RESOURCE_CTA_DEMAND_INCREASE = "per-CTA-demand-increases"
RESOURCE_NOMINAL_MARGIN = "nominal-or-loop-advantage-below-minimum"
RESOURCE_NO_INDEPENDENT_REDUCTION = "no-distinct-resource-reduction"

_RESOURCE_MISSING_PRICE = frozenset({RESOURCE_UNPRICED_WORK, RESOURCE_UNKNOWN_ALLOCATION, RESOURCE_MISSING_LDS_MODE})
_RESOURCE_CAPACITY_LOSSES = frozenset({RESOURCE_LOST_ISSUE_PARTITIONS, RESOURCE_LOST_RESIDENT_WAVES,
                                       RESOURCE_LOST_PROJECTED_WAVES})
_RESOURCE_HARD_REJECTIONS = _RESOURCE_CAPACITY_LOSSES | {RESOURCE_ENVELOPE_REGRESSION, RESOURCE_CTA_DEMAND_INCREASE}
_SHARED_EXCHANGE_REQUIRED = frozenset({RESOURCE_UNPRICED_WORK, RESOURCE_MISSING_LDS_MODE})
_SHARED_EXCHANGE_ALLOWED = _RESOURCE_MISSING_PRICE | {RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_NOMINAL_MARGIN,
                                                     RESOURCE_NO_INDEPENDENT_REDUCTION}


def resource_price_missing(reasons):
    return not _RESOURCE_MISSING_PRICE.isdisjoint(reasons)


def resource_capacity_losses(reasons):
    return _RESOURCE_CAPACITY_LOSSES.intersection(reasons)


def effective_resource_gates(record):
    """Use the same pair-specific discharge for initial and final review."""
    review = record.get("service_review") or {}
    gates = record.get("rejected", ())
    if (not review.get("reference_sha256") or not review.get("candidate_sha256")
            or review["candidate_sha256"] != record.get("physical_input_sha256")):
        return gates
    if (review.get("state") == "matrix-comparison-required" and review.get("scope") == "matrix"
            and RESOURCE_UNPRICED_WORK in gates):
        return [g for g in gates if g != RESOURCE_LOST_ISSUE_PARTITIONS]
    if (review.get("state") == "local-work-covered" and review.get("scope") in ("scan", "gather")
            and review.get("difference", {}).get("proved") is True and gates == [RESOURCE_UNPRICED_WORK]):
        return []
    return gates


def resource_gate_outcome(gates, *, price_comparable, supply_comparable):
    """Return the first blocking reason and whether the comparison stays open."""
    missing = resource_price_missing(gates)
    hard = next((reason for reason in gates if reason in _RESOURCE_HARD_REJECTIONS), None)
    if hard:
        return hard, False
    if not missing and price_comparable and RESOURCE_NOMINAL_MARGIN in gates:
        return RESOURCE_NOMINAL_MARGIN, False
    if missing or not supply_comparable:
        return None, True
    return next(iter(gates), None), False


def can_refine_unpriced_resource_work(decision, *, require_nonregressing_envelope=False):
    if decision["source"] != RESOURCE_ADMISSION_SOURCE:
        return False
    reasons = set(decision.get("resource_rejections", ()))
    return (RESOURCE_UNPRICED_WORK in reasons and not resource_capacity_losses(reasons)
            and (not require_nonregressing_envelope or RESOURCE_ENVELOPE_REGRESSION not in reasons))


def can_refine_resource_shared_exchange(gates):
    reasons = set(gates)
    return _SHARED_EXCHANGE_REQUIRED <= reasons <= _SHARED_EXCHANGE_ALLOWED


def has_aggregate_execution(work):
    """A native structure can be available while execution mass is unpriced."""
    return work.get("available") and work.get("aggregate_execution_available") is not False


def valid_cost(value):
    """Whether a duration or ratio has a finite, strictly positive estimate."""
    if type(value) not in (int, float) or value <= 0:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class WaveCost:
    """Nanoseconds on one pricing basis, with the primary scenario first.

    The basis identifies the estimator and the shared pricing context. Missing
    estimates are retained as None, so an unsupported scenario cannot become
    a faster zero-cost alternative. Scenario order is part of the contract.
    """

    basis: str
    scenarios_ns: tuple[tuple[str, float | None], ...]

    @property
    def primary_ns(self):
        return self.scenarios_ns[0][1] if self.scenarios_ns else None

    @property
    def report_scenarios_ns(self):
        """Produce JSON-safe estimates; the comparison carries invalidity details."""
        return tuple((name, value if valid_cost(value) else None) for name, value in self.scenarios_ns)

    def has_matching_scenarios(self, other):
        return tuple(name for name, _ in self.scenarios_ns) == tuple(name for name, _ in other.scenarios_ns)

    def _invalid(self):
        if not self.basis or not self.scenarios_ns:
            return "missing"
        names = tuple(name for name, _ in self.scenarios_ns)
        if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            return "invalid-scenarios"
        estimates = tuple(value for _, value in self.scenarios_ns)
        if any(value is not None and not valid_cost(value) for value in estimates):
            return "invalid"
        if any(value is None for value in estimates):
            return "missing"
        return None


@dataclass(frozen=True)
class WaveCostComparison:
    comparable: bool
    qualifies: bool
    reason: str | None
    scenario_speedups: tuple[tuple[str, float], ...] = ()
    minimum_speedup: float | None = None


@dataclass(frozen=True)
class WaveAdmission:
    """Shared strict gain test for paired costs and independent service ratios."""

    minimum_speedup: float = MINIMUM_SPEEDUP

    def __post_init__(self):
        if not valid_cost(self.minimum_speedup):
            raise ValueError("minimum Wave speedup must be finite and positive")

    def qualifies_speedup(self, speedup):
        return speedup > self.minimum_speedup

    def rejects_speedup(self, speedup):
        # A missing or unordered bound is not a numerical rejection.
        return speedup is not None and speedup <= self.minimum_speedup

    @staticmethod
    def shared_scenarios_regress(speedup):
        # The physical envelope uses a non-regression floor, not the gain margin.
        return speedup < 1 - 1e-12

    def calendar_limit_ns(self, reference_ns):
        if not valid_cost(reference_ns):
            return 0.
        return math.nextafter(reference_ns / self.minimum_speedup, math.inf)

    def compare(self, reference, candidate):
        """Qualify a complete pair of scenario prices on the same basis."""
        for role, estimate in (("reference", reference), ("candidate", candidate)):
            invalid = estimate._invalid()
            if invalid is not None:
                return WaveCostComparison(False, False, f"{invalid}-{role}-cost")
        if reference.basis != candidate.basis:
            return WaveCostComparison(False, False, "incomparable-cost-basis")
        if not reference.has_matching_scenarios(candidate):
            return WaveCostComparison(False, False, "incomparable-cost-scenarios")

        ratios = tuple((name, before / after) for (name, before), (_, after) in zip(
            reference.scenarios_ns, candidate.scenarios_ns, strict=True))
        if any(not valid_cost(ratio) for _, ratio in ratios):
            return WaveCostComparison(False, False, "invalid-scenario-speedup")
        return self.compare_speedups(ratios)

    def compare_speedups(self, scenarios):
        """Apply the admission margin to ratios already computed by a pricing model."""
        weakest = min(value for _, value in scenarios)
        qualifies = self.qualifies_speedup(weakest)
        return WaveCostComparison(True, qualifies, None if qualifies else "below-adoption-margin", scenarios, weakest)

    def rejects_quote(self, reference, candidate, comparison):
        """A priced scenario can rule out partial evidence, but cannot admit it."""
        if comparison.comparable:
            return not comparison.qualifies
        if reference.basis != candidate.basis or not reference.has_matching_scenarios(candidate):
            return False
        return any(valid_cost(before) and valid_cost(after) and self.rejects_speedup(before / after)
                   for (_, before), (_, after) in zip(reference.scenarios_ns, candidate.scenarios_ns, strict=True))


DEFAULT_ADMISSION = WaveAdmission()
SECONDARY_ADMISSION = WaveAdmission(1.05)
# For a verified Normal pair only. Legacy callers keep their explicit margin.
DIRECTION_ADMISSION = WaveAdmission(1.0)


def compare_costs(reference, candidate, minimum_speedup=MINIMUM_SPEEDUP):
    """Check paired scenarios against a fixed reference and a strict margin."""
    return WaveAdmission(minimum_speedup).compare(reference, candidate)


def stable_cost_key(primary_ns, *, tie_break=(), conservative_speedup=None):
    """Order one basis by benefit (if used), primary cost, then a stable key."""
    if not valid_cost(primary_ns):
        raise ValueError("ranked Wave cost must be finite and positive")
    if conservative_speedup is None:
        return primary_ns, *tie_break
    if not valid_cost(conservative_speedup):
        raise ValueError("ranked Wave speedup must be finite and positive")
    return -conservative_speedup, primary_ns, *tie_break

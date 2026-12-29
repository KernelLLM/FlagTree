"""Bound pairwise performance evidence independently of deployment ordering."""

import math
from dataclasses import dataclass

from .cost import DEFAULT_ADMISSION, valid_cost
from .dominance import classify


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _nonnegative(value):
    return (type(value) in (int, float) and value >= 0
            and (value == 0 or valid_cost(value)))


def _unique_text(values):
    return all(_text(value) for value in values) and len(values) == len(set(values))


@dataclass(frozen=True)
class PairBinding:
    """Fixed execution context and the two frozen arm identities, including ABI."""

    context: str
    reference: str
    candidate: str

    def valid(self):
        return all(_text(value) for value in (self.context, self.reference, self.candidate))


@dataclass(frozen=True)
class ScenarioBounds:
    """Closed duration bounds in one matching price scenario.

    A producer may exclude an equal, independent common contribution from both
    duration intervals. It must then attest cancellation with `common_proved`
    and give a nonnegative upper bound for that contribution or use None.
    """

    name: str
    reference: tuple[float, float]
    candidate: tuple[float, float]
    common_upper: float | None = 0.0
    common_proved: bool = False

    def __post_init__(self):
        for field in ("reference", "candidate"):
            object.__setattr__(self, field, tuple(getattr(self, field)))


@dataclass(frozen=True)
class DecisionEvidence:
    """Evidence for one candidate against its frozen reference.

    Coverage entries identify disjoint work within the quote. A relative quote
    contains already paired lower speedup bounds and must carry the pricing
    basis of both arms. A physical constraint is issued on its own.
    """

    source: str
    scope: str
    binding: PairBinding
    coverage: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()
    physical_rejection: str | None = None
    scenarios: tuple[ScenarioBounds, ...] = ()
    relative: tuple[tuple[str, float], ...] = ()
    basis: str | None = None
    relative_basis: str | None = None
    diagnostic_only: bool = False

    def __post_init__(self):
        for field in ("coverage", "assumptions", "unresolved", "scenarios"):
            object.__setattr__(self, field, tuple(getattr(self, field)))
        object.__setattr__(self, "relative", tuple(tuple(point) for point in self.relative))


@dataclass(frozen=True)
class EvidenceResult:
    """Comparison and authority across the complete set of bound scenarios."""

    comparable: bool = False
    qualifies: bool = False
    blocked: bool = False
    reason: str | None = None
    direction: str = "uncertain"
    delta_ns: tuple[float, float] | None = None
    minimum_speedup: float | None = None
    margin_ns: float | None = None
    scenario_speedups: tuple[tuple[str, float], ...] = ()
    improving_ctas: tuple[int, int] | None = None
    change_may_be_skipped: bool | None = None


def _direction(lo, hi):
    if lo > 0:
        return "faster"
    if hi < 0:
        return "slower"
    if lo == hi == 0:
        return "tie"
    return "uncertain"


def _duration_bounds(bounds):
    return len(bounds) == 2 and all(_nonnegative(value) for value in bounds) and bounds[0] <= bounds[1]


def _duration_comparison(evidence, admission):
    threshold = admission.minimum_speedup
    differences, ratios, margins = [], [], []
    missing = None
    for scenario in evidence.scenarios:
        if not all(_duration_bounds(bounds) for bounds in (scenario.reference, scenario.candidate)):
            return EvidenceResult(reason="invalid-duration-bounds")
        common = scenario.common_upper
        if common is not None and not _nonnegative(common):
            return EvidenceResult(reason="invalid-common-work-bound")
        if type(scenario.common_proved) is not bool or (common != 0 and not scenario.common_proved):
            return EvidenceResult(reason="unproved-common-work")
        ref_lo, ref_hi = scenario.reference
        cand_lo, cand_hi = scenario.candidate
        differences.append((ref_lo - cand_hi, ref_hi - cand_lo))
        if common is None:
            missing = "unknown-common-work"
            continue
        if cand_hi + common == 0:
            missing = missing or "zero-candidate-cost"
            continue
        # The speedup (r+c)/(a+c) is monotone on this common-work interval.
        # For r >= a its minimum is at c_max. For r < a it is at c=0.
        endpoint = common if ref_lo >= cand_hi else 0
        numerator, denominator = ref_lo + endpoint, cand_hi + endpoint
        if not valid_cost(denominator) or not _nonnegative(numerator):
            return EvidenceResult(reason="invalid-scenario-speedup")
        speedup = numerator / denominator
        # For k >= 1, the lower margin r - k*a - (k-1)*c uses c_max.
        # For k < 1 its minimum is at c=0.
        margin = ref_lo - threshold * cand_hi - max(0.0, threshold - 1.0) * common
        if not _nonnegative(speedup) or not math.isfinite(margin):
            return EvidenceResult(reason="invalid-scenario-speedup")
        ratios.append((scenario.name, speedup))
        margins.append(margin)
    delta = min(lo for lo, _ in differences), max(hi for _, hi in differences)
    direction = _direction(*delta)
    if missing:
        # No denominator is needed at k=1. All common terms have already
        # passed common_proved; this does not relax unrelated missing prices.
        if threshold == 1 and evidence.coverage and missing == "unknown-common-work":
            proved = classify(differences) == "strict"
            return EvidenceResult(comparable=True, qualifies=proved, direction=direction,
                                  reason=None if proved else "unproved-strict-direction",
                                  delta_ns=delta, margin_ns=delta[0])
        return EvidenceResult(reason=missing, direction=direction, delta_ns=delta)
    minimum = min(value for _, value in ratios)
    margin = min(margins)
    qualifies = admission.qualifies_speedup(minimum) and classify((m, m) for m in margins) == "strict"
    return EvidenceResult(comparable=True, qualifies=qualifies,
                          reason=None if qualifies else "below-adoption-margin",
                          direction=direction, delta_ns=delta,
                          minimum_speedup=minimum, margin_ns=margin,
                          scenario_speedups=tuple(ratios))


def _checked_scenarios(evidence, expected_scenarios):
    if evidence.scenarios:
        if not all(isinstance(point, ScenarioBounds) for point in evidence.scenarios):
            return "invalid-scenarios"
        names = tuple(point.name for point in evidence.scenarios)
    else:
        if not all(len(point) == 2 for point in evidence.relative):
            return "invalid-scenarios"
        names = tuple(name for name, _ in evidence.relative)
    if not names or not _unique_text(names):
        return "invalid-scenarios"
    if expected_scenarios is not None and names != tuple(expected_scenarios):
        return "incomparable-cost-scenarios"
    return None


def evaluate(evidence, expected_binding, *, expected_scenarios=None, admission=DEFAULT_ADMISSION):
    """Use only bound evidence from the same frozen comparison.

    An unknown common term can preserve a signed difference without conveying
    a speedup. At k=1 a proved positive lower bound suffices. Assumptions and unresolved work never carry decision authority.
    Relative certificates carry conservative ratios and no absolute durations.
    """

    if (not isinstance(expected_binding, PairBinding) or not expected_binding.valid()
            or evidence.binding != expected_binding):
        return EvidenceResult(reason="unmatched-evidence-binding")
    if (not _text(evidence.source) or not _text(evidence.scope)
            or not _unique_text(evidence.assumptions) or not _unique_text(evidence.unresolved)
            or type(evidence.diagnostic_only) is not bool):
        return EvidenceResult(reason="invalid-evidence")
    if not _unique_text(evidence.coverage):
        return EvidenceResult(reason="overlapping-or-invalid-work-coverage")
    conditional = evidence.diagnostic_only or bool(evidence.assumptions or evidence.unresolved)
    if evidence.physical_rejection is not None:
        if (not _text(evidence.physical_rejection) or conditional or evidence.scenarios or evidence.relative
                or evidence.basis is not None or evidence.relative_basis is not None):
            return EvidenceResult(reason="invalid-physical-constraint")
        return EvidenceResult(blocked=True, reason=evidence.physical_rejection)
    if evidence.scenarios and evidence.relative:
        return EvidenceResult(reason="ambiguous-evidence-price")
    if not evidence.scenarios and not evidence.relative:
        return EvidenceResult(reason="diagnostic-only" if conditional else "missing-comparison")
    if reason := _checked_scenarios(evidence, expected_scenarios):
        return EvidenceResult(reason=reason)
    if evidence.relative:
        if expected_scenarios is None:
            return EvidenceResult(reason="missing-expected-scenarios")
        if not _text(evidence.basis) or evidence.basis != evidence.relative_basis:
            return EvidenceResult(reason="incomparable-cost-basis")
        if any(not valid_cost(value) for _, value in evidence.relative):
            return EvidenceResult(reason="invalid-scenario-speedup")
        ratio = admission.compare_speedups(evidence.relative)
        margins = (x - admission.minimum_speedup for _, x in evidence.relative)
        strict = classify((m, m) for m in margins) == "strict"
        result = EvidenceResult(comparable=True, qualifies=ratio.qualifies and strict,
                                reason=ratio.reason if strict else "below-adoption-margin",
                                direction="faster" if ratio.minimum_speedup > 1 else "uncertain",
                                minimum_speedup=ratio.minimum_speedup, scenario_speedups=ratio.scenario_speedups)
    else:
        result = _duration_comparison(evidence, admission)
    if conditional and (result.comparable or result.delta_ns is not None):
        return EvidenceResult(reason="diagnostic-only" if evidence.diagnostic_only else "unresolved-evidence",
                              delta_ns=result.delta_ns, minimum_speedup=result.minimum_speedup,
                              margin_ns=result.margin_ns, scenario_speedups=result.scenario_speedups)
    return result

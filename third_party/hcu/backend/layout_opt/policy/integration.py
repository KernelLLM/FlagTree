"""Merge independent, scoped evidence before risk review and backend attempts."""

import json

from ..core.cost import DEFAULT_ADMISSION, DIRECTION_ADMISSION, WaveCost
from ..core.identity import candidate_key, digest
from ..registry import PRICE_MODELS, R17_ORDER
from .admission import cost_order
from .authority import requires_service_comparison
from .calibrations import compare_phase


def _bind(item, row):
    if item.get("materialized_input_sha256") != row["materialized_input_sha256"]:
        raise ValueError("different materialization in fixed-reference comparison")
    return item


def _launch_limit(term):
    """Only a verified single-CTA hardware limit can supersede an existing price."""
    if term.kind != "constraint" or term.scope != "matrix-pressure:hardware-launch-capacity":
        return False
    scope = term.facts["hardware_scope"]
    width = term.key[0]
    if (not term.normal_sha or (scope["target"], scope["wave_size"], scope["physical_waves_per_cta"])
            != ("gfx936", 64, width) or not scope["profile_sha256"]):
        raise ValueError("unbound physical capacity")
    required = dict(max_threads_per_cta=width * 64, max_waves_per_cu=width)
    for violation in term.facts["violations"]:
        name = violation["resource"]
        capacity = scope[name]
        if (name in required and violation["demand"] == required[name]
                and type(capacity["value"]) is int and 0 < capacity["value"] < required[name]
                and violation["maximum"] == capacity["value"] and capacity["status"] in ("documented", "measured")):
            return True
    return False


def _guard_comparison(source, point, row, *, admission=DEFAULT_ADMISSION):
    """A positive, local resource test never asserts a kernel speedup or a veto."""
    _bind(point, row)
    cost = point.get("cost")
    if (point.get("applicability") != "in-domain" or point.get("qualified") is not True
            or point.get("hard_reject") is not False or not cost or cost.get("time_unit") != "ns"
            or cost.get("whole_kernel_time") is not False or not point.get("projected_sha256")):
        return None
    basis = cost["basis"]
    reference = WaveCost(basis, tuple(sorted(cost["reference"].items())))
    candidate = WaveCost(basis, tuple(sorted(cost["candidate"].items())))
    gain = admission.compare(reference, candidate)
    if not gain.qualifies:
        return None
    return dict(num_warps=row["num_warps"], trial=row["trial"], source=source,
                materialized_input_sha256=row["materialized_input_sha256"],
                first_visible_wave_budget=row.get("first_visible_wave_budget", row["trial"]),
                guard_projection_sha256=point["projected_sha256"],
                admitted=True, comparable=True, blocked=False, rejection=None,
                basis=basis, whole_kernel_time=False, comparison_kind="conditional-resource",
                conditional_ratios=dict(gain.scenario_speedups), minimum_ratio=gain.minimum_speedup)


def integrate(pool, rows, execution, calibrated, guards, *, central=False):
    """Use one unchanged reference. A successful earlier comparison is terminal.

    The exception is a proven hard launch limit. Calibration domains, local
    resource comparisons and the original queue are distinct ranking tiers.
    """
    if not pool["reference"]:
        return pool, {}
    reference = tuple(pool["reference"])
    by_key = {candidate_key(row): row for row in rows}
    if len(by_key) != len(rows) or reference not in by_key:
        raise ValueError("expected a unique reference and frozen layouts")
    _bind(pool["reference_identity"], by_key[reference])
    if pool["reference_identity"]["input_sha256"] != by_key[reference]["input_sha256"]:
        raise ValueError("changed scored reference")
    previous = {candidate_key(d): d for d in pool["decisions"]}
    # Duplicate aliases of the reference prefix have no event decision.
    expected = {key for key, row in by_key.items()
                if (key[0], row["materialized_input_sha256"]) !=
                (reference[0], by_key[reference]["materialized_input_sha256"])}
    if len(previous) != len(pool["decisions"]) or set(previous) != expected:
        raise ValueError("decision coverage differs from the frozen pool")
    from .decision import partial
    candidates = {tuple(k) for k in pool["uncovered"]}
    rejected = {term.key: term for term in execution.get("matrix_pressure", ()) if _launch_limit(term)}
    if not rejected.keys() <= by_key.keys():
        raise ValueError("foreign hardware constraint")
    blocked_reference = reference in rejected
    comparisons = {}
    tiers = []
    for spec in PRICE_MODELS:
        source = spec.name
        terms = calibrated.get(source, ())
        admission = DIRECTION_ADMISSION if central else DEFAULT_ADMISSION
        evidence = compare_phase(source, terms, rows, reference,
                                 minimum=admission.minimum_speedup) if terms else []
        comparisons[source] = evidence
        tiers.append((source, evidence))
    if guards.get("reference_verified") is True:
        if candidate_key(guards["reference"]) != reference:
            raise ValueError("guard reference identity changed")
        _bind(guards["reference"], by_key[reference])
        for source in R17_ORDER:
            records = guards["guards"][source]["comparisons"]
            accepted = []
            for point in records:
                key = candidate_key(point)
                if key == reference or key not in previous:
                    raise ValueError("foreign conditional comparison")
                evidence = _guard_comparison(source, point, by_key[key], admission=DIRECTION_ADMISSION if central else DEFAULT_ADMISSION)
                if evidence is not None:
                    accepted.append(evidence)
            tiers.append((source, accepted))

    decisions = dict(previous)
    for key, item in previous.items():
        if key in rejected or blocked_reference:
            decisions[key] = item | dict(
                admitted=False, blocked=True, comparable=False,
                source="hardware-launch-capacity",
                evidence_sources=[*item["evidence_sources"], "hardware-launch-capacity"],
                rejection="reference-launch-limit" if blocked_reference else "candidate-launch-limit",
                previous_decision=item)
            candidates.discard(key)
    ordered = [d for d in pool["admitted"] if decisions[candidate_key(d)]["admitted"]]
    for source, tier in tiers:
        qualified = []
        for item in tier:
            if central and item.get("guard_projection_sha256"):
                continue  # a local resource guard is support, not a deployment
            key = candidate_key(item)
            if key not in previous:
                continue
            old = decisions[key]
            reopen = central and partial(old) and item.get("whole_kernel_time") is True
            if (key not in candidates or (old["blocked"] or old["comparable"]) and not reopen
                    or (requires_service_comparison(old) and item.get("whole_kernel_time") is not True)
                    or old["admitted"] or not item["comparable"]):
                continue
            _bind(item, by_key[key])
            decisions[key] = item | dict(evidence_sources=[*old["evidence_sources"], source])
            candidates.remove(key)
            if item["admitted"]:
                qualified.append(decisions[key])
        if source in R17_ORDER:
            qualified.sort(key=lambda d: cost_order(dict(d, conservative_speedup=d["minimum_ratio"])))
        else:
            qualified.sort(key=cost_order)
        ordered.extend(qualified)
    result = pool | dict(
        decisions=list(decisions.values()), admitted=ordered,
        admitted_sha256=digest(json.dumps([pool["reference_identity"], ordered], sort_keys=True, allow_nan=False)),
        uncovered=[k for k in pool["uncovered"] if tuple(k) in candidates])
    return result, dict(calibrated_comparisons=comparisons, launch_constraints=sorted(rejected),
                        local_support=[p for _, group in tiers for p in group if p.get("guard_projection_sha256")],
                        reference_blocked=blocked_reference, admitted_sha256=result["admitted_sha256"])

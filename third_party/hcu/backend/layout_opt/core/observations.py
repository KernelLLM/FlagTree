"""Decode candidate evidence for both live risk review and offline diagnostics."""

from .identity import candidate_key
from .evidence import resource_evidence


_CAPACITY = {
    "lost-issue-partitions", "lost-resident-waves", "lost-projected-resident-waves",
    "lost-normal-matrix-issue-partitions", "lost-normal-ready-wave-reserve-under-register-overflow",
    "single-CTA matrix issue supply loss", "layout lowers runnable wave or CTA capacity",
}
_RISK = {
    "possible-regression-under-shared-visits", "shared-scenarios-regression",
    "per-CTA-demand-increases", "unpriced-normal-matrix-supply-and-pressure",
    "unbounded-normal-spill-cost-increase", "calendar-advantage-conflicts-with-service-bounds",
}
_MARGIN = {
    "nominal-or-loop-advantage-below-minimum", "candidate-advantage-below-minimum",
    "below-adoption-margin", "below-adoption-margin-on-active-visits",
    "no-strict-benefit-in-required-service-scenarios", "no-distinct-resource-reduction",
    "live-register-overflow-reduction-below-minimum", "valu-throughput-bound-advantage-below-minimum",
    "single-cta-service-advantage-below-minimum", "cta-row-issue-overlap-advantage-below-minimum",
}


def _key(item):
    if "num_warps" in item and "trial" in item:
        return candidate_key(item)
    if "w" in item and "t" in item:
        return item["w"], item["t"]
    value = item.get("key")
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return tuple(value)
    return None


def index_rows(rows):
    by_key = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        key = _key(row)
        if key is None:
            continue
        if key in by_key:
            raise ValueError(f"ambiguous Wave evidence for {key}")
        by_key[key] = row
    return by_key


def check_identity(row, item):
    sha = item.get("materialized_input_sha256")
    if sha and sha != row["materialized_input_sha256"]:
        raise ValueError("evidence materialization differs from frozen candidate")


def observation(item, *, origin, reason=None, admitted=None, extra=()):
    """A price, a model's eligibility check and a backend verdict are independent."""
    cause = reason or item.get("rejection") or item.get("reason")
    gates = list(dict.fromkeys([x for x in (cause, *extra) if isinstance(x, str) and x]))
    support = item.get("admitted") if admitted is None else admitted
    if support:
        verdict = "support"
    elif _CAPACITY.intersection(gates):
        verdict = "capacity"
    elif _RISK.intersection(gates):
        verdict = "risk"
    elif cause in _MARGIN:
        verdict = "margin"
    elif item.get("blocked"):
        verdict = "guard"
    else:
        verdict = "unknown"
    return dict(origin=origin, verdict=verdict, reasons=gates, admitted=support,
                comparable=item.get("comparable"), blocked=item.get("blocked"),
                speedup=item.get("conservative_speedup"), scenarios=item.get("scenario_speedups", {}),
                symbolic=item.get("symbolic_visit_prices"), source=item.get("source"))


def read_model(name, model, rows, origin):
    """Return local observations only. Kernel-level reasons stay at kernel scope."""
    out = {}
    if name == "resource_fallback":
        admissions = index_rows(model.get("admitted", ()))
        detail = model.get("evidence", {})
        raw = index_rows(detail.get("candidate_admission", ()))
        for key, score in index_rows(model.get("scores", ())).items():
            if key not in rows:
                continue
            row = rows[key]
            check_identity(row, score)
            if key not in raw:
                cause = score.get("failure") or detail.get("reason") or model.get("decision")
                out[key] = observation({}, origin=origin, reason=cause)
            else:
                record = raw[key]
                proposal = admissions.get(key, {})
                check_identity(row, proposal)
                evidence = resource_evidence(row, record, proposal)
                out[key] = observation(evidence, origin=origin, extra=record["rejected"])
                out[key]["envelope_speedup"] = record.get("envelope_speedup")
                out[key]["supply_comparable"] = record.get("cost_comparable")
        return out

    for field in ("candidates", "scores", "unpriced_transport_projections"):
        for key, item in index_rows(model.get(field, ())).items():
            if key not in rows:
                continue
            check_identity(rows[key], item)
            cause = next((item.get(k) for k in ("physical_guard", "comparison_failure", "reason",
                                                "rejected", "rejection", "unavailable", "failure") if item.get(k)), None)
            if name == "matrix_region_cost" and not cause:
                cause = next(iter(item.get("limitations") or ()), item.get("availability"))
            # Dynamic-work receipts can record multiple unavailable services.
            # Preserve each reason for the offline reader. Admission below still wins.
            if name == "dynamic_work" and isinstance(cause, (list, tuple)):
                obs = observation(item, origin=origin, extra=cause)
            else:
                obs = observation(item, origin=origin, reason=cause)
            if name == "default_source_cost":
                scenarios = item.get("scenarios", {})
                obs.update(first_block=item.get("first_block"), physical_guard=item.get("physical_guard"),
                           control_sha256=item.get("control_sha256"),
                           nonregression=item.get("symbolic_nonregression"),
                           scenario_count=len(scenarios),
                           negative_count=sum(bool(s.get("negative_unbounded")) or
                                              (s.get("minimum_delta_ns") or 0) < -1e-12 for s in scenarios.values()))
            # Preserve conditional estimates as diagnostics even if the full
            # model cannot establish a paired admissible cost.
            obs["diagnostic_speedup"] = item.get("paired_modeled_speedup", item.get("predicted_speedup"))
            out[key] = obs
    for key, item in index_rows(model.get("admission", ())).items():
        if key in rows:
            check_identity(rows[key], item)
            out[key] = observation(item, origin=origin, extra=item.get("resource_rejections", ()))
    return out

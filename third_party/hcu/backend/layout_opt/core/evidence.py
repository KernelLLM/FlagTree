"""Construct candidate-local evidence without choosing a deployment order."""

from .cost import (DEFAULT_ADMISSION, RESOURCE_ADMISSION_SOURCE, WaveCost, effective_resource_gates,
                   resource_gate_outcome, valid_cost)


def bind_visible_budget(evidence, row):
    # Order evidence belongs to the frozen candidate, not to the price source.
    field = "first_visible_wave_budget"
    if field in row:
        evidence[field] = row[field]
    else:
        evidence.pop(field, None)
    return evidence


def comparison_evidence(row, source, price, *, rejection=None, **extra):
    """Record a fixed-reference comparison separately from its physical guards."""
    evidence = dict(
        num_warps=row["num_warps"], trial=row["trial"],
        materialized_input_sha256=row.get("materialized_input_sha256", row.get("input_sha256")),
        source=source, comparable=price.comparable, admitted=price.qualifies and rejection is None,
        conservative_speedup=price.minimum_speedup, scenario_speedups=dict(price.scenario_speedups),
        rejection=rejection or price.reason, blocked=rejection is not None, **extra)
    return bind_visible_budget(evidence, row)


def resource_evidence(row, record, proposal, admission=DEFAULT_ADMISSION):
    price = admission.compare(
        WaveCost("structural-resources", tuple(tuple(point) for point in record.get("reference_scenarios_ns", ()))),
        WaveCost("structural-resources", tuple(tuple(point) for point in record.get("candidate_scenarios_ns", ()))))
    gates = effective_resource_gates(record)
    rejection, missing_comparison = resource_gate_outcome(
        gates, price_comparable=price.comparable, supply_comparable=record.get("cost_comparable", price.comparable))
    detail = comparison_evidence(row, RESOURCE_ADMISSION_SOURCE, price, rejection=rejection,
                                 resource_rejections=gates, envelope_speedup=record.get("envelope_speedup"),
                                 **({"symbolic_visit_prices": True, "shared_branch_control_sha256":
                                     record["shared_branch_control_sha256"]}
                                    if record.get("shared_branch_control_sha256") else {}))
    if missing_comparison:
        detail.update(comparable=False, admitted=False, rejection="resource-comparison-unavailable")
    review = record.get("service_review")
    if review:
        detail["service_scope"] = review["scope"]
        detail["service_state"] = review["state"]
        if review["state"] == "local-work-covered" and not gates and detail["admitted"]:
            envelope = record.get("envelope_speedup")
            lower = review["difference"].get("conservative_speedup")
            if (valid_cost(lower) and valid_cost(envelope)
                    and admission.qualifies_speedup(min(lower, envelope))):
                detail.update(source="normal-" + review["scope"] + "-difference",
                              conservative_speedup=min(price.minimum_speedup, lower, envelope),
                              whole_kernel_time=False, comparison_kind="conditional-resource",
                              physical_input_sha256=record["physical_input_sha256"])
                return detail
            detail.update(admitted=False, comparable=False, service_state="unknown",
                          rejection="insufficient-local-service-margin")
    if detail["admitted"] and not proposal:
        detail.update(admitted=False, blocked=True, rejection="resource-missing-admission-proof")
    if detail["admitted"]:
        if "register_exchange" in record:
            detail["register_exchange"] = record["register_exchange"]
        for key in ("baseline_projection_sha256", "candidate_projection_sha256"):
            if key in proposal:
                detail[key] = proposal[key]
    return detail

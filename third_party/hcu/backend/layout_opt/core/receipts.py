"""Compact evidence from the actual native walk, with no second scoring pass."""

from collections import Counter
import json
import math

from .failures import score_gap
from .identity import digest
from .profiles import deployment_limits


def _fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def validate_budget_gap(gap):
    """A work limit can preserve conditional resource evidence, never a duration."""
    if gap.get("limit_relaxed") is not False or type(gap.get("limit")) is not int or gap["limit"] <= 0:
        raise ValueError("invalid scheduler limit")
    if "conditional_resource_demand" not in gap:
        return
    data = gap["conditional_resource_demand"]
    counts = ("positive_resources", "dominant_resource_channels", "grid_ctas", "template_ctas",
              "stored_tasks", "template_tasks", "virtual_task_visits", "proof_work_units", "proof_work_limit")
    if (not isinstance(data, dict) or data.get("schema") != "repeated-graph-resource-demand-v1"
            or data.get("complete_graph_coverage") is not True or data.get("conditional_model_only") is not True
            or any(data.get(k) is not False for k in ("duration_available", "eligible_for_pruning", "physical_time_claimed"))
            or any(type(data.get(k)) is not int or data[k] < 1 for k in counts)
            or any(data[k] != gap.get(k) for k in ("stored_tasks", "virtual_task_visits"))
            or data["proof_work_units"] > data["proof_work_limit"]
            or not isinstance(data.get("dominant_resource"), str) or not data["dominant_resource"]
            or type(data.get("dominant_resource_index")) is not int or data["dominant_resource_index"] < 0):
        raise ValueError("invalid conditional resource evidence")
    bound = data.get("model_resource_lower_bound_ns")
    busy = data.get("dominant_resource_busy_channel_ns_lower_bound")
    if (any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (bound, busy))
            or not math.isclose(bound, busy / data["dominant_resource_channels"], rel_tol=1e-12)):
        raise ValueError("inconsistent conditional resource bound")


def service_receipt(raw, catalog, *, profile_sha, context_sha, input_sha):
    """Keep priced, partial and bounded work separate from the final duration.

    A lookup resolves a price. It does not establish how many dynamic events
    consumed the price. The native service graph owns multiplicities and edges.
    """
    for key, expected in (("profile_payload_sha256", profile_sha),
                          ("execution_context_sha256", context_sha), ("input_sha256", input_sha)):
        if key in raw and raw[key] != expected:
            raise ValueError("service receipt identity mismatch: " + key)
    scheduled = raw.get("score_available") is True
    pruned = "calendar_demand_pruned" in raw
    if scheduled and (pruned or raw.get("failure")):
        raise ValueError("contradictory analytic outcome")
    outcome = "scheduled" if scheduled else "pruned" if pruned else "incomplete"
    result = dict(schema="layout-service-receipt-v1", status=outcome, input_sha256=input_sha,
                  context_sha256=context_sha, profile_sha256=profile_sha,
                  deployment_limits=sorted(deployment_limits(raw)),
                  assumed_parameters=raw.get("contains_assumed_parameters"), time_unit="ns")
    if not scheduled:
        result["gap"] = score_gap(raw.get("failure"), pruned=pruned,
                                  control=raw.get("control_flow_scenarios")).report()
    if "service_task_count" in raw:
        result["scheduled_tasks" if scheduled else "partial_tasks"] = raw["service_task_count"]
    if domain := raw.get("buffer_service_domain_diagnostics"):
        from .service_domains import buffer_domain
        result["buffer_domain"] = dict(buffer_domain(domain), proof_sha256=_fingerprint(domain))
    if launch := raw.get("launch_argument_pricing"):
        from .service_domains import launch_domain
        result["launch_argument"] = dict(launch_domain(launch, catalog, scheduled=scheduled),
                                         proof_sha256=_fingerprint(launch))
    if layer := raw.get("semantic_local_pricing"):
        quotes = layer["quotes"]
        if (layer["schema"] != "gfx936-wave64-v1" or layer["target_candidate_timings_used"] is not False
                or layer["deployment_eligible"] is not False or not quotes):
            raise ValueError("invalid semantic service evidence")
        terms = []
        for quote in quotes:
            price = catalog.local_price(quote["key"], quote)
            terms.append(dict(operation=quote["operation"], key=quote["key"], pipeline=quote["pipeline"],
                              unit=price.demands[0].unit, scope=price.demands[0].scope,
                              latency_ns=price.latency_ns, issue_ns=price.demands[0].interval_ns,
                              evidence=price.evidence, anchors=quote["anchor_keys"]))
            if "register_chain" in quote:
                terms[-1]["register_chain"] = quote["register_chain"]
            if "register_work" in quote:
                terms[-1]["register_work"] = quote["register_work"]
        result["semantic"] = dict(mode=layer["schema"], resolved=len(terms), bindings=terms,
                                  proof_sha256=_fingerprint(layer))
    if layer := raw.get("global_buffer_linear_pricing"):
        methods = Counter()
        for batch in layer["batches"]:
            count = batch["wave_batches"]
            if type(count) is not int or count < 1:
                raise ValueError("invalid wave batch count")
            methods[batch["method"]] += count
        if (sum(methods.values()) != layer["wave_batches"] or layer["target_candidate_timings_used"] is not False
                or layer["deployment_eligible"] is not False or (scheduled and layer["partial_schedule"])):
            raise ValueError("inconsistent memory service coverage")
        result["memory"] = dict(mode=layer["mode"], wave_batches=dict(sorted(methods.items())),
                                partial=layer["partial_schedule"], proof_sha256=_fingerprint(layer))
    if control := raw.get("control_flow_scenarios"):
        if control["input_sha256"] != input_sha or control["execution_context_sha256"] != context_sha:
            raise ValueError("control evidence identity mismatch")
        result["control"] = dict(status=control["status"], used=control["score_used"],
                                 proof_sha256=_fingerprint(control),
                                 unresolved=len(control.get("unresolved_controls", ())),
                                 classes=len(control.get("classes", ())))
    if not scheduled and (failure := raw.get("buffer_concurrency_failure")):
        # Exact packet geometry is useful even when there is no matching endpoint.
        # Keep each record atomic, never truncate an address basis or lane mask.
        if len(json.dumps(failure, allow_nan=False).encode("utf-8")) <= 32768:
            result["buffer_concurrency_failure"] = failure
        else:
            result["buffer_geometry_omitted"] = "receipt-size-limit"
    if gap := raw.get("service_gap"):
        if (scheduled or gap.get("duration_available") is not False or gap.get("domain") not in
                ("execution-context", "budget", "memory", "capacity")):
            raise ValueError("invalid partial evidence")
        if gap["domain"] == "memory":
            roster = gap["accesses"]
            if (not roster or len(roster) > 64 or roster[0].get("operation") != gap["operation"]
                    or any(row.get("hardware_transactions_claimed") is not False for row in roster)):
                raise ValueError("inconsistent access scope")
            for row in roster:
                if bounds := row.get("logical_payload_bytes_per_visit"):
                    if not (type(bounds.get("lower")) is int and type(bounds.get("upper")) is int
                            and 0 <= bounds["lower"] <= bounds["upper"]):
                        raise ValueError("invalid logical payload interval")
        if gap["domain"] == "budget":
            validate_budget_gap(gap)
        result["gap"]["evidence"] = gap
    if phase := raw.get("buffer_phase_supplement"):
        if (phase["target_candidate_timings_used"] is not False or phase["deployment_eligible"] is not False
                or phase["schema"] != "gfx936-buffer-phase-supplement-v1"
                or (scheduled and phase["partial_schedule"])
                or not phase["batches"] or any(type(x["wave_batches"]) is not int or x["wave_batches"] < 1
                                               for x in phase["batches"])
                or sum(x["wave_batches"] for x in phase["batches"]) != phase["wave_batches"]):
            raise ValueError("invalid supplemental wave coverage")
        result["memory_phase"] = dict(scenario=phase["scenario"], wave_batches=phase["wave_batches"],
                                      calibration_sha256=phase["calibration_sha256"],
                                      proof_sha256=_fingerprint(phase))
    if region := raw.get("layout_region_pricing"):
        if region["target_candidate_timings_used"] is not False:
            raise ValueError("ineligible region evidence")
        result["regions"] = dict(mode=region["mode"], shared_recovered=region["shared_plan_recovered"],
                                 forwarding=len(region["register_forwarding"]),
                                 extern=len(region["extern_scratch_proofs"]),
                                 operands=len(region["matrix_operand_regions"]), proof_sha256=_fingerprint(region))
    if exchange := raw.get("layout_exchange_capacity_accounting"):
        if (exchange["hardware_capacity_bound_claimed"] is not False
                or exchange["hardware_owner_or_bank_phase_distribution_claimed"] is not False):
            raise ValueError("unproved capacity claim")
        result["exchange"] = dict(scenario=exchange["policy"], geometries=len(exchange["geometries"]),
                                  capacity_bound=False, proof_sha256=_fingerprint(exchange))
    if row_capacity := raw.get("row_reduction_capacity_accounting"):
        if (row_capacity.get("hardware_capacity_bound_claimed") is not False
                or row_capacity.get("hardware_owner_or_bank_phase_distribution_claimed") is not False
                or row_capacity.get("unpriced_capacity_is_unknown") is not True
                or row_capacity.get("wave_issue_return_and_order_preserved") is not True
                or row_capacity.get("barriers_and_merge_preserved") is not True
                or row_capacity.get("shared_configuration") != "layout_exchange_capacity_accounting"
                or row_capacity.get("policy") not in ("legacy", "wave-only", "width4-no-conflict-legacy-proxy")
                or not row_capacity.get("geometries")):
            raise ValueError("invalid row reduction capacity scenario")
        geometries = row_capacity["geometries"]
        policy = row_capacity["policy"]
        exchange = raw.get("layout_exchange_capacity_accounting")
        if exchange and exchange.get("policy") != policy:
            raise ValueError("row reduction and layout exchange capacity scenarios differ")
        for row in geometries:
            full = (row.get("active_lanes_per_wave_batch") == 64
                    and row.get("distinct_half_wave_words_per_wave_batch") == 64
                    and row.get("nonempty_half_wave_phases_per_batch") == 2
                    and row.get("max_logical_bank_rounds") == 1)
            charged = policy == "legacy" or (policy == "width4-no-conflict-legacy-proxy" and full)
            if (type(row.get("wave_batches")) is not int or row["wave_batches"] <= 0
                    or row.get("charged_cu_capacity") is not charged):
                raise ValueError("inconsistent row reduction capacity geometry")
        result["row_reduction_capacity"] = dict(
            scenario=policy, geometries=len(geometries),
            wave_batches=sum(row["wave_batches"] for row in geometries),
            omitted_extra_cu_capacity_wave_batches=sum(row["wave_batches"] for row in geometries
                                                      if not row["charged_cu_capacity"]),
            unpriced_capacity_is_unknown=True, capacity_bound=False,
            proof_sha256=_fingerprint(row_capacity))
    local = [row["local_reduction_pricing"] for row in raw.get("reduction_implementations", ())
             if "local_reduction_pricing" in row]
    if local:
        if any(x["deployment_eligible"] is not False or x["target_candidate_timings_used"] is not False
               for x in local):
            raise ValueError("ineligible reduction evidence")
        result["reductions"] = dict(routes=dict(sorted(Counter(x["route"] for x in local).items())),
                                    proof_sha256=_fingerprint(local))
    return result

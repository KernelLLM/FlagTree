"""Combine paired direction, service coverage and sensitivity within the terminal review.

A local saving and a smaller static footprint may describe the same work.
Neither independently discharges greater exposure on each remaining wave.
A counterexample invalidates that argument alone. A different, self-contained
completion proof for the same Normal pair can still pass its own review.
"""
from math import fsum, isclose

from ..core.cost import RESOURCE_ADMISSION_SOURCE, valid_cost
from ..core.identity import candidate_key


def _positive(value):
    return type(value) is int and value > 0


def _lanes(reference, candidate, resource, item):
    """Check logical lane work per wave without inventing a service tariff."""
    review = resource.get("service_review") or {}
    diff = review.get("difference") or {}
    if (review.get("state") != "local-work-covered" or review.get("scope") != item.get("service_scope")
            or not diff.get("proved") or review.get("reference_sha256") != reference["physical_input_sha256"]
            or review.get("candidate_sha256") != candidate["physical_input_sha256"]
            or resource.get("physical_input_sha256") != candidate["physical_input_sha256"]):
        return dict(bound=False, reason="unbound-local-service")
    # A bound on the sum over a CTA is insufficient to cancel work that is
    # now carried by fewer waves. This is only an exposure diagnostic.
    a, b = reference["num_warps"], candidate["num_warps"]
    pressure = {}
    reads = diff.get("active_read_lanes")
    writes = diff.get("active_write_lanes")
    for kind, pair in (("read", reads), ("write", [writes, writes])):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        if not all(isinstance(side, (list, tuple)) and side and
                   all(type(n) is int and n >= 0 for n in side) for side in pair):
            continue
        pressure[kind] = [sum(pair[0]) / a, sum(pair[1]) / b]
    if len(pressure) != 2:
        return dict(bound=False, reason="unknown-local-wave-exposure")
    grows = sorted(name for name, (left, right) in pressure.items() if right > left)
    return dict(bound=True, active_lanes_per_wave=pressure, increased=grows,
                reason="uncovered-wave-concentration" if grows else None)


def _residency(report, reference, candidate):
    """Distinguish removable issue templates from independently ready waves.

    Only challenge a signed path using the exact proof that discharged its
    lost-width guard. Limit the comparison to possible balanced CTA groups.
    """
    source = report.get("default_source_cost") or {}
    ref = source.get("reference") or {}
    matches = [p for p in source.get("candidates", ()) if candidate_key(p) == candidate_key(candidate)]
    if len(matches) != 1:
        return
    row = matches[0]
    supply = row.get("matrix_supply") or {}
    if not (supply.get("compensated") and supply.get("replaced_width_guard")
            and supply.get("basis") == "unpredicated-normal-template"):
        return
    unknown = dict(bound=False, reason="unbound-replica-exposure")
    widths = [reference["num_warps"], candidate["num_warps"]]
    if (ref.get("normal_sha256") != reference["physical_input_sha256"]
            or row.get("reference_normal_sha256") != reference["physical_input_sha256"]
            or row.get("normal_sha256") != candidate["physical_input_sha256"]
            or [ref.get("width"), row.get("width")] != widths):
        return unknown
    dots = ref.get("matrix_geometry") or ()
    if not dots:
        return unknown
    if all(dot.get("replica_execution_proved") is True or dot.get("physical_waves") == dot.get("logical_waves")
           for dot in dots):
        return
    caps = supply.get("resident_scenarios")
    grid, units = supply.get("grid_ctas"), supply.get("compute_units")
    if (not all(_positive(n) for n in (grid, units))
            or not isinstance(caps, (list, tuple)) or len(caps) != 2
            or not all(isinstance(p, dict) for p in caps)
            or list(caps) != [p.get("issue_residency") for p in (ref, row)]):
        return unknown
    count, tail = divmod(grid, min(grid, units))
    groups = [count, count + 1] if tail else [count]
    observations = []
    # Pressure is a sensitivity bound. It cannot grant permission, predict a
    # register allocation, or override a separately covered completion price.
    for mode in ("packed", "unpacked"):
        if not all(_positive(side.get(mode)) for side in caps):
            return unknown
        for group in groups:
            before, after = [min(group, cap[mode]) * width for cap, width in zip(caps, widths)]
            observations.append(dict(group=group, packing=mode, waves=[before, after]))
    loss = any(p["waves"][1] < p["waves"][0] for p in observations)
    return dict(bound=True, resident_waves=observations, replica_execution_proved=False,
                reason="uncovered-replica-residency" if loss else None)


def _lds_only(reference, trial):
    """Identify a price change at identical issue supply and matrix work.

    Keep the regions separate. A gain in one loop cannot pay for a loss in
    another loop of unknown length. Repeated prices for the same logical
    movement are one observation, irrespective of their reporting scope.
    """
    left, right = reference.get("regions") or {}, trial.get("regions") or {}
    if (not left or left.keys() != right.keys() or not _positive(reference.get("ready"))
            or reference["ready"] != trial.get("ready")):
        return None
    savings, ordered = [], False
    for key, before in left.items():
        after = right[key]
        if any(type(before.get(k)) is not int or before[k] < 0 or before[k] != after.get(k)
               for k in ("matrix_instructions", "cross_wave_reductions", "dots")):
            return None
        if type(before.get("reduction")) is not bool or before["reduction"] is not after.get("reduction"):
            return None
        if any(type(v.get(k)) not in (int, float) or v[k] != 0 and not valid_cost(v[k]) for v in (before, after)
               for k in ("per_visit_ns", "lds_ns")):
            return None
        delta = before["lds_ns"] - after["lds_ns"]
        if delta < 0 or not isclose(delta, before["per_visit_ns"] - after["per_visit_ns"],
                                   rel_tol=1e-10, abs_tol=1e-9):
            return None
        if delta > 0:
            savings.append(key)
            ordered |= before["dots"] > 1 and before["reduction"]
    if not savings or not any(v["matrix_instructions"] > 0 for v in left.values()):
        return None
    return dict(lds_only_regions=sorted(savings), ordered_reduction=ordered)


def _transport(report, base, row, item, check):
    """Cross-check like-for-like conditional matrix transport savings."""
    if item.get("source") not in ("scoped-estimate-shared-visits", "frozen-source-normal-service-v1"):
        return None
    scoped = report.get("scoped_estimate") or {}
    key = candidate_key(row)
    scores = [v for v in scoped.get("scores", ()) if tuple(v.get("key") or ()) == key]
    visits = [v for v in (report.get("default_source_cost") or {}).get("candidates", ())
              if candidate_key(v) == key]
    if len(scores) != 1 or len(visits) != 1:
        return None
    score, entry = scores[0], visits[0]
    binding = entry.get("visit_binding") or {}
    lineage = report.get("frozen_logical_lineage") or {}
    points = entry.get("scenarios") or {}
    if (entry.get("shared_logical_visits") is not True or not points or not entry.get("control_sha256")
            or not base.get("physical_input_sha256") or not row.get("physical_input_sha256")
            or not base.get("normal_ttgir_sha256") or not row.get("normal_ttgir_sha256")
            or scoped.get("reference_physical_input_sha256") != base["physical_input_sha256"]
            or score.get("physical_input_sha256") != row["physical_input_sha256"]
            or score.get("primary_scenario") != "normal/shared-visits"
            or entry.get("reference_normal_sha256") != base["physical_input_sha256"]
            or entry.get("normal_sha256") != row["physical_input_sha256"]
            or lineage.get("layout_only") is not True or not lineage.get("context_sha256")
            or binding.get("context") != lineage["context_sha256"] or not report.get("fixed_program_sha256")
            or binding.get("program") != report["fixed_program_sha256"]
            or binding.get("control") != entry["control_sha256"]
            or binding.get("reference") != base["normal_ttgir_sha256"]
            or binding.get("candidate") != row["normal_ttgir_sha256"]
            or binding.get("scenarios") != sorted(points)
            or sorted(entry.get("region_deltas_ns") or {}) != sorted(points)):
        return None
    audit = _lds_only(scoped.get("baseline") or {}, score)
    if not audit:
        return None

    # Never read a bound crossing zero as a measured slowdown. It means
    # the narrower service claim cannot settle this pair by itself. Isolate
    # the no-spill nominal endpoints from hypothetical pressure sweeps.
    risk = sorted(k for k, value in points.items()
                  if "/nominal/" in k and k.endswith("/spill-none")
                  and (value.get("negative_unbounded") is True
                       or (type(value.get("minimum_delta_ns")) in (int, float)
                           and valid_cost(-value["minimum_delta_ns"]))))
    audit.update(control_sha256=entry["control_sha256"], nominal_risks=risk)
    if risk:
        audit["reason"] = "uncovered-normal-transport-path"
    elif (check.get("claim") == "signed-difference" and check.get("change_may_be_skipped") is True
          and not audit["ordered_reduction"]
          and (score.get("shared_visit_comparison") or {}).get("admitted") is True):
        # The two conditional estimates describe the same LDS movement.
        # No fewer instructions, no removed cross-wave reduction and no
        # evidence of an ordered reduction on the affected service path.
        audit["reason"] = "unconfirmed-conditional-lds-saving"
    return audit


def _packet_exposure(observations):
    """Compare stores with the same full payload, active mask and control region.

    Fewer issue partitions or fewer packets for a replicated read do not
    price additional scatter packets. This diagnostic only invalidates an
    issue-only argument. Never use the increase as a slowdown estimate.
    """
    arms = [o.get("store_requests") or () for o in observations]
    if not arms[0] or len(arms[0]) != len(arms[1]):
        return None
    fields = ("control_region", "operation", "logical_operation", "data_dependent_address", "has_ssa_mask",
              "maximum_element_request_slots", "maximum_payload_bytes", "segment_bytes")
    risks = []
    for old, new in zip(*arms, strict=True):
        if any(old.get(k) is None or old[k] != new.get(k) for k in fields):
            return None
        for site in (old, new):
            if (site.get("bound_available") is not True or site.get("kind") != "store"
                    or not site["control_region"] or not _positive(site.get("charged_payload_bytes"))
                    or site["charged_payload_bytes"] != site["maximum_payload_bytes"]
                    or not _positive(site.get("charged_wave_packets"))):
                return None
        before, after = old["charged_wave_packets"], new["charged_wave_packets"]
        if after < before:
            return None
        if old["data_dependent_address"] is True and after > before:
            risks.append(dict(region=old["control_region"], operation=old["operation"],
                              payload_bytes=old["charged_payload_bytes"], packets=[before, after]))
    if risks:
        return dict(reason="uncovered-store-packet-increase", stores=risks, policy="paired-request-direction-v1")
    return None


def _link_sensitivity(record, base, row, left, right, ops, widths):
    """Test a partition-only win when fewer waves request replicated loads.

    All charged sites have already been aligned and checked for nondecreasing
    per-wave issue rounds. A request byte is not proof of a distinct transfer.
    If all reductions scale exactly with width and only affect partially
    charged reads, sharing their common traffic is a possible sensitivity.
    Do not assign a hit rate, claim address equality or charge a second time.
    """
    changed, fixed = [], set()
    for a, b in zip(*ops, strict=True):
        first, second = [p["charged_payload_bytes"] for p in (a, b)]
        if first == second:
            if a["maximum_payload_bytes"] == b["maximum_payload_bytes"] == first:
                fixed.add(a["kind"])
            continue
        if (a["kind"] != "load" or first * widths[1] != second * widths[0]
                or first >= a["maximum_payload_bytes"] or second >= b["maximum_payload_bytes"]
                or a["charged_wave_packets"] * widths[1] != b["charged_wave_packets"] * widths[0]):
            return
        changed.append(dict(indices=[a["operation"], b["operation"]], requests=[first, second]))
    if not changed or fixed != {"load", "store"}:
        return

    totals, prices, groups = [], [], []
    for work, accesses in zip((left, right), ops, strict=True):
        waves = work.get("physical_wave_work") or {}
        physical = waves.get("per_cta") or {}
        cta = work.get("per_cta") or {}
        payload = cta.get("global_payload_bytes")
        unique = physical.get("unique_pointwise_wave_groups")
        service = (physical.get("projected_services_ns") or {}).get("global_link_payload")
        if (waves.get("complete") is not True or work.get("aggregate_execution_available") is not True
                or work.get("eight_trip_per_cta") != cta or waves.get("eight_trip_per_cta") != physical
                or not _positive(payload) or not _positive(unique) or not valid_cost(service)
                or sum(p["charged_payload_bytes"] for p in accesses) != payload
                or not all(valid_cost(work.get(k)) and isclose(service, work[k], rel_tol=1e-9)
                           for k in ("service_demand_ns", "eight_trip_demand_ns"))):
            return
        totals.append(payload)
        prices.append(service / payload)
        groups.append(unique)
    if (groups[1] <= groups[0] or not isclose(*prices, rel_tol=1e-9)
            or not valid_cost(record.get("nominal_speedup"))
            or not isclose(record["nominal_speedup"], totals[0] / totals[1], rel_tol=1e-9)):
        return
    record["replicated_link_sensitivity"] = dict(
        widths=widths, requests=totals, loads=changed, unique_pointwise_groups=groups,
        reference_abi=base["normal_ttgir_sha256"], candidate_abi=row["normal_ttgir_sha256"])


def observe_issue_rounds(record, base, row, left, right):
    """Record an uncovered serial issue requirement, without re-pricing traffic.

    With P packets on W waves at least one wave issues ceil(P / W) of them.
    Inspect each operation independently. This is a sensitivity to a narrower
    launch, not a count of critical-path cycles or a new additive service.
    """
    proof = record.get("paired_work") or {}
    axes = set(proof.get("reductions") or ())
    widths = [base.get("num_warps"), row.get("num_warps")]
    if (record.get("rejected") != [] or "partition_service_ns" not in axes
            or axes - {"partition_service_ns", "lds_bytes"}
            or not base.get("normal_ttgir_sha256") or not row.get("normal_ttgir_sha256")
            or not all(map(_positive, widths)) or widths[0] <= widths[1]):
        return
    for work, member, field in ((left, base, "reference_sha256"), (right, row, "candidate_sha256")):
        if (work.get("available") is not True or not member.get("physical_input_sha256")
                or proof.get(field) != member["physical_input_sha256"]
                or work.get("input_sha256") != member["physical_input_sha256"]):
            return
    ops = [(work.get("projected_memory_request_bounds") or {}).get("operations") or () for work in (left, right)]
    if not ops[0] or len(ops[0]) != len(ops[1]):
        return
    fields = ("control_region", "logical_operation", "kind",
              "data_dependent_address", "has_ssa_mask", "segment_bytes")
    # Inserted conversions change physical operation numbers. Walk memory
    # accesses in region order, keep both numbers for diagnosis and require
    # equal projected site signatures. No address identity is assumed here.
    previous, regions = (-1, -1), {}
    for a, b in zip(*ops, strict=True):
        if (not isinstance(a, dict) or not isinstance(b, dict)
                or any(a.get(f) is None or a[f] != b.get(f) for f in fields)
                or not isinstance(a["control_region"], str) or not a["control_region"]
                or a["kind"] not in ("load", "store")):
            return
        numbers = (a.get("operation"), b.get("operation"))
        if any(type(n) is not int or n <= prev for n, prev in zip(numbers, previous)):
            return
        previous = numbers
        for op in (a, b):
            if (op.get("bound_available") is not True or not _positive(op.get("charged_wave_packets"))
                    or not _positive(op.get("maximum_wave_issue_slots"))
                    or op["charged_wave_packets"] > op["maximum_wave_issue_slots"]
                    or not _positive(op.get("charged_payload_bytes"))
                    or not _positive(op.get("maximum_payload_bytes"))
                    or op["charged_payload_bytes"] > op["maximum_payload_bytes"]):
                return
        packets = [op["charged_wave_packets"] for op in (a, b)]
        rounds = [(p + w - 1) // w for p, w in zip(packets, widths)]
        if rounds[1] < rounds[0]:
            return
        if (rounds[1] > rounds[0] and packets[1] >= packets[0]
                and a["maximum_payload_bytes"] == a["charged_payload_bytes"]
                == b["maximum_payload_bytes"] == b["charged_payload_bytes"]
                and _positive(a.get("maximum_element_request_slots"))
                and a["maximum_element_request_slots"] == b.get("maximum_element_request_slots")):
            region = regions.setdefault(a["control_region"], {})
            region.setdefault(a["kind"], dict(operations=list(numbers), packets=packets,
                                               rounds=rounds, bytes=a["charged_payload_bytes"]))
    if axes == {"partition_service_ns"}:
        _link_sensitivity(record, base, row, left, right, ops, widths)
    for region, sites in regions.items():
        if "load" in sites and "store" in sites:
            record["unpriced_issue_rounds"] = dict(widths=widths, region=region, sites=sites,
                reference_abi=base["normal_ttgir_sha256"], candidate_abi=row["normal_ttgir_sha256"])
            return


def _round_exposure(record, base, row):
    audit = record.get("unpriced_issue_rounds") or {}
    if (not audit or not audit.get("region")
            or audit.get("reference_abi") != base.get("normal_ttgir_sha256")
            or audit.get("candidate_abi") != row.get("normal_ttgir_sha256")
            or audit.get("widths") != [base["num_warps"], row["num_warps"]]):
        return None
    return dict(reason="uncovered-wave-issue-rounds", issue=audit)


def _store_exposure(report, base, row, record):
    """A removed exchange can move cost to the output access.

    Check isolated partition-service claims or conditional paths whose
    resource witness consists solely of saved barriers or LDS movement.
    """
    proof = record.get("paired_work") or {}
    axes = set(proof.get("reductions") or ())
    issue = axes == {"partition_service_ns"}
    narrowed = "partition_service_ns" in axes and not axes - {"partition_service_ns", "lds_bytes"}
    exchange = record.get("shared_branch_control_sha256") and axes and axes <= {"barriers", "lds_bytes"}
    if (not (narrowed or exchange) or proof.get("reference_sha256") != base.get("physical_input_sha256")
            or proof.get("candidate_sha256") != row.get("physical_input_sha256")):
        return None
    scores = (report.get("resource_fallback") or {}).get("scores") or ()
    arms = []
    for target in (base, row):
        pair = [s for s in scores if candidate_key(s) == candidate_key(target)]
        if (len(pair) != 1 or not target.get("physical_input_sha256")
                or pair[0].get("physical_input_sha256") != target["physical_input_sha256"]
                or pair[0].get("materialized_input_sha256") != target.get("materialized_input_sha256")):
            return None
        arms.append(pair[0].get("normal_resource_observation") or {})
    if issue and (scatter := _packet_exposure(arms)):
        return scatter
    if narrowed:
        if hazard := _round_exposure(record, base, row):
            return hazard
        sensitivity = record.get("replicated_link_sensitivity") or {}
        if (issue and sensitivity and base.get("normal_ttgir_sha256") and row.get("normal_ttgir_sha256")
                and sensitivity.get("reference_abi") == base["normal_ttgir_sha256"]
                and sensitivity.get("candidate_abi") == row["normal_ttgir_sha256"]
                and sensitivity.get("widths") == [base["num_warps"], row["num_warps"]]):
            return dict(reason="unverified-distinct-link-reduction", traffic=sensitivity)
        return None
    arms = [arm.get("scalar_store_geometry") or () for arm in arms]
    if not arms[0] or len(arms[0]) != len(arms[1]):
        return None
    risks = []
    for old, new in zip(*arms, strict=True):
        fields = ("index", "operation", "region", "dtype", "shape", "axis", "masked", "packets", "segment_bytes")
        if any(k not in old or old[k] != new.get(k) for k in fields):
            return None
        a, b = old.get("dense_segments_per_packet"), new.get("dense_segments_per_packet")
        if _positive(a) and _positive(b) and b > a:
            risks.append(dict(index=old["index"], packets=old["packets"], segments_per_packet=[a, b],
                              segment_bytes=old["segment_bytes"]))
    if risks:
        return dict(reason="uncovered-scalar-store-dispersion", stores=risks,
                    control_sha256=record["shared_branch_control_sha256"], policy="dense-slice-sensitivity-v1")
    return None


def combine(report, base, row, resource, results):
    """Retain all admissible alternatives and discharge only their own obligations."""
    for item, check in results:
        if (not check["qualified"] or not check.get("pair") or item.get("post_layout_binding")
                or item.get("whole_kernel_time") is True or row["num_warps"] > base["num_warps"]):
            continue
        if item.get("source") == RESOURCE_ADMISSION_SOURCE and check.get("claim") == "work":
            audit = _store_exposure(report, base, row, resource)
        elif row["num_warps"] == base["num_warps"]:
            audit = _transport(report, base, row, item, check)
        elif item.get("service_state") == "local-work-covered":
            audit = _lanes(base, row, resource, item)
        elif check["claim"] == "signed-difference":
            audit = _residency(report, base, row)
        else:
            continue
        if audit:
            check["exposure"] = audit
            if audit.get("reason"):
                check.update(qualified=False, reason=audit["reason"])


def ordinary_order(base, rows, group):
    """Rank already admitted, like-for-like schedules with a joint sensitivity set.

    Coalesce duplicate *columns* across all competitors, never individual
    arms. Keep producer-adjusted prices, lower bounds and direction-only
    certificates out of this nominal comparison.
    """
    if len(group) < 2:
        return {}
    scenarios = base.get("scenarios") or ()
    labels = [p.get("profile_sha256") for p in scenarios]
    if not labels or not all(labels) or len(set(labels)) != len(labels):
        return {}
    columns = [[p.get("predicted_ns")] for p in scenarios]
    if not all(valid_cost(t[0]) for t in columns):
        return {}
    keys = []
    # The independent service pair supplies eligibility. If every competing
    # width also has a matching raw calendar, order on those same columns.
    # Do not average or multiply a local gain with an end-to-end quote.
    joint = all(review.get("joint_exchange_comparison") for _, review in group)
    for item, review in group:
        if (not review.get("qualified") or (not joint and review["claim"] != "schedule")
                or not review.get("minimum_speedup")
                or review.get("endpoint_basis") or item.get("direction_only") or item.get("post_layout_binding")):
            return {}
        key = candidate_key(item)
        arm = rows[key].get("scenarios") or ()
        evidence = review["joint_exchange_comparison"] if joint else item
        if joint and (not review.get("pair") or evidence.get("pair") != review["pair"]
                      or evidence.get("independent") != item.get("source")):
            return {}
        quotes = evidence.get("scenario_speedups") or {}
        if [p.get("profile_sha256") for p in arm] != labels or set(quotes) != set(labels):
            return {}
        for origin, point, col in zip(scenarios, arm, columns):
            value = point.get("predicted_ns")
            price = quotes[point["profile_sha256"]]
            if (not valid_cost(value) or not valid_cost(price)
                    or any(x.get("failure") or "calendar_demand_pruned" in x for x in (origin, point))
                    or value > col[0] or not isclose(price, col[0] / value, rel_tol=1e-12)):
                return {}
            col.append(value)
        keys.append(key)
    distinct = sorted(set(tuple(c) for c in columns))
    try:
        times = [fsum(row) for row in zip(*distinct)]
        scores = [times[0] / t for t in times[1:]]
    except (ArithmeticError, ValueError):
        return {}
    if not all(valid_cost(score) for score in scores):
        return {}
    for (_, check), score in zip(group, scores):
        check["ordinary_comparison"] = dict(profiles=len(columns), distinct=len(distinct), paired_time_ratio=score)
    return dict(zip(keys, scores))

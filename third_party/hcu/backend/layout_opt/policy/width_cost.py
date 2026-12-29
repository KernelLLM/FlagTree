"""Static t0 width comparison on verified ordinary TTGIR. No launch timings."""
import json
from math import prod

from ..models.control.default_source_cost import _normal_service, _resident_limit
from ..models.exchange.transport_estimate import physical_profile
from .authority import matrix_review, may_compare_normal_service, width_authority
from ..core.cost import (
    DEFAULT_ADMISSION, DIRECTION_ADMISSION, RESOURCE_ADMISSION_SOURCE, RESOURCE_NOMINAL_MARGIN, SECONDARY_ADMISSION, valid_cost,
)

POLICY = "ordinary-width-supply-v1"
_COUNTERS = ("global_payload_bytes", "global_wave_packets", "duplicate_read_bytes",
             "valu_wave_groups", "shuffle_wave_words", "cta_barriers", "cross_wave_reduce_invocations")


def _count(n):
    if type(n) is not int or n < 0:
        raise ValueError("invalid physical count")
    return n


def inventory(width, shared, service, closure, grid, profile):
    caps = profile["caps"]
    ctas = prod(grid)
    if not _count(width) or not _count(ctas):
        raise ValueError("empty launch")
    units = caps["compute_units"]
    # Credit full CTA rows only. A sparse grid still supplies one CTA per active CU.
    limit = _resident_limit(width, _count(shared), ctas, caps)
    resident = min(max(1, ctas // units), limit)
    peak = min((ctas + units - 1) // units, limit)
    work = service["physical_wave_work"]
    regions = {}
    for key, row in work["per_control_region_invocation"].items():
        regions[key] = [_count(row[k]) for k in _COUNTERS]
        for side in ("lds_read", "lds_write"):
            regions[key].extend(_count(row[side][k]) for k in ("wave_packets", "issued_lane_bytes"))
    if not regions or not closure.get("available"):
        raise ValueError("missing transport or physical work")
    matrix = closure["scoped_work"]["matrix"]
    dots = matrix["dots"]
    if dots:
        if not matrix["complete"] or set(work["unresolved"]) - {"matrix issue is outside this projection"}:
            raise ValueError("unresolved matrix work")
    elif work["unresolved"] or not work["complete"]:
        raise ValueError("incomplete physical work")
    program, footprints = [], []
    for dot in dots:
        if (not dot["available"] or dot["warps_per_cta"] != width or
                dot["services_per_wave"] * width != dot["services_per_cta"]):
            raise ValueError("unbound matrix issue")
        program.append([dot[k] for k in ("control_region", "service", "lhs_shape", "rhs_shape",
                                         "result_shape", "services_per_cta")])
        footprints.append(sum(_count(dot[k + "_elements_per_lane"]) for k in ("lhs", "rhs", "accumulator")))
    return dict(width=width, shared=shared, resident=resident, peak=peak, regions=regions, program=program,
                elements_per_lane=footprints, totals=list(map(sum, zip(*regions.values()))))


def compare(before, after, partitions):
    """Return a dimensionless pressure improvement, not a predicted wall time."""
    a, b = before, after
    x, y = a["totals"], b["totals"]
    if (a["program"] != b["program"] or a["regions"].keys() != b["regions"].keys()
            or b["shared"] > a["shared"] or b["resident"] < a["resident"]):
        return None
    # Do not infer a win from losing useful payload, reductions or issue partitions.
    for k, left in a["regions"].items():
        right = b["regions"][k]
        if left[0] - left[2] != right[0] - right[2] or any(
                new > old for old, new in zip(left[4:7], right[4:7])):
            return None
    if b["width"] < a["width"]:
        if a["program"] or b["width"] * b["resident"] < 2 * partitions or not y[0] or not y[1]:
            return None
        for k, left in a["regions"].items():
            if any(v > u for u, v in zip(left, b["regions"][k])):
                return None
        # Demand must fall in both bytes and instructions, not just in wave count.
        return min(x[0] / y[0], x[1] / y[1])
    if not a["program"] or a["peak"] != 1 or b["width"] <= a["width"]:
        return None
    # A second independent wave per partition can overlap a stalled chain.
    # Charge increased instructions and transport before crediting this headroom.
    supply = min(b["width"], 2 * partitions) / a["width"]
    penalties = [1.]
    for i in (0, 1, 3, 7, 8, 9, 10):
        if y[i] and not x[i]:
            return None
        if x[i]:
            penalties.append(y[i] / x[i])
    if not all(b["elements_per_lane"]):
        return None
    relief = min(u / v for u, v in zip(a["elements_per_lane"], b["elements_per_lane"]))
    return min(relief, supply / max(penalties))


def _independent_services(dot):
    """Exclude one serial accumulator chain per wave and any unproved replicas."""
    if "replicated_wave_work" in dot or not dot.get("available"):
        return 0
    waves, groups, depth, per_wave, total = (dot.get(k) for k in (
        "warps_per_cta", "independent_accumulators_per_wave", "services_per_accumulator",
        "services_per_wave", "services_per_cta"))
    if (any(type(n) is not int or n <= 0 for n in (waves, groups, depth, per_wave, total))
            or depth * groups != per_wave or waves * per_wave != total):
        return 0
    return total - waves * depth


def _matrix_credit(before, after):
    """Bound packet-equivalent relief per region. Never pool across control paths."""
    a, b = before.get("independent_services", ()), after.get("independent_services", ())
    program = before["program"]
    if (program != after["program"] or len(a) != len(program) or len(b) != len(program)
            or before["regions"].keys() != after["regions"].keys()):
        return 0, {}
    common = {}
    for dot, u, v in zip(program, a, b):
        region, work = dot[0], dot[-1]
        if (type(work) is not int or work <= 0
                or any(type(n) is not int or not 0 <= n < work for n in (u, v))):
            return 0, {}
        common[region] = common.get(region, 0) + min(u, v)

    credit, detail = 0, {}
    for region, matrix in common.items():
        if region not in before["regions"]:
            continue
        left, right = before["regions"][region], after["regions"][region]
        old, new = left[1] + left[7], right[1] + right[7]
        if not old or new <= old or not matrix:
            continue
        # Two static issue models, not time predictions. In a serialized
        # mix the fractional increase is delta / (old + matrix), expressed
        # back in units of old packets. With overlap, only matrix headroom
        # above the old feed can hide new requests. Take the smaller credit.
        delta = new - old
        serial = delta * matrix // (old + matrix)
        overlap = min(delta, max(0, matrix - old))
        granted = min(serial, overlap)
        detail[region] = dict(reference_packets=old, candidate_packets=new,
                              common_services=matrix, serial=serial, overlap=overlap,
                              credit=granted)
        credit += granted
    return credit, detail


def widening_review(before, after):
    """Guard a *qualified* widening, without modifying its score or priority.

    A second wave can hide a wait, but it is not a second issue partition.
    Count global and LDS read packets together as requests for issue, not
    as equal latency transactions. Keep P0's separate write and byte checks.
    Reject if exposed request growth consumes all per-lane footprint relief
    for any dot. Work is per control-region invocation, not a runtime trace.
    """
    old = before["totals"][1] + before["totals"][7]
    new = after["totals"][1] + after["totals"][7]
    lhs, rhs = before["elements_per_lane"], after["elements_per_lane"]
    if not lhs or len(lhs) != len(rhs) or len(lhs) != len(before["program"]):
        raise ValueError("incomplete widening footprint")
    if not all(_count(n) for n in (*lhs, *rhs)):
        raise ValueError("empty widening footprint")
    # Use integer cross products, so an exact tie has no residual headroom.
    raw_safe = new <= old or all(new * v < old * u for u, v in zip(lhs, rhs))
    credit, detail = _matrix_credit(before, after) if not raw_safe and old else (0, {})
    # Pay for at least the original traffic, even with offsetting regional changes.
    credit = min(credit, max(0, new - old))
    exposed = new - credit
    safe = raw_safe or all(exposed * v < old * u for u, v in zip(lhs, rhs))
    return dict(policy="matrix-feed-issue-v2", reference_packets=old,
                candidate_packets=new, packet_growth=new / old if old else None,
                footprint_relief=min(u / v for u, v in zip(lhs, rhs)), raw_safe=raw_safe,
                matrix_credit=credit, exposed_packets=exposed, regions=detail, safe=safe,
                reference_independent=before.get("independent_services", []),
                candidate_independent=after.get("independent_services", []))


def _observe(row, load, options, grid, native, measure, profile):
    from ..core.identity import ordinary_event_identity

    module, descriptor = load(row)
    w = row["num_warps"]
    if (module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != w
            or module.get_int_attr("ttg.num-ctas") != 1):
        raise ValueError("invalid ordinary width candidate")
    identity = ordinary_event_identity(module, descriptor)
    context = options.layout_execution_context
    service = _normal_service(native, module, context, options.layout_analytic_resource_fallback_profile, grid)
    closure = json.loads(native.analyze_current_layout_transport_closure(module, context))
    arm = inventory(w, measure(module), service, closure, grid, profile)
    if getattr(options, "layout_analytic_width_issue", False):
        arm["issue_requests"] = service.get("projected_memory_request_bounds")
    if getattr(options, "layout_analytic_width_nonmatrix", False) and not arm["program"]:
        arm["_nonmatrix"] = (module, native, options, service, closure)
    if ordinary_event_identity(module, descriptor) != identity:
        raise ValueError("width observation changed input")
    if arm["program"]:
        dots = closure["scoped_work"]["matrix"]["dots"]
        arm["independent_services"] = [_independent_services(dot) for dot in dots]
    return arm | identity


def can_review_width(previous):
    """Width can supplement an open decision or the sole nominal proxy margin.

    The latter provides no proof of a load/issue regression. Retain the
    existing independent regional non-regression and read-direction tests.
    A capacity loss, complete event comparison or other veto is terminal.
    """
    return width_authority(previous) in ("open", "margin-only")


def _secondary_width(previous, initial, gain):
    """Only a narrow t0 with missing event pricing or one resource margin miss."""
    if (previous["trial"] != 0 or previous["num_warps"] >= initial or not valid_cost(gain)
            or not SECONDARY_ADMISSION.qualifies_speedup(gain) or DEFAULT_ADMISSION.qualifies_speedup(gain)):
        return False
    if previous["source"] == "unified-event-calendar":
        return (previous.get("rejection") == "missing-reference-cost" and not previous.get("blocked")
                and not previous.get("resource_rejections"))
    return (previous["source"] == RESOURCE_ADMISSION_SOURCE and previous.get("comparable")
            and previous.get("rejection") == RESOURCE_NOMINAL_MARGIN
            and previous.get("resource_rejections") == [RESOURCE_NOMINAL_MARGIN])


def _equal_payload_issue(previous, before, after, pressure):
    """Compare issue demand only after compare() proved non-increasing regional work."""
    if (previous["trial"] or previous["source"] != RESOURCE_ADMISSION_SOURCE
            or not previous.get("comparable") or previous.get("rejection") != RESOURCE_NOMINAL_MARGIN
            or previous.get("resource_rejections") != [RESOURCE_NOMINAL_MARGIN]):
        return None
    return _equal_payload_pressure(before, after, pressure)


def _equal_payload_pressure(before, after, pressure):
    if pressure != 1.0 or after["width"] >= before["width"]:
        return None
    x, y = before["totals"], after["totals"]
    if x[0] != y[0] or not y[1] or not y[3]:
        return None
    # Avoid pooling a packet reduction on one path with ALU relief on another.
    ratios = []
    for region, left in before["regions"].items():
        right = after["regions"][region]
        if left[0] != right[0]:
            return None
        if left[1] or left[3]:
            if not right[1] or not right[3]:
                return None
            ratios.extend((left[1] / right[1], left[3] / right[3]))
    gain = min(ratios, default=1.)
    return gain if DEFAULT_ADMISSION.qualifies_speedup(gain) else None


def _unpriced_payload_issue(previous, before, after, pressure):
    """Use the same workload comparison for diagnostics on an open Normal pair."""
    from ..core.cost import RESOURCE_UNPRICED_WORK

    reasons = set(previous.get("resource_rejections", ()))
    if (previous["source"] != RESOURCE_ADMISSION_SOURCE
            or previous.get("rejection") != "resource-comparison-unavailable"
            or previous.get("blocked") or previous.get("comparable")
            or RESOURCE_UNPRICED_WORK not in reasons
            or not reasons <= {RESOURCE_NOMINAL_MARGIN, RESOURCE_UNPRICED_WORK}):
        return None
    return _equal_payload_pressure(before, after, pressure)


def _issue_mix(report, regions):
    """Split the existing packet charge by direction on the same projected IR."""
    from ..models.matrix.cost import _memory_bounds

    physical = {k: dict(global_payload_bytes=v[0], global_wave_packets=v[1]) for k, v in regions.items()}
    if not isinstance(report, dict) or not isinstance(report.get("operations"), list):
        raise ValueError("missing directional packet evidence")
    if not _memory_bounds({"projected_memory_request_bounds": report}, physical):
        raise ValueError("unproved directional packet evidence")
    mix = {}
    for op in report["operations"]:
        packets, size = _count(op["charged_wave_packets"]), _count(op["charged_payload_bytes"])
        if (not packets or not size or not _count(op["segment_bytes"])
                or not _count(op["maximum_aligned_segment_requests"]) or not _count(op["maximum_wave_issue_slots"])):
            raise ValueError("invalid directional packet charge")
        row = mix.setdefault(op["control_region"], dict(load=0, store=0, load_bytes=0, store_bytes=0))
        row[op["kind"]] += packets
        row[op["kind"] + "_bytes"] += size
    return mix


def _read_relief(before, after):
    # Stores alone do not shorten a load-to-use chain. Never pay for more
    # stores with fewer loads or move the reduction between control regions.
    return bool(before) and before.keys() == after.keys() and all(
        a["load_bytes"] == after[k]["load_bytes"] and a["store_bytes"] == after[k]["store_bytes"]
        and 0 < after[k]["load"] < a["load"] and after[k]["store"] <= a["store"]
        for k, a in before.items())


def promote_variant(pool, head, previous, binding, policy, *, service_minimum=None):
    """Keep the old width's full fallback queue and reference ABI for a new same-width layout."""
    from ..core.identity import candidate_key, digest

    w = head["num_warps"]
    if w != previous["num_warps"] or not previous["trial"] or previous.get("admitted"):
        raise ValueError("invalid width refinement")
    choice = dict(num_warps=w, trial=previous["trial"], source=policy, admitted=True, comparable=True,
                  blocked=False, rejection=None, evidence_sources=[*previous["evidence_sources"], policy],
                  materialized_input_sha256=previous["materialized_input_sha256"],
                  baseline_normal_sha256=head["baseline_normal_sha256"],
                  width_reference_abi=head["width_reference_abi"],
                  normal_projection_sha256=binding["normal_sha256"],
                  width_candidate_abi=binding["normal_with_abi_sha256"])
    if service_minimum is not None:
        # The second edge has a different reference. Do not multiply ratios
        # or pass a peer estimate off as the compiler-default price.
        choice.update(whole_kernel_time=False, refinement=dict(
            parent=candidate_key(head), parent_normal=head["normal_projection_sha256"],
            parent_abi=head["width_candidate_abi"], service_minimum=service_minimum))
    order = [choice, *pool["admitted"]]
    return pool | dict(decisions=[choice if item is previous else item for item in pool["decisions"]], admitted=order,
                       uncovered=[v for v in pool["uncovered"] if tuple(v) != candidate_key(previous)],
                       admitted_sha256=digest(json.dumps([pool["reference_identity"], order], sort_keys=True, allow_nan=False)))


def _width_choice(item, previous, ref, gain, *, admitted, registered):
    arm = item["inventory"]
    choice = dict(num_warps=item["num_warps"], trial=0, source=POLICY, admitted=admitted, comparable=True,
                  blocked=False, rejection=None, pressure_ratio=gain,
                  evidence_sources=[*previous["evidence_sources"], POLICY],
                  materialized_input_sha256=item["materialized_input_sha256"],
                  baseline_normal_sha256=ref["normal_sha256"],
                  normal_projection_sha256=arm["normal_sha256"],
                  width_reference_abi=ref["normal_with_abi_sha256"],
                  width_candidate_abi=arm["normal_with_abi_sha256"])
    if "pipeline_service" in item:
        from ..scheduling.rotating_service import _hash
        choice.update(pipeline_service_sha256=_hash(item["pipeline_service"]),
                      basis=item["pipeline_service"]["policy"])
    if registered:
        choice.update(comparison_kind="conditional-resource", whole_kernel_time=False)
    return choice


def refine(pool, report, options, grid, native, load, measure):
    """Ask for an independent Normal service comparison when the initial queue is empty."""
    from ..core.identity import candidate_key, digest

    base = report["unified_baseline"]
    if (pool["admitted"] or not base or base.get("trial") != 0
            or base["num_warps"] != options.num_warps or tuple(pool["reference"]) != candidate_key(base)):
        return pool
    events = {candidate_key(r): r for r in report["unified_event_evidence"]}
    rows = {candidate_key(r): r for r in report["unified_rows"]}
    from ..core.profiles import UNIFIED_POLICIES, UNIFIED_V2
    registered = report.get("layout_opt_policy") in UNIFIED_POLICIES
    eligible = [d for d in pool["decisions"] if d["trial"] == 0
                and d["num_warps"] != options.num_warps
                and events[candidate_key(d)].get("rejection") == "missing-reference-cost"]
    from .decision import request_exchange_service
    # Existing missing-price decisions keep their own coverage rules. A
    # conditional schedule may independently need the bounded Normal model.
    exchange = not eligible
    if exchange and registered:
        eligible = [d for d in pool["decisions"] if d["trial"] == 0 and d["num_warps"] > options.num_warps
                    and request_exchange_service(report, d)]
    if not eligible:
        return pool
    audit = dict(policy=POLICY, candidates=[])
    if not exchange:
        report["width_cost"] = audit
    unavailable = (ValueError, RuntimeError, KeyError, TypeError, ArithmeticError, IndexError)
    try:
        profile = physical_profile(options)
        ref = _observe(base, load, options, grid, native, measure, profile)
    except unavailable as exc:
        audit["unavailable"] = str(exc)
        return pool
    ref_requests = ref.pop("issue_requests", None)
    reference_raw = ref.pop("_nonmatrix", None)
    audit["reference"] = {k: v for k, v in ref.items() if k != "independent_services"}
    from .decision import active
    from .dispatch import secondary_event_keys

    retry = (getattr(options, "layout_analytic_width_secondary", False)
             and not report.get("backend_attempts") and "wave_secondary" not in report
             and not (not active(report) and getattr(options, "layout_analytic_secondary_admission", False)
                      and secondary_event_keys(report)))
    allow_issue = retry and getattr(options, "layout_analytic_width_issue", False)
    admission = DIRECTION_ADMISSION if active(report) else DEFAULT_ADMISSION
    qualified, deferred, issue, wider, narrower = [], [], [], [], []
    for previous in eligible:
        key = candidate_key(previous)
        row = rows[key]
        item = dict(num_warps=key[0], trial=0, materialized_input_sha256=row["materialized_input_sha256"],
                    admitted=False, comparable=False)
        audit["candidates"].append(item)
        try:
            arm = _observe(row, load, options, grid, native, measure, profile)
            requests = arm.pop("issue_requests", None)
            raw = arm.pop("_nonmatrix", None)
            item["inventory"] = {k: v for k, v in arm.items() if k != "independent_services"}
            gain = compare(ref, arm, profile["partitions"])
        except unavailable as exc:
            item["reason"] = str(exc)
            continue
        item.update(comparable=gain is not None, pressure_ratio=gain)
        if exchange:
            if allow_issue and reference_raw is not None and raw is not None:
                item.update(review_normal_service=True, reason=previous["rejection"])
                wider.append((item, previous, raw))
            continue
        reopened = False
        if registered and not can_review_width(previous):
            item["authority"] = width_authority(previous)
            reopened = (previous.get("materialized_input_sha256") == item["materialized_input_sha256"]
                        and matrix_review(report.get("layout_opt_policy"), previous, events[key], ref, arm, gain,
                                          admission=admission))
            if not reopened:
                item["reason"] = "earlier-comparison-closed"
                # A dynamic-work projection does not estimate the service
                # gained from a wider issue group. Reprice verified Normal
                # layouts, without treating lost CTAs as lost wave supply.
                if (active(report) and allow_issue and reference_raw is not None and raw is not None
                        and arm["width"] > ref["width"] and not arm["program"] and not ref["program"]
                        and (previous.get("source"), previous.get("rejection")) in {
                            ("projected-dynamic-work", "dynamic service reduces issue or resident supply"),
                            (RESOURCE_ADMISSION_SOURCE, "per-CTA-demand-increases"),
                            (RESOURCE_ADMISSION_SOURCE, "shared-scenarios-regression")}
                        and not previous.get("whole_kernel_time") and not previous.get("service_scope")
                        and not previous.get("service_state")
                        and previous.get("materialized_input_sha256") == row["materialized_input_sha256"]
                        and not previous.get("admitted") and not events[key].get("comparable")
                        and not events[key].get("blocked")):
                    item.update(review_normal_service=True, reprice_supply=True)
                    wider.append((item, previous, raw))
                    continue
                if (report.get("layout_opt_policy") == UNIFIED_V2
                        and allow_issue and reference_raw is not None and raw is not None
                        and arm["width"] > ref["width"]
                        and may_compare_normal_service(previous, events[key], scope="nonmatrix")):
                    item["review_normal_service"] = True
                    wider.append((item, previous, raw))
                continue
        if (not reopened and report.get("layout_opt_policy") == UNIFIED_V2 and active(report)
                and allow_issue and reference_raw is not None and raw is not None and arm["width"] < ref["width"]):
            narrower.append((item, previous, raw))
        if not valid_cost(gain) or not admission.qualifies_speedup(gain):
            item["reason"] = "width-unsupported" if gain is None else "width-below-margin"
            if (allow_issue and gain is None and reference_raw is not None and raw is not None
                    and arm["width"] > ref["width"] and getattr(options, "layout_analytic_width_nonmatrix", False)):
                wider.append((item, previous, raw))
            elif retry and not active(report) and _secondary_width(previous, ref["width"], gain):
                deferred.append((item, previous))
            elif allow_issue:
                issue_gain = _equal_payload_issue(previous, ref, arm, gain)
                local_gain = (_unpriced_payload_issue(previous, ref, arm, gain)
                              if issue_gain is None and registered else None)
                if issue_gain is not None or local_gain is not None:
                    check = dict(num_warps=key[0], trial=key[1], safe=False)
                    audit.setdefault("issue_read_checks", []).append(check)
                    try:
                        left = _issue_mix(ref_requests, ref["regions"])
                        right = _issue_mix(requests, arm["regions"])
                    except unavailable as exc:
                        check["unavailable"] = str(exc)
                        continue
                    check.update(reference=left, candidate=right, safe=_read_relief(left, right))
                    if check["safe"] and issue_gain is not None:
                        issue.append((item, previous, issue_gain))
                    if check["safe"] and local_gain is not None:
                        from ..models.exchange.transport_difference import compare as compare_transport
                        from ..analysis.source_visits import normal_transport_closure

                        check.update(pressure_ratio=local_gain, decision_authority=False,
                                     reason="missing-joint-dependency-and-placement-proof")
                        try:
                            context = options.layout_execution_context
                            ref_transport = normal_transport_closure(native, load(base)[0], base, context)
                            transport = normal_transport_closure(native, load(row)[0], row, context)
                            check["transport"] = compare_transport(ref, arm, ref_transport, transport, profile)
                        except unavailable as exc:
                            check["transport"] = dict(unavailable=str(exc), decision_authority=False)
            continue
        if arm["width"] > ref["width"]:
            try:
                review = widening_review(ref, arm)
            except unavailable as exc:
                item.update(comparable=False, reason=str(exc))
                continue
            item["widening_review"] = review
            if not review["safe"] or (reopened and not review["raw_safe"]):
                item["reason"] = "width-matrix-feed-pressure"
                continue
        if reopened:
            item["review_basis"] = "verified-matrix-supply"
        if active(report):
            if (item.get("widening_review", {}).get("raw_safe") and not exchange
                    and arm.get("independent_services") and all(arm["independent_services"])
                    and ref.get("independent_services") and all(ref["independent_services"])):
                from ..scheduling.rotating_service import quote
                try:
                    service = quote(audit["reference"], item["inventory"], load(base)[0], load(row)[0],
                                    native, options.layout_execution_context, profile, grid)
                    item["pipeline_service"] = service
                    if admission.qualifies_speedup(service["minimum"]):
                        item.update(original_pressure_ratio=gain, pressure_ratio=service["minimum"])
                        qualified.append((item, previous))
                        continue
                except unavailable as exc:
                    item["pipeline_unavailable"] = str(exc)
            # Pressure is supporting evidence only. Leave this pair open
            # for the joint conversion and other service comparisons.
            item["reason"] = "pressure-without-paired-service"
            continue
        qualified.append((item, previous))
    if not qualified and deferred:
        # Commit just the pressure winner to the existing risk/backend queue.
        item, previous = min(deferred, key=lambda pair: (-pair[0]["pressure_ratio"], pair[0]["num_warps"]))
        audit["secondary"] = dict(minimum_pressure_ratio=SECONDARY_ADMISSION.minimum_speedup,
                                  eligible=[candidate_key(d) for _, d in deferred], winner=candidate_key(previous))
        item["primary_reason"] = item.pop("reason")
        qualified.append((item, previous))
    if not qualified and issue and not active(report):
        # Existing primary, event and secondary choices take precedence.
        audit["issue_review"] = dict(policy="equal-payload-issue-read-v2", keys=[candidate_key(d) for _, d, _ in issue])
        for item, previous, gain in issue:
            item["primary_reason"] = item.pop("reason")
            item["original_pressure_ratio"] = item["pressure_ratio"]
            item["pressure_ratio"] = gain
            qualified.append((item, previous))
    if not qualified and narrower:
        from .nonmatrix_width import review_narrow
        qualified = review_narrow(audit, ref, reference_raw, narrower, profile, grid, admission=admission)
    if not qualified and wider:
        from .nonmatrix_width import review as review_wider
        qualified = review_wider(audit, ref, reference_raw, wider, profile, grid, admission=admission)
    if exchange:
        # Only the bounded service endpoints may qualify this independent
        # argument. Keep unrelated fallbacks closed if no evidence survives.
        tests = (audit.get("nonmatrix_review") or {}).get("checks", ())
        accepted = {p["num_warps"] for p in tests if p.get("accepted")
                    and valid_cost(p.get("independent_request_gain"))
                    and admission.qualifies_speedup(p["independent_request_gain"])}
        qualified = [(p, old) for p, old in qualified if p["num_warps"] in accepted]
        report["width_cost" if qualified else "independent_exchange_review"] = audit
    if not qualified:
        return pool
    order = []
    for item, previous in qualified:
        item.update(admitted=True, previous=previous)
        order.append(_width_choice(item, previous, ref, item["pressure_ratio"], admitted=True, registered=registered))
    order.sort(key=lambda c: (-c["pressure_ratio"], c["num_warps"]))
    by_key = {candidate_key(c): c for c in order}
    return pool | dict(decisions=[by_key.get(candidate_key(d), d) for d in pool["decisions"]],
                       admitted=order, uncovered=[k for k in pool["uncovered"] if tuple(k) not in by_key],
                       admitted_sha256=digest(json.dumps([pool["reference_identity"], order],
                                                        sort_keys=True, allow_nan=False)))

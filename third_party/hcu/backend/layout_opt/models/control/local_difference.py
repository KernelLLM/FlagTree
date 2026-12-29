"""Pair structured TTGIR work before asking for a whole-kernel time.

A common region has zero signed *difference*, never a zero absolute price.
Only complete, bound service inventories can enter the existing visit gate.
"""
from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite

from ...analysis.control_pairing import STAGE, compare_observations, observe_normal_control
from ...core.cost import DEFAULT_ADMISSION, DIRECTION_ADMISSION
from ...core.evidence import comparison_evidence
from ...core.identity import physical_input_identity
from ...core.profiles import UNIFIED_V2
from ..memory import visit_service
from . import block_liveness, collective_difference, conversion_difference, grid_completion, launch_distribution, paired_margin
from .addressing import inventory, pair_accesses
from .memory_bounds import logical_bounds, paired_bounds, request_bounds
from .shared_loop_cost import compare_same_control, compare_visit_prices

POLICY = "structured-local-difference-v1"
_ERRORS = (AttributeError, IndexError, KeyError, OSError, OverflowError, RuntimeError, TypeError, ValueError)
_CONTROL = {"scf.for", "scf.if", "scf.while"}
_REASONS = {"loop bounds lack a proof of independence from program ID",
            "control path or supported value binding could not be proved for every CTA"}


def memory_gap(reason):
    return (reason == "whole-kernel memory geometry ownership budget exceeded"
            or isinstance(reason, str) and reason.startswith("unresolved memory access:"))


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _regions(graph, function):
    """SSA-number independent physical signatures, including definition edges.

    Compare only within a verified layout-only family. A changed conversion
    remains visible to its consumers, even across a region boundary.
    """
    nodes = {n["id"]: n for n in graph["nodes"]}
    types = {v["id"]: v["type"] for v in graph["values"]}
    children = defaultdict(list)
    for block in graph["blocks"]:
        children[block["parent_operation"]].append(block)
    entry, = [n for n in nodes.values() if n["operation"] == "tt.func"]
    signatures, producer, edges, effects, limits = {}, {}, set(), [], set()
    seen, conversions = set(), {}

    def token(value, region):
        origin, identity = producer[value]
        if origin != region:
            edges.add((origin, region, identity))
        return identity

    def walk(block, path, owner, *, combine=False):
        control = 0
        terms = []
        for index, arg in enumerate(block["arguments"]):
            producer[arg] = path, (owner, index, types[arg])
        for oid in block["operations"]:
            node = nodes[oid]
            name = node["operation"]
            if name == "ttg.convert_layout":
                conversions[oid] = path
            collective = name in ("tt.reduce", "tt.scan")
            if oid in seen or (node["region_count"] and (combine or not (collective or name in _CONTROL))):
                raise ValueError("unsupported-control-region")
            seen.add(oid)
            inputs = tuple(token(v, path) for v in node["inputs"])
            outputs = tuple(types[v] for v in node["outputs"])
            effect = node["memory_effect"]
            if name == "scf.while":
                # Its condition and body have different multiplicities. Keep
                # both per-visit prices without assuming a common trip count.
                limits.add("while-exit-and-recurrence-unproved")
            if name in _CONTROL and (outputs or name == "scf.for" and len(inputs) != 3):
                limits.add("loop-carried-or-branch-result")
            if name.startswith("ttg.local_") or effect not in ("none", "read", "write"):
                limits.add("opaque-effect-or-shared-state")
            if name in ("tt.store", "tt.load") or effect != "none":
                effects.append((path, name, effect, inputs, outputs))
            # The ordinal distinguishes equal-looking loads at distinct points.
            identity = _digest(repr((path, len(terms), name, inputs, outputs,
                                     sorted(node["integer_attributes"].items()), effect)))
            terms.append(identity)
            if name in _CONTROL:
                branches = set()
                for nested in children[oid]:
                    branch = nested["region_index"]
                    if branch in branches:
                        raise ValueError("multiple-blocks-in-structured-arm")
                    branches.add(branch)
                    walk(nested, f"{path}/{name}.{control}/{branch}.0", identity)
                control += 1
            elif collective:
                # Native service includes the combiner in the parent's price.
                # Bind its SSA without adding a second visit or a second charge.
                limits.add("collective-implementation-not-certified")
                nested, = children[oid]
                body = walk(nested, path, identity, combine=True)
                identity = _digest(repr((identity, body)))
                terms[-1] = identity
            for index, output in enumerate(node["outputs"]):
                producer[output] = path, (identity, index, types[output])
        if combine:
            return tuple(terms)
        signatures[path] = tuple(terms)

    if len(children[entry["id"]]) > 1:
        limits.add("multi-block-liveness-unproved")
    for i, block in enumerate(children[entry["id"]]):
        if block["region_index"] != 0:
            raise ValueError("invalid-function-region")
        # The native certificate, not block order, determines reachability.
        walk(block, f"{function}/0.{i}", (function, i))
    if len(seen) != len(nodes) - 2:
        raise ValueError("partial-operation-inventory")
    return dict(regions=signatures, edges=edges, effects=effects, limits=limits, conversions=conversions)


def _observe(native, module, row, context, profile, grid, origin):
    from .default_source_cost import _normal_service

    text = module.str_nodebug()
    if (not module.verify() or _digest(text) != physical_input_identity(row)
            or module.get_int_attr("ttg.num-warps") != row["num_warps"]
            or module.get_int_attr("ttg.num-ctas") != 1 or len(text) > 2**21):
        raise ValueError("unbound-local-layout")
    graph = json.loads(native.analyze_early_layout(module, context, STAGE, 1))
    if (graph.get("available") is not True or graph.get("input_sha256") != _digest(text)
            or graph.get("execution_context_sha256") != _digest(context) or graph.get("passes_executed") != 0):
        raise ValueError("unbound-local-graph")
    arm = _regions(graph, module.get_entry_func_name())
    try:
        arm["access"] = inventory(graph, text, normal=bool(row.get("physical_input_sha256")))
    except _ERRORS as exc:
        arm["limits"].add("access:" + str(exc))
    resources = graph["resources"]
    arm.update(pressure=resources, control=None, work={}, width=row["num_warps"])
    try:
        arm["control"] = observe_normal_control(module, native, context, origin=origin)
    except _ERRORS as exc:
        arm["limits"].add("control:" + str(exc))
    if arm["control"]:
        if "multi-block-liveness-unproved" in arm["limits"]:
            try:
                arm["block_liveness"] = block_liveness.observe(graph, arm["control"], module.get_entry_func_name())
                arm["limits"].remove("multi-block-liveness-unproved")
            except _ERRORS as exc:
                arm["block_liveness"] = dict(unavailable=str(exc))
        try:
            arm["launch_groups"] = launch_distribution.observe(graph, arm["control"], context, grid)
        except _ERRORS:
            # Without a static predicate keep the original common path bounds.
            arm["launch_groups"] = []
    try:
        service = _normal_service(native, module, context, profile, grid)
        physical = service["physical_wave_work"]
        arm["work"] = physical["per_control_region_invocation"]
        arm["limits"].update(physical["unresolved"])
        if row.get("physical_input_sha256") and service.get("normal_scan_services"):
            arm["limits"].add("unpriced-normal-scan-service")
        closure = None
        arm["conversion_sites"] = []
        if arm["conversions"] and "access" in arm:
            try:
                if not service.get("normal_matrix_projection"):
                    raise ValueError("conversion-service-already-included-or-unbound")
                closure = json.loads(native.analyze_current_layout_transport_closure(module, context))
                arm["conversion_sites"] = conversion_difference.observe(
                    graph, closure, arm["conversions"], profile, arm["width"])
            except _ERRORS as exc:
                arm["conversion_error"] = str(exc)
        if not arm["control"] and "access" in arm and not physical["unresolved"]:
            try:
                arm["collective"] = collective_difference.observe(
                    native, module, graph, context, arm, profile, grid, origin, closure)
            except _ERRORS as exc:
                arm["collective_error"] = str(exc)
        if "access" in arm:
            try:
                arm["bounds"] = request_bounds(graph, service, arm["access"], text=text, context=context)
            except _ERRORS as exc:
                arm["limits"].add("requests:" + str(exc))
    except _ERRORS as exc:
        arm["limits"].add("service:" + str(exc))
    if "access" in arm and "bounds" not in arm:
        arm["bounds"] = logical_bounds(graph, arm["access"])
    if module.str_nodebug() != text:
        raise ValueError("local-observer-mutated-input")
    return arm


def _guards(before, after, access):
    issues = before["limits"] | after["limits"]
    if before["width"] != after["width"]:
        issues.add("changed-resident-wave-domain")
    if before["edges"] != after["edges"]:
        issues.add("changed-live-across-region")
    if access and access["proved"]:
        if access["changed_layout_sites"]:
            issues.add("changed-access-layout-needs-geometry")
    elif access:
        issues.update(access["reasons"])
    elif before["effects"] != after["effects"]:
        issues.add("changed-memory-or-effect-path")
    a, b = before["pressure"], after["pressure"]
    for p in (a, b):
        if (p.get("available") is not True or p.get("unknown_values") != []
                or p.get("shared_footprint_complete") is not True or p.get("shared_bytes") != 0):
            issues.add("unproved-shared-or-register-footprint")
    for key in ("packed_peak_words_per_thread", "unpacked_peak_words_per_thread"):
        if not all(type(p.get(key)) is int and p[key] >= 0 for p in (a, b)) or b[key] > a[key]:
            issues.add("register-pressure-not-bounded")
    return issues


def _valu(work):
    """Same scoped service units as the matrix path, without MMAC or LDS."""
    def count(x):
        if type(x) not in (float, int) or not isfinite(x) or x < 0:
            raise ValueError("invalid-local-service")
        return x

    if any(count(work[k]) for k in ("cta_barriers", "wave_sync_sites", "cross_wave_reduce_invocations",
                                    "shuffle_wave_words", "reduce_register_combine_wave_groups",
                                    "reduce_intra_wave_combine_wave_groups", "reduce_cross_wave_combine_wave_groups")):
        raise ValueError("unproved-cross-lane-work")
    if any(count(work[k]["wave_packets"]) for k in ("lds_read", "lds_write")):
        raise ValueError("unproved-local-exchange")
    return count(work["valu_ns_cu"])


def _nominal(left, right, tariff):
    """Legacy packet-only fallback for regions without paired geometry."""
    a, b = left["global_wave_packets"] * tariff, right["global_wave_packets"] * tariff
    if type(tariff) not in (int, float) or tariff <= 0 or not isfinite(a + b):
        raise ValueError("invalid-local-packet-price")
    return dict(reference=[a, a], candidate=[b, b], delta=[a - b, a - b])


def _compare(before, after, tariff, *, rates=None, grid_model=None, admission=DEFAULT_ADMISSION):
    """Record partial service differences even when a full ranking is unsafe."""
    access = None
    if "access" in before and "access" in after:
        access = pair_accesses(before["access"], after["access"])
    issues = _guards(before, after, access)
    bounds = None
    if access and access["proved"] and "bounds" in before and "bounds" in after:
        bounds = paired_bounds(before["bounds"], after["bounds"], tariff,
                               changed=set(access["changed_layout_sites"]))
        if bounds["unavailable_sites"]:
            issues.add("incomplete-paired-request-bounds")
        if any(r["projected_bytes"][0] < 0 for r in bounds["regions"].values()):
            issues.add("possible-increase-in-active-bytes")
    a, b = before["regions"], after["regions"]
    if a.keys() != b.keys():
        raise ValueError("different-region-tree")
    if any(arm["work"].keys() - a.keys() for arm in (before, after)):
        issues.add("unbound-service-region")
    control = None
    if before["control"] and after["control"]:
        control = compare_observations(before["control"], after["control"])
    if not control or not control["proved"]:
        issues.add((control or {}).get("reason") or "no-common-control-certificate")
    common, unknown, omitted = [], [], []
    work_delta, memory_service = {}, {}
    paired = bounds["regions"] if bounds else {}
    quotes = {mode: ({}, {}) for mode in ("overlap", "serial")}
    deltas = {mode: {} for mode in quotes}
    for region in sorted(a):
        left, right = (arm["work"].get(region) for arm in (before, after))
        # Standalone memory work remains useful when an unrelated reduction
        # or LDS action prevents a full local service quote.
        memory = None
        if region in paired:
            try:
                if rates is None:
                    raise ValueError("unbound-memory-service-profile")
                evidence = visit_service.price_region(rates, region, paired[region], before, after)
                memory = evidence["memory_ns"]
                memory_service[region] = evidence
            except _ERRORS as exc:
                memory_service[region] = dict(fallback=str(exc))
        same = a[region] == b[region] and left == right
        if same:
            common.append(region)
        try:
            if left is None or right is None:
                raise ValueError("missing-region-service")
            if memory is None:
                memory = _nominal(left, right, tariff)
            combined = visit_service.combine(_valu(left), _valu(right), memory)
            if any(w.get("unclassified_scalar_wave_groups") != 0 for w in (left, right)):
                if not same:
                    issues.add("unclassified-changed-scalar-work")
                omitted.append(region)
            work_delta[region] = {}
            for key in ("global_payload_bytes", "duplicate_read_bytes", "global_wave_packets",
                        "valu_wave_groups", "unique_pointwise_wave_groups"):
                if not all(type(w[key]) in (int, float) and isfinite(w[key]) and w[key] >= 0
                           for w in (left, right)):
                    raise ValueError("invalid-region-work")
                work_delta[region][key] = left[key] - right[key]
                if right[key] > left[key]:
                    issues.add("increased-" + key)
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            work_delta.pop(region, None)
            # Equal invalid quotes are still invalid. Only a genuinely
            # absent, common service may cancel in the signed diagnostic.
            if left is not None and right is not None:
                issues.add("unsupported-or-invalid-region-service:" + str(exc))
            if not same:
                unknown.append(region)
                continue
            # A verified equal unknown cancels in a signed service comparison
            # only. Keep it out of both absolute inventories.
            if region not in omitted:
                omitted.append(region)
            for costs in deltas.values():
                costs[region] = (0., 0.)
            continue
        for mode, (reference, alternative) in quotes.items():
            reference[region] = tuple(combined[mode]["reference"])
            alternative[region] = tuple(combined[mode]["candidate"])
            deltas[mode][region] = tuple(combined[mode]["delta"])

    # Missing scope or implementation information may invalidate even a
    # structural match. Only a fully guarded signed proof can cancel work.
    signed_safe = not issues and not unknown
    if unknown:
        issues.add("unpriced-changed-region")
    if omitted:
        issues.add("absolute-service-incomplete")
    result = dict(common_regions=common, unpriced_changes=unknown, incomplete_regions=omitted,
                  work_delta=work_delta, signed_nonregression=False,
                  # Only publish a scalar when both endpoints agree.
                  service_delta_ns={name: {k: v[0] for k, v in costs.items() if v[0] == v[1]}
                                    for name, costs in deltas.items()},
                  service_delta_bounds_ns=deltas, memory_service=memory_service,
                  visit_service_ns={mode: dict(reference=l, candidate=r) for mode, (l, r) in quotes.items()},
                  limits=sorted(issues), whole_kernel_time=False)
    if "block_liveness" in before or "block_liveness" in after:
        result["block_liveness"] = {k: arm.get("block_liveness")
                                    for k, arm in zip(("reference", "candidate"), (before, after))}
    if "bounds" in after:
        result["request_bounds"] = after["bounds"]
    if bounds is not None:
        result["request_delta"] = bounds
    if access:
        result["access_pair"] = access
        result["peak_words_per_thread"] = {
            key: [arm["pressure"].get(key) for arm in (before, after)]
            for key in ("packed_peak_words_per_thread", "unpacked_peak_words_per_thread")
        }
    if not unknown and control and control["proved"]:
        safety = compare_same_control(control, deltas, require_unknown=False, require_strict_scenarios=False)
        result["visit_check"] = safety
        result["signed_nonregression"] = signed_safe and safety["admitted"]
        if not safety["admitted"]:
            result["limits"].append(safety["reason"])
    if grid_model:
        try:
            result["grid_completion"] = grid_completion.estimate(
                grid_model, before, after, control, memory_service, _valu,
                access_pair=access if bounds and not bounds["unavailable_sites"] else None, admission=admission)
        except _ERRORS as exc:
            result["grid_completion"] = dict(status="partial", limits=[str(exc)])
    if (grid_model and not control and bounds and not bounds["unavailable_sites"]
            and any("collective" in arm or "collective_error" in arm for arm in (before, after))):
        try:
            for arm in (before, after):
                if "collective" not in arm:
                    raise ValueError(arm.get("collective_error", "missing-collective-arm"))
            result["collective_difference"] = collective_difference.compare(
                before, after, access, memory_service, grid_model)
        except _ERRORS as exc:
            result["collective_difference"] = dict(reason=str(exc))
    if (grid_model and bounds and not bounds["unavailable_sites"]
            and any(arm.get("conversions") for arm in (before, after))):
        try:
            receipt = conversion_difference.compare(before, after, result, grid_model)
            result["conversion_difference"] = receipt
            collective = result.get("collective_difference", {})
            if collective.get("scope"):
                collective["physical"]["unpriced_conversion_regions"] = receipt["unpriced_regions"]
                collective["conversion_service_delta_ns"] = receipt["exchange_delta_ns"]["dependency_ns"]
        except _ERRORS as exc:
            result["conversion_difference"] = dict(reason=str(exc))
    if result["limits"]:
        return result, None
    if grid_model:
        completion = result["grid_completion"]
        if completion["status"] == "finite":
            price = grid_completion.compare(completion, admission=admission)
            result["whole_kernel_time"] = bool(price and price.comparable)
            if price is None:
                result["limits"].append("incomplete-grid-comparison")
            return result, price
        # Keep the existing symbolic visit proof separate from a finite
        # grid estimate. A capacity change cannot cancel in a visit ratio.
        plans = completion.get("residency", {})
        if completion["status"] != "symbolic" or any(
                plans["reference"][k]["resident_ctas"] != plans["candidate"][k]["resident_ctas"]
                for k in plans["reference"]):
            result["limits"].append("incomplete-grid-comparison")
            return result, None
        # Use the shared difference bound only after every existing physical
        # guard, a complete inventory and equal resident exposure.
        if admission == DIRECTION_ADMISSION:
            visits = result.get("visit_check", {}).get("scenarios") or {}
            if (not visits or completion.get("changed_edges") or not result.get("signed_nonregression")
                    or any(v["minimum_delta_ns"] is None or v["minimum_delta_ns"] <= 0 for v in visits.values())):
                result["limits"].append("unproved-strict-visit-direction")
                return result, None
        return result, paired_margin.compare(completion["active_margin"], admission=admission)
    price, proof = compare_visit_prices(control, quotes, admission.minimum_speedup)
    result["visit_check"] = proof
    return result, price


def local_pool(baseline, rows, options, grid, native, load, seed, source, lineage, profile, source_name):
    """Only supplement uncovered control or address gaps in non-matrix v2 pools."""
    gap = memory_gap(baseline.get("failure"))
    if ((not gap and baseline.get("failure") not in _REASONS) or baseline.get("ordinary_event_identity_conflict")
            or not getattr(options, "layout_analytic_allow_assumptions", False)
            or json.loads(options.layout_analytic_profile).get("layout_opt_policy") != UNIFIED_V2):
        return None, None
    context = options.layout_execution_context
    origin = lineage["source_sha256"]
    if (not context or lineage.get("context_sha256") != _digest(context)
            or origin != _digest(str(source))
            or list(grid) != json.loads(context)["grid"]):
        raise ValueError("unbound-local-launch")
    tariff = profile()["global_packet_ns"]
    payload = options.layout_analytic_resource_fallback_profile
    report = dict(visit_policy=POLICY, scores=[], admission=[], reference_sha256=baseline["materialized_input_sha256"],
                  context_sha256=lineage["context_sha256"], source_sha256=origin)
    if baseline.get("physical_input_sha256"):
        report["reference_physical_input_sha256"] = baseline["physical_input_sha256"]
    try:
        rates = visit_service.prices(payload, grid, tariff)
        report["memory_prices"] = rates
    except _ERRORS:
        rates = None
    grid_model = None
    if rates:
        try:
            grid_model = grid_completion.profile(payload, rates)
            report["grid_model"] = grid_model
        except _ERRORS as exc:
            report["grid_unavailable"] = str(exc)
    try:
        ref = _observe(native, seed, baseline, context, payload, grid, origin)
    except _ERRORS as exc:
        return None, report | dict(rejected=str(exc))
    if "bounds" in ref:
        report["reference_bounds"] = ref["bounds"]
    if "access" in ref:
        report["reference_accesses"] = ref["access"]["sites"]
    if gap:
        # Paired expressions can share an unknown. They cannot establish an
        # absolute service floor for the unresolved lanes, offsets or alignment.
        ref["limits"].add("unresolved-reference-memory-geometry")
    for row in rows:
        if (row is baseline or not row.get("input_sha256") or row.get("ordinary_event_identity_conflict")
                or row.get("failure") == "candidate changed logical shapes, types, attributes or SSA"):
            continue
        key = row["num_warps"], row["trial"]
        item = dict(key=key, num_warps=key[0], trial=key[1],
                    materialized_input_sha256=row.get("materialized_input_sha256"))
        physical_identity = ({"physical_input_sha256": row["physical_input_sha256"]}
                             if row.get("physical_input_sha256") else {})
        item.update(physical_identity)
        report["scores"].append(item)
        if key[0] != baseline["num_warps"]:
            item["rejected"] = "changed-resident-wave-domain"
            continue
        try:
            arm = _observe(native, load(row, False), row, context, payload, grid, origin)
            if memory_gap(row.get("failure")):
                arm["limits"].add("unresolved-candidate-memory-geometry")
            detail, price = _compare(ref, arm, tariff, rates=rates, grid_model=grid_model,
                                     admission=DIRECTION_ADMISSION if physical_identity else DEFAULT_ADMISSION)
            item.update(detail)
            if not price or not price.qualifies:
                item["rejected"] = price.reason if price else detail["limits"][0]
                if not (physical_identity and price and price.comparable and detail["whole_kernel_time"]):
                    continue
            if physical_identity and detail["whole_kernel_time"]:
                physical_identity.update(context_sha256=lineage["context_sha256"],
                                         normal_pair=dict(reference=baseline["normal_ttgir_sha256"],
                                                          candidate=row["normal_ttgir_sha256"]))
            report["admission"].append(comparison_evidence(
                row, source_name, price, symbolic_visit_prices=not detail["whole_kernel_time"],
                whole_kernel_time=detail["whole_kernel_time"], visit_policy=POLICY, **physical_identity))
        except _ERRORS as exc:
            item["rejected"] = str(exc)
    return None, report

"""Shared control-visit and resource-difference facts for the unified policy."""

from collections import defaultdict
import json
import math
import re

from ..analysis import source_visits as visits
from .control.default_source_cost import _normal_service
from .memory.region_memory import normal_memory
from .control.shared_loop_cost import _tree_bounds
from ..config.analytic import validate_resource_fallback_profile
from ..core.contributions import Contribution
from ..core.identity import candidate_key, digest
from .execution_facts import frozen_members
from .execution_sources import _unresolved_execution


SCHEMA = "hcu-paired-source-control-resource-v1"
_SCALAR = re.compile(r"(?:i\d+|index|f32|!tt\.ptr<[^>]+>)\Z")
_VALUE = r"%[\w.$#]+"
_F32_LITERAL = re.compile(rf"^\s*{_VALUE} = arith.constant (-?[0-9.]+(?:[eE][+-]?\d+)?|0x[0-9a-fA-F]+) : f32\s*$")
_F32_CMP = re.compile(rf"^\s*{_VALUE} = arith.cmpf ([a-z]+), {_VALUE}, {_VALUE} : f32\s*$")
_SCOPE_GAPS = {"matrix issue is outside this projection", "unresolved branch multiplicity",
               "multi-block control multiplicity unresolved"}
_COUNTS = ("cta_barriers", "cross_wave_reduce_invocations", "reduce_cross_wave_combine_wave_groups",
           "reduce_intra_wave_combine_wave_groups", "reduce_register_combine_wave_groups", "shuffle_wave_words",
           "unclassified_scalar_wave_groups", "unique_pointwise_wave_groups", "valu_wave_groups", "wave_sync_sites")


def _guard_scope(module, graph, scope, function, execution_context):
    """Extend guard fingerprints without changing any native operation or physical work."""
    if graph.get("outline_only"):
        result = visits._Scope(graph, scope, function)
        result.guard_extension_receipt = dict(outline_only=True, runtime_tensor_contents_used=False)
        return result
    by_value = {value["id"]: value for value in graph["values"]}
    nodes = {node["id"]: node for node in graph["nodes"]}
    definitions = {value: node for node in graph["nodes"] for value in node["outputs"]}
    attributes, operands, unsupported = {}, {}, set()
    lines = module.str_nodebug().splitlines()
    constants = [node for node in nodes.values() if node["operation"] == "arith.constant" and
                 len(node["outputs"]) == 1 and by_value[node["outputs"][0]]["type"] == "f32"]
    literals = [match[1] for line in lines if (match := _F32_LITERAL.fullmatch(line))]
    if len(constants) == len(literals):
        for node, literal in zip(constants, literals, strict=True):
            attributes[node["id"]] = dict(node["integer_attributes"], value=literal,
                                          float_literal_encoding="canonical-mlir-f32")
    else:
        unsupported.update(node["id"] for node in constants)
    comparisons = [node for node in nodes.values() if node["operation"] == "arith.cmpf" and
                   len(node["inputs"]) == 2 and all(by_value[arg]["type"] == "f32" for arg in node["inputs"])]
    predicates = [match[1] for line in lines if (match := _F32_CMP.fullmatch(line))]
    if (len(comparisons) == len(predicates) and
            all(type(node["integer_attributes"].get("predicate")) is int for node in comparisons)):
        for node, spelling in zip(comparisons, predicates, strict=True):
            attributes[node["id"]] = dict(node["integer_attributes"], float_predicate_spelling=spelling)
    else:
        unsupported.update(node["id"] for node in comparisons)
    for node in nodes.values():
        if not any(by_value[value]["type"] == "f32" for value in node["outputs"]):
            continue
        if node["operation"] == "tt.load":
            if (len(node["inputs"]) != 1 or node["memory_effect"] != "read" or
                    node["integer_attributes"].get("isVolatile") != 0):
                unsupported.add(node["id"])
        elif node["operation"] not in {"arith.constant", "scf.for", "scf.if"}:
            unsupported.add(node["id"])

    grid = json.loads(execution_context)["grid"]
    pid_casts = []
    for node in nodes.values():
        if node["operation"] != "tt.addptr" or len(node["inputs"]) != 2:
            continue
        pointer, offset = node["inputs"]
        cast = definitions.get(offset)
        if (not by_value[pointer]["type"].startswith("!tt.ptr<") or not cast or
                cast["operation"] != "arith.extsi" or len(cast["inputs"]) != 1 or
                by_value[offset]["type"] != "i64"):
            continue
        original, = cast["inputs"]
        pid = definitions.get(original)
        if not pid or pid["operation"] != "tt.get_program_id" or by_value[original]["type"] != "i32":
            continue
        axis = pid["integer_attributes"].get("axis")
        # HCU AddPtrOpConversion uses LLVM GEP. Both offsets have the same
        # integer value for every bound program ID. Only the guard identity
        # ignores the redundant sign-extension; the real cast remains work.
        if type(axis) is int and 0 <= axis < 3 and 0 < grid[axis] <= 2**31:
            operands[node["id"]] = [pointer, original]
            pid_casts.append(dict(pointer_operation=node["id"], cast_operation=cast["id"],
                                  pid_operation=pid["id"], axis=axis, grid_extent=grid[axis]))
    result = visits._Scope(graph, scope, function, scalar_pattern=_SCALAR,
        scalar_ops=visits._SCALAR_OPS | {"arith.cmpf"}, guard_operands=operands,
        guard_attributes=attributes, unsupported_guard_nodes=unsupported)
    result.guard_extension_receipt = dict(float_guard_attributes=attributes,
        normalized_pid_pointer_casts=pid_casts, unsupported_float_producers=len(unsupported),
        float_rule="canonical f32 constants, unmasked nonvolatile scalar loads, typed cmpf predicate",
        arithmetic_guard_casts_are_not_price_elimination=True, runtime_tensor_contents_used=False)
    return result


def _unknown_controls(scope):
    result = set()
    def walk(node):
        for child in node["children"]:
            if child["count"] is None:
                result.add((child["kind"], child["key"]))
            for arm in child["children"]:
                walk(arm)
        for alias in node.get("aliases", ()):
            walk(alias)
    walk(scope)
    return result


def _require_complete_common(mapping, unknown):
    if mapping.get("proved") is not True or mapping.get("private_attachments"):
        raise ValueError(mapping.get("reason") or "arm-private-controls-remain")
    matched = {(control["kind"], control["source"]) for control in mapping["shared_controls"] if control["count"] is None}
    if matched != unknown:
        raise ValueError("source-runtime-controls-not-all-mapped")


def _quantity(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("unavailable nonnegative physical count")
    return value


def _resource_arm(row, module, mapping, options, grid, native, profile):
    identity = row["input_sha256"]
    if digest(module.str_nodebug()) != identity or mapping["normal_sha256"] != identity:
        raise ValueError("scored projection differs from paired source visit mapping")
    report = _normal_service(native, module, options.layout_execution_context, profile, grid)
    physical = report["physical_wave_work"]
    gaps = set(physical["unresolved"])
    if gaps - _SCOPE_GAPS:
        raise ValueError("unpriced region geometry: " + "|".join(sorted(gaps - _SCOPE_GAPS)))
    regions = physical["per_control_region_invocation"]
    inventory = report["projected_memory_request_bounds"]
    memory = normal_memory(report, regions)
    metrics = defaultdict(dict)
    for region, work in regions.items():
        for field in _COUNTS:
            value = _quantity(work[field])
            metrics[field][region] = (value, value)
        for side in ("lds_read", "lds_write"):
            for field in ("issued_lane_bytes", "wave_packets"):
                value = _quantity(work[side][field])
                metrics[f"{side}_{field}"][region] = (value, value)
        for i, field in enumerate(("vmem_issued_wave_slots", "vmem_payload_to_aligned_segment_bound_bytes")):
            low, high = memory[region]["masked-empty"][i], memory[region]["segment-upper"][i]
            if not 0 <= low <= high:
                raise ValueError("invalid native VMEM interval")
            metrics[field][region] = (low, high)
    closure = json.loads(native.analyze_current_layout_transport_closure(module, options.layout_execution_context))
    matrix = closure["scoped_work"]["matrix"]
    if matrix.get("dots"):
        if matrix.get("complete") is not True or any(dot["available"] is not True for dot in matrix["dots"]):
            raise ValueError("unavailable native matrix count by region")
        counts = defaultdict(lambda: defaultdict(float))
        for dot in matrix["dots"]:
            counts[dot["service"]][dot["control_region"]] += _quantity(dot["services_per_cta"])
        for service, by_region in counts.items():
            metrics[f"matrix_services:{service}"] = {region: (by_region[region], by_region[region]) for region in regions}
    elif "matrix issue is outside this projection" in gaps:
        raise ValueError("incomplete native matrix operation inventory")
    mapped = {field: visits.project_complete_visits(mapping, cost) for field, cost in metrics.items()}
    if digest(module.str_nodebug()) != identity:
        raise ValueError("resource analysis changed frozen scored layout")
    return dict(metrics=mapped, physical_region_receipt=physical, mask_request_inventory=inventory, matrix=matrix,
                source_sha256=mapping["source_sha256"], arm_id=mapping["arm_id"], complete_region_inventory=True,
                profile_sha256=digest(profile), context_sha256=digest(options.layout_execution_context), input_sha256=identity)


def _unknown_regions(tree):
    result = set()
    def walk(node, conditional=False):
        kind = node["kind"]
        if kind in ("root", "sequence") and conditional:
            result.add(node["region_id"])
        if kind == "branch":
            conditional |= node["taken_arm"] is None
        if kind == "loop":
            conditional |= node["trip_count"] is None
        for child in node["children"]:
            walk(child, conditional)
    walk(tree)
    return result


def _export_range(bounds):
    return dict(lower=bounds.low if math.isfinite(bounds.low) else None,
                upper=bounds.high if math.isfinite(bounds.high) else None,
                negative_unbounded=bounds.low == -math.inf, positive_unbounded=bounds.high == math.inf)


def resource_differences(certificate, reference, candidate):
    """Bound reference-minus-candidate projected work on every shared visit.

    Equal exact terms under an unknown shared count cancel for that dimension.
    Unknown VMEM request intervals remain independent unless a different
    memory proof establishes correlation. None of these quantities is time.
    """
    if certificate.get("proved") is not True or not certificate.get("control_sha256"):
        raise ValueError("missing shared visit certificate")
    if (reference["profile_sha256"] != candidate["profile_sha256"] or
            reference["context_sha256"] != candidate["context_sha256"] or
            reference["source_sha256"] != candidate["source_sha256"] or reference["arm_id"] == candidate["arm_id"] or
            reference.get("complete_region_inventory") is not True or candidate.get("complete_region_inventory") is not True or
            reference["metrics"].keys() != candidate["metrics"].keys()):
        raise ValueError("incomparable projected resource dimensions or profiles")
    tree = certificate["region_tree"]
    bound = digest(json.dumps([reference["source_sha256"], reference["context_sha256"], tree],
                              sort_keys=True, separators=(",", ":"), allow_nan=False))
    if certificate["control_sha256"] != bound:
        raise ValueError("resource arms differ from shared source control binding")
    uncertain = _unknown_regions(tree)
    metrics = {}
    for field, before in reference["metrics"].items():
        after = candidate["metrics"][field]
        differences, equal = {}, []
        for region in sorted(before.keys() | after.keys()):
            ref, alt = before.get(region, (0., 0.)), after.get(region, (0., 0.))
            if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   for value in (*ref, *alt)) or ref[0] > ref[1] or alt[0] > alt[1]:
                raise ValueError("invalid resource interval")
            differences[region] = (ref[0] - alt[1], ref[1] - alt[0])
            if region in uncertain and ref[0] == ref[1] == alt[0] == alt[1] and ref[0] > 0:
                equal.append(region)
        delta, _ = _tree_bounds(tree, differences)
        ref_range, _ = _tree_bounds(tree, before)
        alt_range, _ = _tree_bounds(tree, after)
        metrics[field] = dict(reference=_export_range(ref_range), candidate=_export_range(alt_range),
            difference=_export_range(delta), exact_equal_nonzero_unknown_visit_regions=equal,
            region_differences=differences, all_common_visits_nonincrease=delta.low >= 0,
            all_common_visits_strict_improvement=delta.low > 0,
            finite_difference_while_absolute_upper_unbounded=(math.isfinite(delta.high) and math.isfinite(delta.low)
                and ref_range.high == math.inf and alt_range.high == math.inf and bool(equal)))
    nonincrease = bool(metrics) and all(term["all_common_visits_nonincrease"] for term in metrics.values())
    return dict(metrics=metrics, all_component_nonincreasing=nonincrease,
        strictly_smaller_component_all_paths=nonincrease and any(term["all_common_visits_strict_improvement"] for term in metrics.values()),
        control_sha256=certificate["control_sha256"], profile_sha256=reference["profile_sha256"],
        resource_overlap_or_latency_hiding_proved=False, whole_kernel_comparability_claimed=False,
        branch_probabilities_used=False)


def collect_visit_pairs(source, rows, baseline, options, grid, native, load_scored, *,
                        source_sha256, include_resources=True):
    """Unified-policy provider of comparable source execution facts.

    The caller binds the verified source identity and supplies the frozen
    scored loader. Only a pool with an execution gap is inspected. Each arm
    has one visit proof and at most one regional resource projection, and is
    never sent through an existing independent admission function.
    """
    contributions = []
    receipt = dict(schema=SCHEMA, status="not_matched", arms=[], branch_probabilities_used=False)
    failures = (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError, RecursionError, OSError)
    try:
        members = frozen_members(baseline, rows)
        if options.arch != "gfx936" or not any(_unresolved_execution(row) for row in members):
            return contributions, receipt | dict(reason="no unresolved gfx936 execution in the verified pool")
        if source is None or not source.verify() or load_scored is None:
            raise ValueError("missing verified source or scored projection loader")
        execution = options.layout_execution_context
        if tuple(json.loads(execution)["grid"]) != tuple(grid) or len(grid) != 3 or any(
                type(extent) is not int or extent <= 0 for extent in grid):
            raise ValueError("source visits are outside the frozen launch")
        guard_receipts = {}
        def factory(module, graph, scope, function, context):
            observed = _guard_scope(module, graph, scope, function, context)
            guard_receipts[digest(module.str_nodebug())] = observed.guard_extension_receipt
            return observed
        source_contract = visits.observe_source_visits(source, native, execution, source_sha256=source_sha256,
                                                       scope_factory=factory)
        unknown = _unknown_controls(source_contract["scope"])
        if not unknown:
            return contributions, receipt | dict(reason="no runtime controls in the verified source tree")
        receipt.update(source_sha256=source_sha256, context_sha256=digest(execution), source_tree=source_contract["source_tree"],
                       unknown_source_controls=sorted(unknown), source_guard=guard_receipts[digest(source.str_nodebug())])
        def bind(row):
            module = load_scored(row)
            if (module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != row["num_warps"] or
                    digest(module.str_nodebug()) != row["input_sha256"]):
                raise ValueError("paired visit proof differs from frozen scored TTGIR")
            key = candidate_key(row)
            mapping = visits.map_normal_visits(source_contract, module, native, execution, source_sha256=source_sha256,
                                              arm_id=f"W{key[0]}/t{key[1]}", scope_factory=factory)
            _require_complete_common(mapping, unknown)
            if (mapping["normal_sha256"] != row["input_sha256"] or digest(module.str_nodebug()) != row["input_sha256"]):
                raise ValueError("paired visit mapping changed the frozen scored layout")
            return module, mapping

        reference, reference_mapping = bind(baseline)
    except failures as error:
        return contributions, receipt | dict(status="unavailable", reason=str(error))

    reference_key = candidate_key(baseline)
    def visit_fact(row, mapping, certificate):
        key = candidate_key(row)
        return Contribution(key=key, kind="fact", scope="paired-control:source-visits",
            coverage=tuple(mapping["priced_region_ids"]), facts=dict(source_sha256=source_sha256,
                input_sha256=row["input_sha256"], context_sha256=digest(execution), reference_key=reference_key,
                source_tree=source_contract["source_tree"], region_map=mapping["region_map"],
                shared_controls=mapping["shared_controls"], paired_control_sha256=certificate,
                guard_extension=guard_receipts[row["input_sha256"]], runtime_tensor_contents_used=False,
                branch_probabilities_used=False), limitations=("same defined logical program and launch",
                    "common per-source visit identity, runtime branch outcomes remain unknown",
                    "private controls cannot cancel"))
    contributions.append(visit_fact(baseline, reference_mapping, None))
    ref_receipt = dict(key=reference_key, mapping=reference_mapping, guard=guard_receipts[baseline["input_sha256"]])
    receipt["arms"].append(ref_receipt)
    resource_reference = None
    if include_resources:
        try:
            profile = options.layout_analytic_resource_fallback_profile
            validate_resource_fallback_profile(profile)
            resource_reference = _resource_arm(baseline, reference, reference_mapping, options, grid, native, profile)
            ref_receipt["resources"] = resource_reference
            contributions.append(Contribution(key=reference_key, kind="fact", scope="paired-control:resource-quantities",
                coverage=tuple(reference_mapping["priced_region_ids"]), facts=dict(
                    source_sha256=source_sha256, input_sha256=baseline["input_sha256"],
                    profile_sha256=resource_reference["profile_sha256"], context_sha256=digest(execution),
                    resource_quantities_per_source_visit=resource_reference["metrics"],
                    runtime_tensor_contents_used=False, whole_kernel_comparability_claimed=False),
                limitations=("projected native physical resource quantities conditioned on source visits",
                             "VMEM requests retain their physical range", "no elapsed kernel time")))
        except failures as error:
            ref_receipt["resources_unavailable"] = str(error)
    for row in members:
        key = candidate_key(row)
        if key == reference_key:
            continue
        arm_receipt = dict(key=key)
        receipt["arms"].append(arm_receipt)
        try:
            candidate, mapping = bind(row)
            certificate = visits.pair_visit_mappings(reference_mapping, mapping)
            arm_receipt.update(mapping=mapping, certificate=certificate, guard=guard_receipts[row["input_sha256"]])
            contributions.append(visit_fact(row, mapping, certificate["control_sha256"]))
            if resource_reference is not None:
                try:
                    resources = _resource_arm(row, candidate, mapping, options, grid, native, profile)
                    differences = resource_differences(certificate, resource_reference, resources)
                    arm_receipt.update(resources=resources, difference=differences)
                    contributions.append(Contribution(key=key, kind="fact", scope="paired-control:resource-differences",
                        coverage=tuple(certificate["priced_region_ids"]), facts=dict(differences,
                            reference_key=reference_key, reference_input_sha256=baseline["input_sha256"],
                            candidate_input_sha256=row["input_sha256"], source_sha256=source_sha256),
                        limitations=("per-source-visit projected physical resource quantities",
                                     "VMEM request intervals retain unresolved dynamic correlation",
                                     "resource work deltas do not establish elapsed kernel time or admission")))
                except failures as error:
                    arm_receipt["resources_unavailable"] = str(error)
        except failures as error:
            arm_receipt["unavailable"] = str(error)
    receipt["status"] = "partial" if any("unavailable" in arm or "resources_unavailable" in arm for arm in receipt["arms"]) else "collected"
    return contributions, receipt

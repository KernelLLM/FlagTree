"""Static memory obligations and explicitly requested diagnostic range proofs."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..core.contributions import Contribution
from ..core.identity import candidate_key, digest
from ..core.profiles import STAGE
from .execution_facts import frozen_members
from .memory.full_packet_resources import full_buffer_packet_resource_fact


_FAILURES = (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError)
_FULL_WAVE = (1 << 64) - 1
_ALIGNMENT_FAILURE = "base alignment insufficient to determine segment boundaries"


def _power_of_two(value):
    return type(value) is int and value > 0 and (value & (value - 1)) == 0


def regular_phase_basis(geometry, *, lane_bytes, waves, base_alignment_bytes, mask_known, reference_cache):
    """Re-express a native proved dense regular packet plan at nonzero phase.

    The regular order and stripe proof already establishes every address.
    Changing its representation preserves that ordered address relation.
    """
    if (mask_known is not True or reference_cache is not True or geometry.get("lane_pattern") != "full" or
            geometry.get("packet_order") not in ("wave-major", "packet-major", "either")):
        return None
    packets = geometry.get("packets_per_wave")
    stripe = geometry.get("packets_per_stripe", 1)
    origin = geometry.get("first_relative_byte")
    if (not _power_of_two(waves) or not _power_of_two(packets) or waves > 16 or packets > 64 or
            type(stripe) is not int or stripe not in (1, 2, 4) or packets % stripe or
            type(lane_bytes) is not int or lane_bytes not in (1, 2, 4, 8, 16) or
            type(base_alignment_bytes) is not int or base_alignment_bytes < 16 or base_alignment_bytes % 16 or
            type(origin) is not int or origin < 0 or origin % lane_bytes or origin % 16 == 0):
        return None
    order = geometry["packet_order"]
    if order == "either" and waves > 1 and packets // stripe > 1:
        raise ValueError("ambiguous full regular packet order")
    stride = lane_bytes * stripe
    stripe_bytes = 64 * stride

    def packet_start(wave, packet):
        group, intra = divmod(packet, stripe)
        cell = group * waves + wave if order == "packet-major" else wave * (packets // stripe) + group
        return origin + cell * stripe_bytes + intra * lane_bytes

    lane = [stride * (1 << i) for i in range(6)]
    wave = [packet_start(1 << i, 0) - origin for i in range(waves.bit_length() - 1)]
    packet = [packet_start(0, 1 << i) - origin for i in range(packets.bit_length() - 1)]
    if lane_bytes + sum(lane + wave + packet) >= 2**31:
        return None
    return dict(method="proved-regular-nonzero-phase-to-separable-basis", lane_bytes=lane_bytes,
        waves_per_cta=waves, packets=packets, packets_per_stripe=stripe,
        lane_pattern="full", packet_order="address-basis", original_packet_order=order,
        first_relative_byte=origin, address_basis=dict(lane_basis_bytes=lane, wave_basis_bytes=wave,
            packet_basis_bytes=packet, origin_phase_bytes=origin % 16), hardware_transactions_claimed=False)


def verify_regular_phase_batches(access, waves):
    """Cross-check a recovered basis against a full native packet receipt."""
    if (access.get("available") is not True or access.get("memory_path") != "buffer" or
            access.get("segment_bytes") != 16 or any(
            field in access for field in ("buffer_row_activity", "buffer_uniform_translation", "symbolic_anchors",
                                           "buffer_grouped_predicate"))):
        return None
    width = access["element_bytes"] * access["vector_elements"]
    proof = regular_phase_basis(access.get("buffer_batch_geometry", {}), lane_bytes=width, waves=waves,
        base_alignment_bytes=access.get("base_alignment_bytes"), mask_known=access.get("mask_known"),
        reference_cache=access.get("buffer_reference_cache"))
    if proof is None:
        return None

    def displacement(basis, value):
        return sum(delta for bit, delta in enumerate(basis) if value & (1 << bit))

    basis = proof["address_basis"]
    packets = proof["packets"]
    rows = {(b["warp"], b["register_group"]): b for b in access["batches"]}
    if len(rows) != len(access["batches"]) or set(rows) != {(w, p) for w in range(waves) for p in range(packets)}:
        raise ValueError("native physical packet identity mismatch")
    all_offsets, union, touches = set(), set(), 0
    for (w, p), batch in sorted(rows.items()):
        start = proof["first_relative_byte"] + displacement(basis["wave_basis_bytes"], w) + displacement(basis["packet_basis_bytes"], p)
        offsets = {start + displacement(basis["lane_basis_bytes"], lane) for lane in range(64)}
        segments = {s for address in offsets for s in range(address // 16, (address + width - 1) // 16 + 1)}
        if (int(batch["active_lane_mask_hex"], 16) != _FULL_WAVE or
                batch["lane_address_stride_bytes"] != basis["lane_basis_bytes"][0] or
                batch["unique_bytes"] != len(offsets) * width or
                batch["active_element_slots"] != 64 * access["vector_elements"] or
                batch["covered_segments"] != len(segments) or set(batch["relative_segments"]) != segments or
                offsets & all_offsets):
            raise ValueError("recovered basis differs from native physical packet proof")
        all_offsets.update(offsets)
        union.update(segments)
        touches += len(segments)
    if touches != access["batch_segment_count"]:
        raise ValueError("recovered relative segment counts do not reconcile")
    return proof | dict(verified_packet_groups=len(rows), relative_segment_touches=touches,
                        distinct_relative_segments=len(union), repeated_segment_touches=touches - len(union))


def _canonical_store_ownership(access, rows, element_bytes):
    """Validate the native free-variable masks before interpreting store slots."""
    owner = access.get("runtime_store_ownership")
    if (not isinstance(owner, dict) or owner.get("scope") != "canonical-buffer-store-physical-slots-v1"
            or access.get("owner_slot_policy") != "canonical-store-free-variable-masks"
            or owner.get("absolute_price") is not False or access.get("available") is not False
            or access.get("hardware_transactions_claimed") is not False
            or type(element_bytes) is not int or not 0 < element_bytes <= 16
            or access.get("element_bytes") != element_bytes):
        raise ValueError("missing canonical buffer store proof")
    shape = (owner["wave_count"], owner["register_count"], owner["lane_count"])
    masks = (owner["free_wave_bits"], owner["free_register_bits"], owner["free_lane_bits"])
    if (any(type(n) is not int or n < 1 or n & (n - 1) or type(m) is not int or not 0 <= m < n
            for n, m in zip(shape, masks)) or shape[2] != 64 or shape[0] * shape[1] != len(rows)):
        raise ValueError("invalid canonical buffer store shape")
    skipped = 0
    for row in rows:
        wave, reg = row["wave"], row["register"]
        if (type(wave) is not int or type(reg) is not int or not 0 <= wave < shape[0] or
                not 0 <= reg < shape[1] or len(row["predicate_group_by_lane"]) != shape[2]):
            raise ValueError("invalid canonical buffer store owner")
        for lane, group in enumerate(row["predicate_group_by_lane"]):
            if type(group) is not int:
                raise ValueError("invalid store predicate group")
            if wave & masks[0] or reg & masks[1] or lane & masks[2]:
                if group != -2:
                    raise ValueError("duplicate store slot cannot be active")
                skipped += 1
    if type(owner["skipped_replica_slots"]) is not int or owner["skipped_replica_slots"] != skipped:
        raise ValueError("store replica count disagrees with free-variable masks")
    return dict(owner)


def grouped_predicate_bounds(access, *, element_bytes, max_slots=65536):
    """Conservative runtime-group bounds over native predicate identities.

    The native rows use -2 for impossible slots, -1 for always-active slots
    and nonnegative IDs for common predicate values. The sorted multiplicity
    runs give the minimum and maximum element slots for any cardinality k
    of active groups in the unconstrained product domain.
    """
    sharing = access.get("runtime_mask_sharing")
    if sharing is None:
        return None
    groups, rows = access["runtime_predicate_groups"], access["runtime_predicate_lanes"]
    if type(max_slots) is not int or max_slots < 1 or len(rows) * 64 > max_slots or len(groups) > max_slots:
        raise ValueError("runtime predicate fact size budget exceeded")
    if sharing["data_values_used"] is not False:
        raise ValueError("unexpected runtime value sample")
    ids = {group["id"] for group in groups}
    if (any(type(group) is not int for group in ids) or len(ids) != len(groups) or
            ids != set(range(sharing["distinct_predicate_coordinates"]))):
        raise ValueError("invalid predicate group identity inventory")
    multiplicity, wave_owners = Counter(), defaultdict(set)
    inactive = always = possible = always_rows = possible_rows = 0
    seen_rows = set()
    offset_complete = True
    fixed_sets, possible_sets = [], []
    for physical in rows:
        key = physical["wave"], physical["register"]
        predicates = physical["predicate_group_by_lane"]
        if key in seen_rows or len(predicates) != 64:
            raise ValueError("duplicate or invalid physical register-wave group")
        seen_rows.add(key)
        offsets = physical.get("byte_offset_by_lane")
        has_offsets = offsets is not None and len(offsets) == 64
        offset_complete &= has_offsets
        fixed, potential = [], []
        active_count = possible_count = 0
        for lane, group in enumerate(predicates):
            if group == -2:
                inactive += 1
                continue
            possible += 1
            possible_count += 1
            if group == -1:
                always += 1
                active_count += 1
            elif group in ids:
                multiplicity[group] += 1
                wave_owners[group].add(physical["wave"])
            else:
                raise ValueError("unbound runtime predicate group")
            if has_offsets:
                offset = offsets[lane]
                if type(offset) is not int or offset < 0:
                    offset_complete = False
                else:
                    potential.append(offset)
                    if group == -1:
                        fixed.append(offset)
        always_rows += bool(active_count)
        possible_rows += bool(possible_count)
        fixed_sets.append(fixed)
        possible_sets.append(potential)
    histogram = Counter(multiplicity.values())
    wave_histogram = Counter((slots, len(wave_owners[group])) for group, slots in multiplicity.items())
    expected = Counter({(row["physical_slots_per_predicate"], row["waves_per_predicate"]): row["predicate_coordinates"]
                        for row in sharing["multiplicity"]})
    if (len(expected) != len(sharing["multiplicity"]) or wave_histogram != expected or
            set(multiplicity) != ids or inactive != sharing["statically_inactive_slots"] or
            always != sharing["statically_active_slots"] or sum(multiplicity.values()) != sharing["data_dependent_slots"] or
            possible != always + sum(multiplicity.values())):
        raise ValueError("predicate lane groups contradict native slot and wave multiplicities")
    result = dict(scope="one physical scalar register-wave scene", known_active_slots=always,
        possible_active_slots=possible, known_inactive_slots=inactive, physical_register_groups=len(rows),
        distinct_runtime_predicate_groups=len(groups), group_slot_histogram=sorted(histogram.items()),
        group_slot_wave_histogram=[dict(slots=k[0], waves=k[1], groups=v) for k, v in sorted(wave_histogram.items())],
        minimum_slots_for_k_groups=dict(base=always, multiplicity_runs=sorted(histogram.items())),
        maximum_slots_for_k_groups=dict(base=always, multiplicity_runs=sorted(histogram.items(), reverse=True)),
        scalar_nonempty_register_wave_groups=[always_rows, possible_rows], static_relative_offsets_complete=offset_complete,
        predicate_identity_sha256=digest(json.dumps(groups, sort_keys=True, separators=(",", ":"))),
        lane_group_sha256=digest(json.dumps(rows, sort_keys=True, separators=(",", ":"))),
        runtime_tensor_contents_used=False, branch_probabilities_used=False,
        hardware_transactions_claimed=False, actual_vector_issue_packets_claimed=False)
    if "runtime_store_ownership" in access:
        result["store_ownership"] = _canonical_store_ownership(access, rows, element_bytes)
        result["shared_predicate_across_layouts_proved"] = False
        result["address_conflicts_or_descriptor_range_proved"] = False
    if type(element_bytes) is int and 0 < element_bytes <= 16:
        result["logical_element_slot_payload_bytes"] = [always * element_bytes, possible * element_bytes]
        if offset_complete:
            alignment = access.get("base_alignment_bytes", 1)
            phases = range(0, 16, math.gcd(alignment, 16)) if type(alignment) is int and alignment > 0 else range(16)

            def segments(addresses, phase):
                return len({s for a in addresses for s in range((a + phase) // 16, (a + phase + element_bytes - 1) // 16 + 1)})

            bounds = [(sum(segments(a, p) for a in fixed_sets), sum(segments(a, p) for a in possible_sets)) for p in phases]
            result["relative_segment_touches_per_scalar_register_wave"] = [min(n for n, _ in bounds), max(n for _, n in bounds)]
            result["base_segment_phase_domain"] = list(phases)
        else:
            result["relative_segment_touches_per_scalar_register_wave"] = [always_rows, possible * ((element_bytes + 30) // 16)]
            result["address_conflicts_or_descriptor_range_proved"] = False
    return result


def byte_access_phase_counts(access, *, max_byte_positions=65536):
    """Exact segment-touch counts for each common possible base phase."""
    if (access.get("available") is not True or access.get("mask_known") is not True or
            access.get("segment_bytes") != 1 or access.get("memory_path") != "buffer" or any(
                key in access for key in ("symbolic_anchors", "buffer_uniform_translation", "buffer_row_activity", "buffer_grouped_predicate"))):
        raise ValueError("byte geometry is not an exact static buffer invocation")
    batches = access["batches"]
    if (len(batches) != access["access_batches"] or
            len({(row["warp"], row["register_group"]) for row in batches}) != len(batches)):
        raise ValueError("missing physical byte packet identity")
    if sum(len(row["relative_segments"]) for row in batches) > max_byte_positions:
        raise ValueError("relative byte proof size budget exceeded")
    byte_sets = []
    for batch in batches:
        relative = batch["relative_segments"]
        if (any(type(pos) is not int or pos < 0 for pos in relative) or len(relative) != len(set(relative)) or
                len(relative) != batch["unique_bytes"] or len(relative) != batch["covered_segments"]):
            raise ValueError("relative byte packet did not reconcile")
        byte_sets.append(relative)
    if sum(map(len, byte_sets)) != access["batch_bytes"] or sum(map(len, byte_sets)) != access["batch_segment_count"]:
        raise ValueError("relative byte inventory did not reconcile")
    alignment = access.get("base_alignment_bytes")
    if type(alignment) is not int or alignment <= 0:
        raise ValueError("unavailable relative byte base alignment")
    phases = list(range(0, 16, math.gcd(16, alignment)))
    touches, unique = [], []
    for phase in phases:
        packets = [{(offset + phase) // 16 for offset in byte_set} for byte_set in byte_sets]
        touches.append(sum(map(len, packets)))
        unique.append(len(set().union(*packets)))
    return dict(phase_domain=phases, packet_segment_touches_by_phase=touches,
        per_invocation_distinct_segments_by_phase=unique, physical_wave_packet_groups=len(batches),
        active_element_slots=access["active_element_slots"], relative_byte_sets_sha256=digest(json.dumps(byte_sets, separators=(",", ":"))),
        hardware_transactions_claimed=False)


def compare_base_phase_ranges(reference, candidate):
    """Use the same unknown base residue in both arms of each source pointer."""
    for field in ("source_sha256", "context_sha256", "grid", "pointer_roots"):
        if reference[field] != candidate[field]:
            raise ValueError("different bound source root or CTA roster")
    if (reference.get("complete") is not True or candidate.get("complete") is not True or
            not reference["pointer_roots"] or set(reference["per_root"]) != set(reference["pointer_roots"]) or
            set(candidate["per_root"]) != set(reference["pointer_roots"])):
        raise ValueError("incomplete all-CTA common base phase proof")
    by_root = {}
    for root, before in reference["per_root"].items():
        after = candidate["per_root"][root]
        phases = before["phase_domain"]
        if (phases != after["phase_domain"] or not phases or sorted(set(phases)) != phases or
                any(type(phase) is not int or not 0 <= phase < 16 for phase in phases)):
            raise ValueError("different common base phase domain")
        for field in ("packet_segment_touches_by_phase", "per_invocation_distinct_segments_by_phase"):
            if any(len(arm[field]) != len(phases) or any(type(value) is not int or value < 0 for value in arm[field])
                   for arm in (before, after)):
                raise ValueError("invalid paired phase inventory")
        delta = {field: [x - y for x, y in zip(before[field], after[field], strict=True)] for field in
                 ("packet_segment_touches_by_phase", "per_invocation_distinct_segments_by_phase")}
        if any(len(values) != len(phases) or any(type(value) is not int for value in values) for values in delta.values()):
            raise ValueError("invalid paired phase inventory")
        by_root[root] = dict(phase_domain=phases, phase_delta=delta,
            phase_bounds={field: [min(values), max(values)] for field, values in delta.items()},
            physical_wave_packet_groups_delta=before["physical_wave_packet_groups"] - after["physical_wave_packet_groups"],
            active_element_slots_delta=before["active_element_slots"] - after["active_element_slots"])
    aggregate = {field: [sum(row["phase_bounds"][field][0] for row in by_root.values()),
                         sum(row["phase_bounds"][field][1] for row in by_root.values())]
                 for field in ("packet_segment_touches_by_phase", "per_invocation_distinct_segments_by_phase")}
    return dict(per_root=by_root, aggregate_phase_bounds=aggregate,
        physical_wave_packet_group_delta=sum(row["physical_wave_packet_groups_delta"] for row in by_root.values()),
        base_phase_values_used=False, hardware_transactions_claimed=False, whole_kernel_time_claimed=False)


def _scene(grid, cta):
    if (len(grid) != 3 or any(type(extent) is not int or extent <= 0 for extent in grid) or
            type(cta) is not int or not 0 <= cta < math.prod(grid)):
        raise ValueError("unbound CTA identity")
    x, y, _ = grid
    return json.dumps(dict(schema="early-layout-scenario-v1", program_id=[cta % x, cta // x % y, cta // (x * y)],
                           loop_iterations=[], report_wave_stride=True))


def _graph(native, module, context, grid, cta, segment_bytes):
    payload = native.analyze_early_layout(module, context, STAGE, 1048576, segment_bytes, 16, _scene(grid, cta))
    if len(payload) > 128 * 1024 * 1024:
        raise ValueError("diagnostic native graph size budget exceeded")
    graph = json.loads(payload)
    if graph.get("available") is not True:
        raise ValueError(graph.get("failure") or "native diagnostic memory geometry unavailable")
    return graph


def _typed_element_bytes(graph, node):
    values = {row["id"]: row for row in graph["values"]}
    if not node["outputs"]:
        return None
    ty = values[node["outputs"][0]]["type"]
    match = re.match(r"(?:tensor<(?:\d+x)+)?(?:bf(16)|f(16|32|64)|i(8|16|32|64))(?=[,>]|$)", ty)
    return int(next(value for value in match.groups() if value)) // 8 if match else None


def inspect_runtime_predicate_group(native, module, row, context, grid, operation, cta, *, max_slots=65536):
    """Explicit offline expert diagnostic, never a legacy price proposal."""
    identity = digest(module.str_nodebug())
    if not module.verify() or identity != row["input_sha256"] or module.get_int_attr("ttg.num-warps") != row["num_warps"]:
        raise ValueError("runtime predicate inspection differs from the frozen scored TTGIR")
    graph = _graph(native, module, context, grid, cta, 16)
    nodes = {node["id"]: node for node in graph["nodes"]}
    node = nodes[operation]
    if node["operation"] not in {"tt.load", "hcug.buffer_load", "hcug.buffer_store"}:
        raise ValueError("runtime predicate groups require a load or canonical buffer store")
    parent = node.get("parent")
    while parent is not None:
        op = nodes[parent]
        if op["operation"] in {"scf.for", "scf.while"}:
            raise ValueError("unbound failed loop iteration in runtime predicate proof")
        parent = op.get("parent")
    access, = [access for access in graph["memory_accesses"] if access["operation"] == operation]
    if ("runtime_store_ownership" in access) != (node["operation"] == "hcug.buffer_store"):
        raise ValueError("runtime predicate evidence does not match the access kind")
    proof = grouped_predicate_bounds(access, element_bytes=access.get("element_bytes", _typed_element_bytes(graph, node)),
                                     max_slots=max_slots)
    if proof is None or digest(module.str_nodebug()) != identity:
        raise ValueError("native runtime group evidence unavailable or input changed")
    return proof | dict(input_sha256=identity, context_sha256=digest(context), scene=json.loads(_scene(grid, cta)), operation=operation)


def _relative_byte_copy(module, graph):
    """Diagnostic clone: only add absent, tautological one-byte alignment."""
    from triton._C.libtriton import ir

    nodes = {node["id"]: node for node in graph["nodes"]}
    function, = [node for node in graph["nodes"] if node["operation"] == "tt.func"]
    entry, = [block for block in graph["blocks"] if block["parent_operation"] == function["id"]]
    arg_ids = entry["arguments"]
    values = {value["id"]: value for value in graph["values"]}
    missing, roots = set(), set()
    for access in graph["memory_accesses"]:
        node = nodes[access["operation"]]
        if node["operation"] != "hcug.buffer_load":
            continue
        if len(node["inputs"]) == 0 or node["inputs"][0] not in arg_ids:
            raise ValueError("base-phase sweep requires a direct buffer load argument root")
        pointer = node["inputs"][0]
        if not values[pointer]["type"].startswith("!tt.ptr<"):
            raise ValueError("non-pointer buffer root")
        root = arg_ids.index(pointer)
        if access.get("reason") == _ALIGNMENT_FAILURE:
            missing.add(root)
            roots.add(root)
        elif access.get("available") is True and 0 < access.get("base_alignment_bytes", 0) < 16:
            roots.add(root)
    if not roots:
        raise ValueError("no unknown base segment phase in the direct load roster")
    original = module.str_nodebug()
    if not missing:
        return module, roots, ()
    with TemporaryDirectory(prefix="hcu-relative-byte-obligation-") as directory:
        path = Path(directory) / "phase.ttgir"
        path.write_text(original)
        clone = ir.parse_mlir_module(str(path), module.context)
        clone.context = module.context
    fn = clone.get_function(clone.get_entry_func_name())
    expected = original
    for arg in sorted(missing):
        pattern = re.compile(rf"%arg{arg}: !tt\.ptr<[^>]+>(?: \{{([^}}]*)\}})?")
        header, = [line for line in expected.splitlines() if "tt.func " in line]
        match = pattern.search(header)
        if match is None or "tt.divisibility" in (match[1] or ""):
            raise ValueError("unknown alignment was not a plain absent entry attribute")
        previous = match[0]
        after = (previous.replace(" {", " {tt.divisibility = 1 : i32, ", 1) if match[1]
                 else previous + " {tt.divisibility = 1 : i32}")
        if expected.count(previous) != 1:
            raise ValueError("ambiguous direct argument identity")
        expected = expected.replace(previous, after, 1)
        fn.set_arg_attr(arg, "tt.divisibility", 1)
    if not clone.verify() or clone.str_nodebug() != expected or module.str_nodebug() != original:
        raise ValueError("relative byte diagnostic copy changed nonalignment IR")
    return clone, roots, tuple(sorted(missing))


def inspect_base_phase_arm(native, module, row, context, grid, *, source_sha256, max_ctas=80, max_byte_positions=65536):
    """Diagnostic complete-grid direct-load proof with one shared phase per root.

    No base phase value is selected. The grid cap prevents an unbudgeted
    duplicate whole-grid native analysis during normal layout scoring.
    """
    identity = digest(module.str_nodebug())
    if (not module.verify() or identity != row["input_sha256"] or module.get_int_attr("ttg.num-warps") != row["num_warps"] or
            not isinstance(source_sha256, str) or re.fullmatch(r"[0-9a-f]{64}", source_sha256) is None or
            len(grid) != 3 or any(type(extent) is not int or extent <= 0 for extent in grid) or
            type(max_ctas) is not int or tuple(json.loads(context)["grid"]) != tuple(grid) or
            not 0 < math.prod(grid) <= max_ctas):
        raise ValueError("base phase proof outside bound layout, source or CTA budget")
    initial = _graph(native, module, context, grid, 0, 1)
    clone, roots, inserted = _relative_byte_copy(module, initial)
    aggregate = {}
    expected_operations = None
    evidence = []
    for cta in range(math.prod(grid)):
        graph = _graph(native, clone, context, grid, cta, 1)
        nodes = {node["id"]: node for node in graph["nodes"]}
        if any(node["operation"] in {"scf.for", "scf.while", "scf.if", "cf.cond_br", "cf.br"} for node in nodes.values()):
            raise ValueError("unknown execution visits outside the straight-line base phase proof")
        function, = [node for node in nodes.values() if node["operation"] == "tt.func"]
        entry, = [block for block in graph["blocks"] if block["parent_operation"] == function["id"]]
        operations = {node["id"] for node in nodes.values() if node["operation"] == "hcug.buffer_load" and
                      node["inputs"] and node["inputs"][0] in {entry["arguments"][root] for root in roots}}
        if expected_operations is None:
            expected_operations = operations
        if not operations or operations != expected_operations:
            raise ValueError("bound direct load operation roster changed")
        seen = set()
        for access in graph["memory_accesses"]:
            if access["operation"] not in operations:
                continue
            root = access.get("pointer_argument")
            if root not in roots or access["operation"] in seen:
                raise ValueError("wrong or duplicate source-root load receipt")
            seen.add(access["operation"])
            proof = byte_access_phase_counts(access, max_byte_positions=max_byte_positions)
            phases = proof["phase_domain"]
            item = aggregate.setdefault(root, dict(phase_domain=phases, packet_segment_touches_by_phase=[0] * len(phases),
                per_invocation_distinct_segments_by_phase=[0] * len(phases), physical_wave_packet_groups=0, active_element_slots=0))
            if item["phase_domain"] != phases:
                raise ValueError("one source pointer has inconsistent base phase domains")
            for field in ("packet_segment_touches_by_phase", "per_invocation_distinct_segments_by_phase"):
                item[field] = [a + b for a, b in zip(item[field], proof[field], strict=True)]
            for field in ("physical_wave_packet_groups", "active_element_slots"):
                item[field] += proof[field]
            evidence.append(dict(cta=cta, operation=access["operation"], pointer_argument=root, proof=proof))
        if seen != operations:
            raise ValueError("incomplete direct-root all-CTA memory inventory")
    if set(aggregate) != roots or digest(module.str_nodebug()) != identity:
        raise ValueError("base phase proof omitted roots or changed the frozen layout")
    return dict(complete=True, source_sha256=source_sha256, input_sha256=identity, context_sha256=digest(context),
        grid=list(grid), pointer_roots=sorted(roots), relative_byte_copy_sha256=digest(clone.str_nodebug()),
        tautological_alignment_arguments=list(inserted), per_root=aggregate, receipts=evidence,
        base_phase_values_used=False, hardware_transactions_claimed=False)


def _cases(row, native_receipts):
    supplied = (native_receipts or {}).get(candidate_key(row))
    if supplied is not None:
        cases = [supplied] if isinstance(supplied, dict) else supplied
    else:
        cases = row.get("scenarios") or [row]
    if not isinstance(cases, (tuple, list)):
        raise ValueError("invalid candidate memory receipt roster")
    return cases


def _compact_dense_basis(detail, access, operation, cta, waves):
    if not detail or access.get("geometry_available") is not True or not all(
            access.get(field) == "static-or-abi" for field in ("pointer_dependency", "offset_dependency", "predicate_dependency")):
        return None
    geometry = detail["batch_geometry"]
    if (detail["operation"] != operation or detail["cta"] != cta or detail["waves_per_cta"] != waves or
            geometry.get("first_relative_byte") != access.get("first_relative_byte") or
            geometry.get("packets_per_wave") != access.get("packets_per_wave") or
            geometry.get("lane_pattern") != access.get("lane_pattern") or
            detail["base_alignment_bytes"] != access.get("base_alignment_bytes") or
            detail["mask_known"] != access.get("mask_known") or detail.get("semantic") != access.get("semantic")):
        raise ValueError("native dense packet proof changed scoped access identity")
    basis = regular_phase_basis(geometry, lane_bytes=detail["lane_bytes"], waves=waves,
        base_alignment_bytes=detail["base_alignment_bytes"], mask_known=detail["mask_known"], reference_cache=detail["reference_cache"])
    if basis is not None:
        batches = waves * basis["packets"]
        lane_bytes, element_bytes = basis["lane_bytes"], access["element_bytes"]
        if (access.get("segment_bytes") != 16 or access.get("repeated_within_batch") is not False or
                type(element_bytes) is not int or not 0 < element_bytes <= lane_bytes or lane_bytes % element_bytes or
                batches != access.get("access_batches") or batches * 64 * lane_bytes != access.get("batch_bytes") or
                batches * 64 * (lane_bytes // element_bytes) != access.get("active_element_slots")):
            raise ValueError("native regular packet work did not reconcile")
    return basis


def collect_memory_obligations(rows, baseline, report, options, grid, native=None, load_scored=None, *,
        native_receipts=None, diagnose_runtime_masks=False, diagnose_base_phases=False, source_sha256=None,
        diagnostic_budget=4):
    """Retain per-candidate memory facts; optional native diagnostics are budgeted.

    Normal calls consume existing score receipts only. A caller may supply
    raw native receipts to expose buffer batch order/stripe for the dense
    phase representation. Runtime groups and whole-grid base-phase sweeps
    are opt-in analyses requiring a verified scored loader.
    """
    items, diagnostics = [], dict(status="not_matched", arms=[], diagnostic_requests=0)
    if getattr(options, "arch", None) != "gfx936":
        return items, diagnostics | dict(reason="outside gfx936 scope")
    try:
        members = frozen_members(baseline, rows)
        context = options.layout_execution_context
        if tuple(json.loads(context)["grid"]) != tuple(grid) or len(grid) != 3 or any(type(x) is not int or x <= 0 for x in grid):
            raise ValueError("memory obligations outside the bound launch")
        if type(diagnostic_budget) is not int or not 0 <= diagnostic_budget <= 64:
            raise ValueError("invalid memory obligation diagnostic budget")
    except _FAILURES as error:
        return items, diagnostics | dict(status="unavailable", reason=str(error))

    phase_arms, phase_errors, mask_cache = {}, {}, {}
    def add(row, scope, facts, coverage, limitations):
        items.append(Contribution(key=candidate_key(row), kind="fact", scope=scope, facts=dict(facts,
            input_sha256=row["input_sha256"], context_sha256=digest(context)), coverage=coverage, limitations=limitations))

    def spend_diagnostic():
        if load_scored is None or native is None or diagnostics["diagnostic_requests"] >= diagnostic_budget:
            raise ValueError("native memory-obligation diagnostic budget or loader unavailable")
        diagnostics["diagnostic_requests"] += 1

    for row in members:
        key = candidate_key(row)
        arm = dict(key=key, cases=[])
        diagnostics["arms"].append(arm)
        try:
            scenarios = _cases(row, native_receipts)
        except _FAILURES as error:
            arm["unavailable"] = str(error)
            continue
        for ordinal, scenario in enumerate(scenarios):
            try:
                raw = scenario.get("raw") or scenario
                receipt = raw.get("service_receipt") or {}
                gap = raw.get("service_gap") or (receipt.get("gap") or {}).get("evidence") or {}
                if gap.get("domain") != "memory":
                    continue
            except _FAILURES as error:
                arm["cases"].append(dict(scenario=ordinal, unavailable=str(error)))
                continue
            case = dict(scenario=ordinal)
            arm["cases"].append(case)
            try:
                for identity in (raw, receipt):
                    if identity.get("input_sha256", row["input_sha256"]) != row["input_sha256"] or identity.get(
                            "context_sha256", identity.get("execution_context_sha256", digest(context))) != digest(context):
                        raise ValueError("memory failure receipt identity differs from frozen layout")
                if (gap.get("duration_available") is not False or raw.get("score_available") is True or
                        receipt.get("status") == "scheduled"):
                    raise ValueError("expected incomplete native memory receipt")
                operation, cta = gap["operation"], gap["cta"]
                access, = [entry for entry in gap["accesses"] if entry["operation"] == operation]
                if access.get("hardware_transactions_claimed") is not False:
                    raise ValueError("invalid hardware transaction assertion")
                coverage = (f"scored-memory-op-{operation}",)
                scope = f"memory-obligation:scenario-{ordinal}:cta-{cta}:op-{operation}"
                _scene(grid, cta)
                facts = dict(native_access=access, cta=cta, scene=gap.get("scene"),
                             profile_sha256=receipt.get("profile_sha256") or scenario.get("profile_sha256") or
                             raw.get("profile_payload_sha256"), native_gap_duration_available=False)
                detail = raw.get("buffer_concurrency_failure") or receipt.get("buffer_concurrency_failure") or {}
                try:
                    basis = _compact_dense_basis(detail, access, operation, cta, key[0])
                    if basis is not None:
                        facts["dense_phase_basis"] = basis
                except _FAILURES as error:
                    case["dense_basis_unavailable"] = str(error)
                if access.get("path") == "buffer":
                    try:
                        resources = full_buffer_packet_resource_fact(detail, access, operation, cta, key[0])
                        if resources is not None:
                            facts["full_packet_resources"] = resources
                        else:
                            case["full_packet_resources_unavailable"] = "requires bounded full distinct Buffer packet geometry"
                    except _FAILURES as error:
                        case["full_packet_resources_error"] = str(error)
                add(row, scope, facts, coverage, ("proved per-inspected-CTA memory obligation", "no service price or elapsed time"))
                case.update(status="collected", facts=facts)
                reason = raw.get("failure") or scenario.get("failure") or (receipt.get("gap") or {}).get("detail") or access.get("reason") or ""
                if diagnose_runtime_masks and "runtime/data-dependent mask is unknown" in reason:
                    cache_key = (key, operation, cta)
                    if cache_key not in mask_cache:
                        try:
                            spend_diagnostic()
                            mask_cache[cache_key] = inspect_runtime_predicate_group(native, load_scored(row), row, context, grid, operation, cta)
                        except _FAILURES as error:
                            mask_cache[cache_key] = str(error)
                    groups = mask_cache[cache_key]
                    if isinstance(groups, str):
                        raise ValueError(groups)
                    case["runtime_group_diagnostic"] = groups
                    add(row, scope + ":predicate-groups", groups, coverage, ("unknown runtime predicates share native logical identities",
                        "groups do not establish mask probabilities or vector instruction counts"))
                if diagnose_base_phases and _ALIGNMENT_FAILURE in reason and key not in phase_arms:
                    if key in phase_errors:
                        raise ValueError(phase_errors[key])
                    try:
                        spend_diagnostic()
                        phase = inspect_base_phase_arm(native, load_scored(row), row, context, grid, source_sha256=source_sha256)
                    except _FAILURES as error:
                        phase_errors[key] = str(error)
                        raise
                    phase_arms[key] = phase
                    arm["base_phase_diagnostic"] = phase
                    add(row, "memory-obligation:all-CTA-base-phase", {k: v for k, v in phase.items() if k != "receipts"},
                        ("direct-load-base-phase",), ("one common unknown base residue per argument", "relative segment touches are not hardware transactions"))
            except _FAILURES as error:
                case["unavailable"] = str(error)
    reference_key = candidate_key(baseline)
    for key, phase in phase_arms.items():
        if key == reference_key or reference_key not in phase_arms:
            continue
        arm = next(arm for arm in diagnostics["arms"] if arm["key"] == key)
        try:
            difference = compare_base_phase_ranges(phase_arms[reference_key], phase)
            arm["base_phase_difference"] = difference
            row = next(row for row in members if candidate_key(row) == key)
            add(row, "memory-obligation:common-base-phase-difference", dict(difference, reference_key=reference_key),
                ("direct-load-base-phase",), ("same source pointer base phase on both layouts", "resource difference only"))
        except _FAILURES as error:
            arm["base_phase_difference_unavailable"] = str(error)
    if any("full_packet_resources" in item.facts for item in items):
        diagnostics["full_packet_resource_difference"] = dict(
            available=False, reason="same source access visit identity is not bound")
    failed = any("unavailable" in arm or "base_phase_difference_unavailable" in arm or any(
        "unavailable" in case or "dense_basis_unavailable" in case or
        "full_packet_resources_error" in case for case in arm["cases"]) for arm in diagnostics["arms"])
    if items:
        diagnostics["status"] = "partial" if failed else "collected"
    elif failed:
        diagnostics["status"] = "unavailable"
    return items, diagnostics

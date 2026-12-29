"""Bound wave request sectors with unbound, fully active ordinary TTGIR geometry."""

from hashlib import sha256
import json

from .source_visits import _STAGE


def _fully_addressed(geometry, access, wave_size, *, scalar):
    segment = access["segment_bytes"]
    batches = geometry.get("batches", ())
    translation = geometry.get("buffer_uniform_translation")
    return (geometry.get("available") is True and geometry.get("geometry_only") is True
            and geometry.get("executed_in_scenario") is True and geometry.get("mask_known") is True
            and geometry.get("hardware_transactions_claimed") is False
            and geometry.get("loop_multiplicity_applied") is False
            and type(geometry.get("pointer_argument")) is int
            and geometry.get("owner_slot_policy") == "all-owner-slots"
            and geometry.get("segment_bytes") == segment
            and geometry.get("base_alignment_bytes", 0) >= segment
            and geometry["base_alignment_bytes"] % segment == 0
            and not geometry.get("symbolic_anchors")
            and (not translation or (translation.get("alignment_bytes", 0) >= segment
                                     and translation["alignment_bytes"] % segment == 0
                                     and translation.get("descriptor_range_conditioned") is False))
            and bool(batches)
            and all(b.get("active_lanes") == wave_size and isinstance(b.get("relative_segments"), list)
                    and len(b["relative_segments"]) == len(set(b["relative_segments"])) == b["covered_segments"]
                    for b in batches)
            and (not scalar or (geometry.get("vector_elements") == 1
                                and len(batches) == access["maximum_wave_issue_slots"]
                                and geometry.get("active_element_slots") == access["maximum_element_request_slots"])))


def _geometry(normal, native, binding, segment, cap):
    graph = json.loads(native.analyze_early_layout(normal, binding, _STAGE, 1048576, segment, cap, ""))
    if (graph.get("available") is not True or graph.get("passes_executed") != 0
            or graph.get("input_sha256") != sha256(normal.str_nodebug().encode()).hexdigest()
            or graph.get("execution_context_sha256") != sha256(binding.encode()).hexdigest()):
        raise ValueError("unbound ordinary memory geometry")
    return {row["operation"]: row for row in graph.get("memory_accesses", ())}


def tighten_segment_upper(normal, native, binding, per_region_memory, original_accesses, wave_size):
    """Tighten the link-payload endpoint even if vectors split down to elements.

    Nothing here specializes the launch to a CTA, loop iteration, address
    sample, or observed mask. A full scalar packet group is an upper bound
    for any subset of its slots. No coalescing across packets is assumed.
    """
    if not original_accesses:
        return per_region_memory, []
    segments = {row["segment_bytes"] for row in original_accesses}
    if len(segments) != 1:
        return per_region_memory, []
    segment, = segments
    dense = _geometry(normal, native, binding, segment, min(16, segment))
    scalar = {}
    out = {key: dict(row) for key, row in per_region_memory.items()}
    receipts = []
    for row in original_accesses:
        site = row["operation"]
        region = row["control_region"]
        if row["kind"] != "load" or row.get("data_dependent_address") is not False or site not in dense:
            continue
        representative = dense[site]
        if not _fully_addressed(representative, row, wave_size, scalar=False):
            continue
        width = representative["element_bytes"]
        if width not in scalar:
            scalar[width] = _geometry(normal, native, binding, segment, width)
        exact = scalar[width].get(site, {})
        if not _fully_addressed(exact, row, wave_size, scalar=True):
            continue
        native_upper = row["maximum_aligned_segment_requests"]
        independent_upper = sum(batch["covered_segments"] for batch in exact["batches"])
        if not row["charged_payload_bytes"] <= independent_upper * segment < native_upper * segment:
            continue
        packets, charged = out[region]["segment-upper"]
        out[region]["segment-upper"] = packets, charged - (native_upper - independent_upper) * segment
        receipts.append(dict(site=site, region=region, pointer_argument=exact["pointer_argument"],
                             previous_segment_upper=native_upper, scalar_segment_upper=independent_upper,
                             per_wave_batch_segments=[item["covered_segments"] for item in exact["batches"]]))
    return out, receipts

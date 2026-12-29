"""Compact relative segment facts from an already proved full Buffer packet receipt."""

import math


_LANES = 64
_MAX_LANE_SLOTS = 4096
_MAX_PAYLOAD_BYTES = 65536


def _positive_int(value):
    return type(value) is int and value > 0


def _power_of_two(value):
    return _positive_int(value) and value & (value - 1) == 0


def _basis_delta(bits, count):
    if (not isinstance(bits, list) or len(bits) != count.bit_length() - 1 or
            any(type(step) is not int for step in bits)):
        raise ValueError("invalid ordered full Buffer address basis")
    return tuple(sum(step for bit, step in enumerate(bits) if index & (1 << bit))
                 for index in range(count))


def _packet_offsets(geometry, width, waves, packets):
    basis = geometry.get("address_basis")
    if basis is not None:
        if not isinstance(basis, dict):
            raise ValueError("invalid full Buffer address basis")
        origin = basis["first_relative_byte"]
        lane = _basis_delta(basis["lane_basis_bytes"], _LANES)
        wave = _basis_delta(basis["wave_basis_bytes"], waves)
        packet = _basis_delta(basis["packet_basis_bytes"], packets)
        method = "native-address-basis"
        if type(origin) is not int or origin < 0 or origin % width:
            raise ValueError("invalid full Buffer relative origin")
        if "first_relative_byte" in geometry and geometry["first_relative_byte"] != origin:
            raise ValueError("conflicting native Buffer relative origins")
        offsets = [tuple(origin + w + p + l for l in lane) for w in wave for p in packet]
        return offsets, origin, method

    # The existing ordinary dense packet-order proof also determines every
    # VMEM lane interval, including the zero-relative-origin case.
    order = geometry.get("packet_order")
    if order not in ("wave-major", "packet-major", "either"):
        return None
    origin = geometry.get("first_relative_byte")
    stripe = geometry.get("packets_per_stripe", 1)
    if (type(origin) is not int or origin < 0 or origin % width or
            type(stripe) is not int or stripe not in (1, 2, 4) or packets % stripe):
        raise ValueError("invalid full regular Buffer address proof")
    if order == "either" and waves > 1 and packets // stripe > 1:
        raise ValueError("ambiguous full regular Buffer packet order")
    offsets = []
    for w in range(waves):
        for p in range(packets):
            group, intra = divmod(p, stripe)
            cell = group * waves + w if order == "packet-major" else w * (packets // stripe) + group
            offsets.append(tuple(origin + (cell * _LANES * stripe + lane * stripe + intra) * width
                                 for lane in range(_LANES)))
    return offsets, origin, "native-dense-packet-order"


def _phase_segment_inventory(offsets, width, packets, alignment, granularity):
    phases = list(range(0, granularity, math.gcd(alignment, granularity)))
    packet_touches, distinct, max_packet, max_wave = [], [], [], []
    for phase in phases:
        # Every proved start, phase and segment boundary is width-aligned.
        # Therefore a lane interval never crosses a segment boundary.
        # Count its segment directly, without enumerating per-lane ranges.
        packet_sets = [{(start + phase) // granularity for start in packet}
                       for packet in offsets]
        counts = [len(packet) for packet in packet_sets]
        packet_touches.append(sum(counts))
        distinct.append(len(set().union(*packet_sets)))
        max_packet.append(max(counts))
        max_wave.append(max(sum(counts[start:start + packets])
                            for start in range(0, len(counts), packets)))
    return dict(segment_bytes=granularity, phase_domain=phases,
                packet_segment_touches_by_phase=packet_touches,
                per_invocation_distinct_segments_by_phase=distinct,
                max_packet_segment_touches_by_phase=max_packet,
                max_wave_segment_touches_by_phase=max_wave)


def full_buffer_packet_resource_fact(detail, access, operation, cta, waves):
    """Return invocation resource counts, without evaluating target timing.

    Full distinct lane-byte intervals are reconstructed from the native
    address or regular-order proof. The counts are checked against the
    native 16-byte aggregate receipt before exposing another granularity.
    Unknown or non-full geometry is inapplicable. Contradictory full
    evidence raises, so the caller can retain the original native access.
    """
    if (not detail or access.get("geometry_available") is not True or
            access.get("path") != "buffer" or access.get("direction") not in ("load", "store") or
            access.get("hardware_transactions_claimed") is not False or
            access.get("atomic") is not False or access.get("mask_known") is not True or
            detail.get("mask_known") is not True or detail.get("reference_cache") is not True or
            any(access.get(field) != "static-or-abi" for field in ("pointer_dependency", "offset_dependency")) or
            access.get("predicate_dependency") not in ("static-or-abi", "none")):
        return None
    geometry = detail.get("batch_geometry")
    if not isinstance(geometry, dict) or geometry.get("lane_pattern") != "full":
        return None
    if (access.get("operation") != operation or detail.get("operation") != operation or
            detail.get("cta") != cta or detail.get("waves_per_cta") != waves or
            detail.get("semantic") != access.get("semantic") or
            access["semantic"] != "hcug.buffer_" + access["direction"] or
            access.get("lane_pattern") != "full" or access.get("segment_bytes") != 16):
        raise ValueError("full Buffer resource fact changed scoped access identity")
    P, width, alignment = (geometry.get("packets_per_wave"), detail.get("lane_bytes"),
                           detail.get("base_alignment_bytes"))
    element = access.get("element_bytes")
    if (not _power_of_two(waves) or waves > 16 or not _power_of_two(P) or P > 128 or
            type(width) is not int or width not in (1, 2, 4, 8, 16) or
            not _positive_int(element) or width % element or
            type(alignment) is not int or alignment < 16 or alignment % 16 or
            alignment != access.get("base_alignment_bytes") or P != access.get("packets_per_wave")):
        return None

    lane_slots = waves * P * _LANES
    payload = lane_slots * width
    if lane_slots > _MAX_LANE_SLOTS or payload > _MAX_PAYLOAD_BYTES:
        return None
    if access.get("repeated_within_batch") is not False:
        return None
    if (access.get("access_batches") != waves * P or
            access.get("active_element_slots") != payload // element or
            access.get("batch_bytes") != payload):
        raise ValueError("native full Buffer payload and packet counts do not reconcile")
    proven = _packet_offsets(geometry, width, waves, P)
    if proven is None:
        return None
    offsets, origin, method = proven
    if access.get("first_relative_byte") is not None and access["first_relative_byte"] != origin:
        raise ValueError("full Buffer relative origin differs from native access")
    if any(start < 0 or start % width or start + width >= 2**31 for packet in offsets for start in packet):
        raise ValueError("full Buffer lane interval outside proved descriptor geometry")
    if len({start for packet in offsets for start in packet}) != lane_slots:
        return None  # Distinct invocation-wide intervals have not been proved.
    seg16 = _phase_segment_inventory(offsets, width, P, alignment, 16)
    if seg16["packet_segment_touches_by_phase"] != [access.get("batch_segment_count")]:
        raise ValueError("native 16-byte Buffer reference count does not reconcile")
    seg128 = _phase_segment_inventory(offsets, width, P, alignment, 128)
    pointer = access.get("pointer_argument")
    if type(pointer) is not int or pointer < 0:
        pointer = None
    return dict(schema="full-buffer-packet-resource-fact-v1", scope="one-inspected-cta-invocation",
                operation=operation, cta=cta, direction=access["direction"], pointer_argument=pointer,
                geometry_source=method, base_alignment_bytes=alignment, lane_bytes=width,
                waves_per_cta=waves, packets_per_wave=P, physical_wave_packet_groups=waves * P,
                active_element_slots=payload // element, logical_payload_bytes=payload,
                distinct_lane_byte_intervals=True, segments=[seg16, seg128],
                base_phase_value_used=False, hardware_transactions_claimed=False,
                duration_available=False, hard_time_bound_claimed=False,
                cross_candidate_access_identity_bound=False)

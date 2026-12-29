"""CPU-only isolated full Buffer geometry facts and receipt integration."""

import copy
import json
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.models.memory import full_packet_resources
from triton.backends.hcu.layout_opt.models import memory_obligations


def shape(waves=1):
    assert waves in (1, 2)
    packets = 16 // waves
    wave = [] if waves==1 else [16]
    packet = [256, 16, 32, 64] if waves==1 else [256, 32, 64]
    geometry = dict(lane_pattern="full", packets_per_wave=packets,
                    address_basis=dict(first_relative_byte=0, lane_basis_bytes=[8,512,1024,2048,4096,8192],
                                       wave_basis_bytes=wave, packet_basis_bytes=packet))
    detail = dict(operation=56, cta=0, waves_per_cta=waves, lane_bytes=8, semantic="hcug.buffer_store",
                  batch_geometry=geometry, mask_known=True, reference_cache=True, base_alignment_bytes=16)
    access = dict(operation=56, path="buffer", direction="store", semantic="hcug.buffer_store", atomic=False,
                  hardware_transactions_claimed=False, geometry_available=True, mask_known=True,
                  pointer_argument=1, pointer_dependency="static-or-abi", offset_dependency="static-or-abi",
                  predicate_dependency="static-or-abi", lane_pattern="full", base_alignment_bytes=16,
                  packets_per_wave=packets, access_batches=16, element_bytes=2,
                  active_element_slots=4096, batch_bytes=8192, batch_segment_count=512,
                  segment_bytes=16, repeated_within_batch=False)
    return detail, access


@pytest.mark.parametrize("waves", [1, 2])
def test_native_basis_proves_packet_and_common_phase_references(waves):
    detail, access = shape(waves)
    facts = full_packet_resources.full_buffer_packet_resource_fact(detail, access, 56, 0, waves)
    assert facts["physical_wave_packet_groups"] == 16
    assert facts["logical_payload_bytes"] == 8192 and facts["active_element_slots"] == 4096
    assert facts["packets_per_wave"] == 16 // waves
    seg16, seg128 = facts["segments"]
    assert seg16["phase_domain"] == [0] and seg16["packet_segment_touches_by_phase"] == [512]
    assert seg128["phase_domain"] == list(range(0, 128, 16))
    assert seg128["packet_segment_touches_by_phase"] == [512] * 8
    assert seg128["per_invocation_distinct_segments_by_phase"] == [64] + [128] * 7
    assert seg128["max_packet_segment_touches_by_phase"] == [32] * 8
    assert seg128["max_wave_segment_touches_by_phase"] == [512 // waves] * 8
    assert facts["pointer_argument"] == 1 and facts["scope"] == "one-inspected-cta-invocation"
    assert not facts["duration_available"] and not facts["hard_time_bound_claimed"]
    assert not facts["cross_candidate_access_identity_bound"]
    assert not facts["hardware_transactions_claimed"] and not facts["base_phase_value_used"]


def test_regular_nonzero_phase_reconciles_native_count():
    detail, access = shape()
    detail["waves_per_cta"] = 4
    detail["lane_bytes"] = 2
    detail["semantic"] = "hcug.buffer_load"
    detail["batch_geometry"] = dict(lane_pattern="full", packet_order="either", packets_per_wave=1,
                                    first_relative_byte=514)
    access.update(direction="load",semantic="hcug.buffer_load",packets_per_wave=1,access_batches=4,
                  active_element_slots=256,batch_bytes=512,batch_segment_count=36,first_relative_byte=514)
    facts = full_packet_resources.full_buffer_packet_resource_fact(detail, access, 56, 0, 4)
    assert facts["geometry_source"] == "native-dense-packet-order"
    assert facts["segments"][0]["packet_segment_touches_by_phase"] == [36]
    assert facts["segments"][0]["per_invocation_distinct_segments_by_phase"] == [33]


@pytest.mark.parametrize("change", ["mask", "dependency", "cache", "repeat", "budget"])
def test_unsupported_full_geometry_abstains(change):
    detail, access = shape()
    if change=="mask":
        detail["mask_known"] = False
    elif change=="dependency":
        access["offset_dependency"] = "read-dependent"
    elif change=="cache":
        detail["reference_cache"] = False
    elif change=="repeat":
        detail["batch_geometry"]["address_basis"]["packet_basis_bytes"][0] = 0
    else:
        detail["batch_geometry"]["packets_per_wave"] = 128
        access["packets_per_wave"] = 128
    assert full_packet_resources.full_buffer_packet_resource_fact(detail, access, 56, 0, 1) is None


@pytest.mark.parametrize("change,diagnostic", [
    ("identity", "scoped access identity"),
    ("payload", "payload and packet counts"),
    ("segments", "16-byte Buffer reference count"),
    ("basis", "ordered full Buffer address basis"),
])
def test_contradictory_full_geometry_raises_without_fabricated_counts(change, diagnostic):
    detail, access = shape()
    if change=="identity":
        detail["operation"] += 1
    elif change=="payload":
        access["batch_bytes"] -= 8
    elif change=="segments":
        access["batch_segment_count"] += 1
    else:
        detail["batch_geometry"]["address_basis"]["lane_basis_bytes"].append(128)
    with pytest.raises(ValueError, match=diagnostic):
        full_packet_resources.full_buffer_packet_resource_fact(detail, access, 56, 0, 1)


def make_row(waves, context, trial=0):
    detail, access = shape(waves)
    input_sha = str(waves) * 64
    receipt = dict(input_sha256=input_sha, context_sha256=digest(context), profile_sha256="c" * 64,
                   gap=dict(detail="missing buffer concurrency endpoint", evidence=dict(
                       domain="memory", duration_available=False, operation=56, cta=0, scene=0, accesses=[access])),
                   buffer_concurrency_failure=detail)
    return dict(num_warps=waves, trial=trial, input_sha256=input_sha, scenarios=[dict(service_receipt=receipt)])


def test_collector_uses_existing_two_arms_and_explicitly_cannot_bind_source_delta():
    context=json.dumps(dict(grid=[1,1,1]))
    before=make_row(1,context)
    after=make_row(2,context)
    options=SimpleNamespace(arch="gfx936",layout_execution_context=context)
    def never(_):
        raise AssertionError("full packet resources must not re-analyze TTGIR")
    items, report = memory_obligations.collect_memory_obligations([before,after],before,{},options,[1,1,1],object(),never)
    assert report["status"] == "collected" and report["diagnostic_requests"] == 0
    assert len(items) == 2
    assert all(item.kind == "fact" and not item.scenarios for item in items)
    assert [i.facts["full_packet_resources"]["packets_per_wave"] for i in items] == [16,8]
    assert all(i.facts["native_gap_duration_available"] is False for i in items)
    assert report["full_packet_resource_difference"]["available"] is False
    assert report["full_packet_resource_difference"]["reason"] == "same source access visit identity is not bound"
    broken=copy.deepcopy(after)
    broken["scenarios"][0]["service_receipt"]["gap"]["evidence"]["accesses"][0]["batch_segment_count"] += 1
    items, report=memory_obligations.collect_memory_obligations([before,broken],before,{},options,[1,1,1],object(),never)
    assert len(items)==2 and report["status"]=="partial"
    assert "full_packet_resources" in items[0].facts and "full_packet_resources" not in items[1].facts
    assert "16-byte Buffer reference count" in report["arms"][1]["cases"][0]["full_packet_resources_error"]
    missing=copy.deepcopy(after)
    del missing["scenarios"][0]["service_receipt"]["buffer_concurrency_failure"]
    items, report=memory_obligations.collect_memory_obligations([before,missing],before,{},options,[1,1,1],object(),never)
    assert len(items)==2 and "full_packet_resources" not in items[1].facts
    assert report["arms"][1]["cases"][0]["full_packet_resources_unavailable"]

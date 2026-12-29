"""CPU-only memory obligations, shared base phases and conservative diagnostics."""

import copy
import json
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.models import memory_obligations as memory


def test_proved_dense_nonzero_phase_matches_physical_packets():
    geometry = dict(lane_pattern="full", packet_order="either", packets_per_wave=1, first_relative_byte=514)
    expected = dict(lane_basis_bytes=[2, 4, 8, 16, 32, 64], wave_basis_bytes=[128, 256],
                    packet_basis_bytes=[], origin_phase_bytes=2)
    proof = memory.regular_phase_basis(geometry, lane_bytes=2, waves=4, base_alignment_bytes=16,
                                      mask_known=True, reference_cache=True)
    assert proof["address_basis"] == expected
    batches = []
    for wave in range(4):
        start = (514 + wave * 128) // 16
        batches.append(dict(warp=wave, register_group=0, active_lane_mask_hex="ffffffffffffffff",
                            lane_address_stride_bytes=2, unique_bytes=128, active_element_slots=64,
                            covered_segments=9, relative_segments=list(range(start, start + 9))))
    access = dict(available=True, memory_path="buffer", element_bytes=2, vector_elements=1, mask_known=True,
                  segment_bytes=16, buffer_batch_geometry=geometry, buffer_reference_cache=True,
                  base_alignment_bytes=16, batches=batches, batch_segment_count=36)
    result = memory.verify_regular_phase_batches(access, 4)
    assert (result["relative_segment_touches"], result["distinct_relative_segments"],
            result["repeated_segment_touches"]) == (36, 33, 3)
    access["batches"][0]["relative_segments"][-1] += 1
    with pytest.raises(ValueError, match="differs"):
        memory.verify_regular_phase_batches(access, 4)


def test_striped_basis_and_unsupported_geometry():
    geometry = dict(lane_pattern="full", packet_order="packet-major", packets_per_wave=4,
                    packets_per_stripe=2, first_relative_byte=4)
    inputs = dict(lane_bytes=4, waves=2, base_alignment_bytes=16, mask_known=True, reference_cache=True)
    proof = memory.regular_phase_basis(geometry, **inputs)
    assert proof["address_basis"] == dict(lane_basis_bytes=[8, 16, 32, 64, 128, 256], wave_basis_bytes=[512],
                                         packet_basis_bytes=[4, 1024], origin_phase_bytes=4)
    for change in (dict(base_alignment_bytes=4), dict(mask_known=False), dict(reference_cache=False)):
        assert memory.regular_phase_basis(geometry, **(inputs | change)) is None
    assert memory.regular_phase_basis(geometry | dict(first_relative_byte=0), **inputs) is None
    with pytest.raises(ValueError, match="ambiguous"):
        memory.regular_phase_basis(geometry | dict(packet_order="either"), **inputs)


def predicate_access(*, offsets=True):
    first = dict(wave=0, register=0, predicate_group_by_lane=[0, 0, 1, -1] + [-2] * 60)
    if offsets:
        first["byte_offset_by_lane"] = [0, 2, 16, 32] + [-1] * 60
    return dict(runtime_mask_sharing=dict(data_values_used=False, distinct_predicate_coordinates=2,
                statically_active_slots=1, statically_inactive_slots=60, data_dependent_slots=3,
                multiplicity=[dict(physical_slots_per_predicate=1, waves_per_predicate=1, predicate_coordinates=1),
                              dict(physical_slots_per_predicate=2, waves_per_predicate=1, predicate_coordinates=1)]),
                runtime_predicate_groups=[dict(id=0), dict(id=1)], runtime_predicate_lanes=[first], base_alignment_bytes=1)


def test_runtime_groups_share_group_value_not_probabilities():
    proof = memory.grouped_predicate_bounds(predicate_access(), element_bytes=2)
    assert (proof["known_active_slots"], proof["possible_active_slots"], proof["known_inactive_slots"]) == (1, 4, 60)
    assert proof["minimum_slots_for_k_groups"] == dict(base=1, multiplicity_runs=[(1, 1), (2, 1)])
    assert proof["maximum_slots_for_k_groups"] == dict(base=1, multiplicity_runs=[(2, 1), (1, 1)])
    assert proof["scalar_nonempty_register_wave_groups"] == [1, 1]
    assert proof["logical_element_slot_payload_bytes"] == [2, 8]
    assert proof["relative_segment_touches_per_scalar_register_wave"] == [1, 4]
    assert proof["base_segment_phase_domain"] == list(range(16))
    assert not proof["runtime_tensor_contents_used"] and not proof["branch_probabilities_used"]
    opaque = memory.grouped_predicate_bounds(predicate_access(offsets=False), element_bytes=2)
    assert opaque["relative_segment_touches_per_scalar_register_wave"] == [1, 8]
    assert not opaque["address_conflicts_or_descriptor_range_proved"]


def test_runtime_predicate_groups_reconcile_and_bound_size():
    access = predicate_access()
    access["runtime_mask_sharing"]["multiplicity"][0]["predicate_coordinates"] += 1
    with pytest.raises(ValueError, match="contradict"):
        memory.grouped_predicate_bounds(access, element_bytes=2)
    with pytest.raises(ValueError, match="budget"):
        memory.grouped_predicate_bounds(predicate_access(), element_bytes=2, max_slots=63)


def byte_access(alignment=1):
    return dict(available=True, mask_known=True, segment_bytes=1, memory_path="buffer",
                base_alignment_bytes=alignment, access_batches=1, batch_bytes=66, batch_segment_count=66,
                active_element_slots=33, batches=[dict(warp=0, register_group=0, relative_segments=list(range(66)),
                                                       unique_bytes=66, covered_segments=66)])


def test_relative_byte_phases_are_exact_and_keep_base_domains():
    result = memory.byte_access_phase_counts(byte_access())
    assert result["phase_domain"] == list(range(16))
    assert result["packet_segment_touches_by_phase"] == [5] * 15 + [6]
    assert result["per_invocation_distinct_segments_by_phase"] == [5] * 15 + [6]
    aligned = memory.byte_access_phase_counts(byte_access(2))
    assert aligned["phase_domain"] == list(range(0, 16, 2))
    assert aligned["packet_segment_touches_by_phase"] == [5] * 8
    bad = byte_access()
    bad["batches"][0]["relative_segments"][-1] = 0
    with pytest.raises(ValueError, match="did not reconcile"):
        memory.byte_access_phase_counts(bad)


def phase_arm(phase_counts):
    return dict(complete=True, source_sha256="a" * 64, context_sha256="b" * 64, grid=[1, 1, 1], pointer_roots=[0],
                per_root={0: dict(phase_domain=list(range(16)), packet_segment_touches_by_phase=phase_counts,
                                  per_invocation_distinct_segments_by_phase=[5] * 15 + [6],
                                  physical_wave_packet_groups=1, active_element_slots=33)})


def test_pair_uses_same_unknown_base_phase_and_rejects_different_roots():
    before, after = phase_arm([5] * 15 + [6]), phase_arm([5] * 15 + [7])
    proof = memory.compare_base_phase_ranges(before, after)
    assert proof["aggregate_phase_bounds"] == dict(packet_segment_touches_by_phase=[-1, 0],
                                                  per_invocation_distinct_segments_by_phase=[0, 0])
    assert not proof["base_phase_values_used"] and not proof["whole_kernel_time_claimed"]
    with pytest.raises(ValueError, match="source root"):
        memory.compare_base_phase_ranges(before, after | dict(context_sha256="c" * 64))
    broken = copy.deepcopy(after)
    broken["per_root"][0]["packet_segment_touches_by_phase"][0] = -1
    with pytest.raises(ValueError, match="inventory"):
        memory.compare_base_phase_ranges(before, broken)


def receipt_row():
    context = json.dumps(dict(grid=[1, 1, 1]))
    input_sha = "a" * 64
    geometry = dict(lane_pattern="full", packet_order="either", packets_per_wave=1, first_relative_byte=514)
    access = dict(operation=38, hardware_transactions_claimed=False, geometry_available=True, mask_known=True,
                  pointer_dependency="static-or-abi", offset_dependency="static-or-abi", predicate_dependency="static-or-abi",
                  semantic="hcug.buffer_load", first_relative_byte=514, packets_per_wave=1, lane_pattern="full",
                  base_alignment_bytes=16, access_batches=4, element_bytes=2, active_element_slots=256,
                  batch_bytes=512, batch_segment_count=36, segment_bytes=16, repeated_within_batch=False)
    receipt = dict(input_sha256=input_sha, context_sha256=digest(context), profile_sha256="c" * 64,
                   gap=dict(detail="buffer concurrency requires a proved lane predicate and adjacent packet geometry",
                            evidence=dict(domain="memory", duration_available=False, operation=38, cta=0, scene=0, accesses=[access])),
                   buffer_concurrency_failure=dict(operation=38, cta=0, waves_per_cta=4, lane_bytes=2, semantic="hcug.buffer_load",
                       batch_geometry=geometry, mask_known=True, reference_cache=True, base_alignment_bytes=16))
    row = dict(num_warps=4, trial=0, input_sha256=input_sha, scenarios=[dict(service_receipt=receipt)])
    return row, SimpleNamespace(arch="gfx936", layout_execution_context=context)


def test_default_collector_only_reads_frozen_receipts_without_native():
    row, options = receipt_row()
    def never(_):
        raise AssertionError("default online collector must not load candidate TTGIR again")
    facts, receipt = memory.collect_memory_obligations([row], row, {}, options, [1, 1, 1], object(), never)
    assert receipt["status"] == "collected" and receipt["diagnostic_requests"] == 0
    assert len(facts) == 1 and facts[0].key == (4, 0) and facts[0].kind == "fact" and not facts[0].scenarios
    assert facts[0].facts["dense_phase_basis"]["address_basis"]["origin_phase_bytes"] == 2
    assert facts[0].facts["profile_sha256"] == "c" * 64
    del row["scenarios"][0]["service_receipt"]["buffer_concurrency_failure"]
    facts, _ = memory.collect_memory_obligations([row], row, {}, options, [1, 1, 1], object(), never)
    assert len(facts) == 1 and "dense_phase_basis" not in facts[0].facts
    row["scenarios"][0]["service_receipt"]["input_sha256"] = "wrong"
    facts, receipt = memory.collect_memory_obligations([row], row, {}, options, [1, 1, 1])
    assert not facts and receipt["status"] == "unavailable"


def test_malformed_optional_basis_keeps_the_valid_native_access():
    row, options = receipt_row()
    row["scenarios"].append(None)
    row["scenarios"][0]["service_receipt"]["buffer_concurrency_failure"]["cta"] = 99
    facts, receipt = memory.collect_memory_obligations([row], row, {}, options, [1, 1, 1])
    assert receipt["status"] == "partial" and len(facts) == 1
    assert "dense_phase_basis" not in facts[0].facts
    assert "changed scoped access identity" in receipt["arms"][0]["cases"][0]["dense_basis_unavailable"]
    assert "unavailable" in receipt["arms"][0]["cases"][1]


def test_diagnostic_exhaustion_does_not_drop_native_access_evidence():
    row, options = receipt_row()
    receipt = row["scenarios"][0]["service_receipt"]
    receipt["gap"]["detail"] = "runtime/data-dependent mask is unknown"
    row["scenarios"].append(copy.deepcopy(row["scenarios"][0]))
    def never(_):
        raise AssertionError("empty diagnostic budget must not load TTGIR")
    facts, diagnostics = memory.collect_memory_obligations([row], row, {}, options, [1, 1, 1], object(), never,
                                                         diagnose_runtime_masks=True, diagnostic_budget=0)
    assert len(facts) == 2 and diagnostics["status"] == "partial" and diagnostics["diagnostic_requests"] == 0
    assert all("budget" in case["unavailable"] for case in diagnostics["arms"][0]["cases"])


@pytest.fixture
def phase_module(tmp_path):
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)
    text = '''#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
    module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
      tt.func public @read(%ptr: !tt.ptr<bf16>) {
        %indices = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #blocked>
        %limit = arith.constant dense<33> : tensor<64xi32, #blocked>
        %mask = arith.cmpi slt, %indices, %limit : tensor<64xi32, #blocked>
        %value = hcug.buffer_load %ptr[%indices], %mask : tensor<64xbf16, #blocked>
        tt.return
      }
    }'''
    path = tmp_path / "phase.ttgir"
    path.write_text(text)
    module = ir.parse_mlir_module(str(path), ctx)
    module.context = ctx
    assert module.verify()
    context = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid", grid=[1, 1, 1],
                              launch_arity=3, arguments=[dict(index=0, path=[0], kind="pointer",
                              tensor=dict(element_bytes=2, shape=[64], strides=[1]))]), sort_keys=True, separators=(",", ":"))
    return hcu, module, context


def test_native_phase_arm_copy_adds_only_tautological_divisibility(phase_module):
    hcu, module, context = phase_module
    original = module.str_nodebug()
    fingerprint = digest(original)
    row = dict(num_warps=1, trial=0, input_sha256=fingerprint)
    proof = memory.inspect_base_phase_arm(hcu, module, row, context, [1, 1, 1], source_sha256=fingerprint)
    assert proof["complete"] and proof["pointer_roots"] == [0] and proof["tautological_alignment_arguments"] == [0]
    assert proof["per_root"][0]["phase_domain"] == list(range(16))
    assert proof["per_root"][0]["packet_segment_touches_by_phase"] == [5] * 15 + [6]
    assert module.str_nodebug() == original
    with pytest.raises(ValueError, match="budget"):
        memory.inspect_base_phase_arm(hcu, module, row, context, [1, 1, 1], source_sha256=fingerprint, max_ctas=0)


@pytest.mark.parametrize("field", ["active-copy", "wave", "fake-price", "count", "size", "owner", "lane"])
def test_canonical_store_requires_proved_free_variable_masks(field):
    access = predicate_access()
    access.update(owner_slot_policy="canonical-store-free-variable-masks", available=False,
                  hardware_transactions_claimed=False, element_bytes=2)
    owner = access["runtime_store_ownership"] = dict(
        scope="canonical-buffer-store-physical-slots-v1", absolute_price=False, skipped_replica_slots=32,
        wave_count=1, register_count=1, lane_count=64, free_wave_bits=0, free_register_bits=0, free_lane_bits=32)
    proof = memory.grouped_predicate_bounds(access, element_bytes=2)
    assert proof["store_ownership"]["skipped_replica_slots"] == 32
    assert proof["logical_element_slot_payload_bytes"] == [2, 8]
    assert not proof["shared_predicate_across_layouts_proved"]
    if field == "active-copy":
        # Keep multiplicities intact while moving a valid slot to a free lane.
        values = access["runtime_predicate_lanes"][0]["predicate_group_by_lane"]
        values[0], values[32] = values[32], values[0]
    elif field == "wave":
        access["runtime_predicate_lanes"][0]["wave"] = 1
    elif field == "fake-price":
        owner["absolute_price"] = True
    elif field == "count":
        owner["skipped_replica_slots"] = 0
    elif field == "size":
        owner["lane_count"] = 32
    elif field == "owner":
        access["owner_slot_policy"] = "all-owner-slots"
    else:
        owner["free_lane_bits"] = 64
    with pytest.raises(ValueError):
        memory.grouped_predicate_bounds(access, element_bytes=2)


@pytest.mark.parametrize("length,skipped", [(32, 32), (64, 0)])
def test_runtime_buffer_store_accounts_only_canonical_owners(tmp_path, length, skipped):
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)
    text = '''#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
    module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
      tt.func public @write(%a: !tt.ptr<i32>, %dst: !tt.ptr<i32>) {
        %idx = tt.make_range {start = 0 : i32, end = N : i32} : tensor<Nxi32, #blocked>
        %v = hcug.buffer_load %a[%idx] : tensor<Nxi32, #blocked>
        %zero = arith.constant dense<0> : tensor<Nxi32, #blocked>
        %valid = arith.cmpi sge, %v, %zero : tensor<Nxi32, #blocked>
        hcug.buffer_store %v, %dst[%idx], %valid : tensor<Nxi32, #blocked>
        tt.return
      }
    }'''.replace("N", str(length))
    path = tmp_path / "store.ttgir"
    path.write_text(text)
    module = ir.parse_mlir_module(str(path), ctx)
    module.context = ctx
    assert module.verify()
    before = module.str_nodebug()
    row = dict(num_warps=1, trial=0, input_sha256=digest(before))
    grid = [1, 1, 1]
    args = [dict(index=i, path=[i], kind="pointer",
                 tensor=dict(element_bytes=4, shape=[length], strides=[1])) for i in range(2)]
    context = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                              grid=grid, launch_arity=2, arguments=args), sort_keys=True, separators=(",", ":"))
    graph = memory._graph(hcu, module, context, grid, 0, 16)
    op, = [node["id"] for node in graph["nodes"] if node["operation"] == "hcug.buffer_store"]
    proof = memory.inspect_runtime_predicate_group(hcu, module, row, context, grid, op, 0)
    assert proof["logical_element_slot_payload_bytes"] == [0, length * 4]
    assert proof["store_ownership"]["skipped_replica_slots"] == skipped
    assert proof["known_inactive_slots"] == skipped
    assert proof["possible_active_slots"] == length
    assert proof["static_relative_offsets_complete"] and not proof["hardware_transactions_claimed"]
    assert not proof["store_ownership"]["absolute_price"] and not proof["runtime_tensor_contents_used"]
    assert module.str_nodebug() == before
    with pytest.raises(ValueError, match="budget"):
        memory.inspect_runtime_predicate_group(hcu, module, row, context, grid, op, 0, max_slots=63)

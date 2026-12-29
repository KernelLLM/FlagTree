"""Regression tests for device prices derived from ordinary TTGIR only."""

import pytest

from triton.backends.hcu.layout_opt.core.profiles import OWNERSHIP_MODEL_VERSION, STAGE
from triton.backends.hcu.layout_opt.models.partition_placement import balanced_valu, placement_scope


def fixture(width=2, grid=480):
    low, extra = divmod(grid * width, 320)
    unit = 480 / width
    peak = (low + bool(extra)) * unit
    raw = dict(pipeline_stage=STAGE, model_version=OWNERSHIP_MODEL_VERSION, grid_ctas=grid,
               num_warps=width, time_unit="ns", ISA_instructions_counted=False,
               target_candidate_timings_used=False, compute_partitioning=dict(count=4, pipelines=["valu"]),
               uniform_loop_control_priced=True, grid_memory_geometry_reuse_proved=True,
               uniform_cfg_edges_traversed=0, scheduled_cta_templates=grid, dynamic_access_scenes=grid,
               reduction_implementations=[], omitted_pure_work=[],
               semantic_coverage={"hcug.buffer_load|scalar:!tt.ptr<bf16>,tensor:i32->tensor:bf16": 2 * grid,
                                  "hcug.buffer_store|tensor:bf16,scalar:!tt.ptr<bf16>,tensor:i32->": grid},
               resource_demands=[dict(resource=f"cu{i // 4}:partition{i % 4}:valu",
                                      demand_lower_bound_ns=unit * (low + (i < extra))) for i in range(320)])
    counts = dict(wave_batches=3 * width * grid, wave_packets=3 * width * grid, primary_bytes=1536 * grid,
                  multi_packet_batches=0, replica_bytes=0, known_repeated_reference_bytes=0, equal_address_reads=0)
    receipt = dict(status="scheduled", memory=dict(partial=False), exchange=dict(geometries=0),
                   buffer_domain=dict(operations=3, counts=counts))
    return raw, dict(partition_placement=placement_scope(width, grid, 80, 4, peak), service_receipt=receipt,
                     critical_path_ns=820, resource_demand_ns=900, predicted_ns=1150,
                     valu_partition_demand_ns=peak, deployment_ineligible_reasons=[])


@pytest.mark.parametrize("width", [1, 2, 4])
def test_completion_price_preserves_service_and_original_calendar(width):
    raw, point = fixture(width)
    quote = balanced_valu(raw, point)
    p = quote["completion"]
    assert quote["service_ns"] == point["valu_partition_demand_ns"]
    assert p["calendar_ns"] == point["predicted_ns"] == 1150
    assert p["packets"] == 480 * 3 * width
    assert p["completion_ns"] >= p["mean_load_ns"] >= 2000
    assert p["extra_valu_mean_ns"] <= p["extra_valu_peak_ns"]
    assert p["completion_ns"] == pytest.approx(p["stream_ns"] + p["extra_valu_peak_ns"])


def test_completion_uses_alternative_envelopes_not_additive_latency():
    raw, point = fixture(1, 1280)
    p = balanced_valu(raw, point)["completion"]
    assert p["completion_ns"] == p["turnover_ns"]
    point["predicted_ns"] = 8000
    assert balanced_valu(raw, point)["completion"]["completion_ns"] == 8000


@pytest.mark.parametrize("field,value", [
    ("target_candidate_timings_used", True), ("ISA_instructions_counted", True), ("time_unit", "us"),
    ("pipeline_stage", "late"), ("dynamic_access_scenes", 2), ("grid_memory_geometry_reuse_proved", False),
    ("semantic_coverage", {"tt.dot": 480}), ("uniform_cfg_edges_traversed", 2), ("grid_ctas", 479),
])
def test_missing_or_external_evidence_does_not_price(field, value):
    raw, point = fixture()
    raw[field] = value
    assert balanced_valu(raw, point) is None


@pytest.mark.parametrize("field", ["primary_bytes", "wave_batches", "wave_packets", "replica_bytes",
                                    "known_repeated_reference_bytes", "multi_packet_batches", "equal_address_reads"])
def test_mismatched_stream_preserves_missing_price(field):
    raw, point = fixture()
    point["service_receipt"]["buffer_domain"]["counts"][field] += 1
    assert balanced_valu(raw, point) is None


def test_outside_study_is_not_priced():
    raw, point = fixture(1)
    point["deployment_ineligible_reasons"] = ["buffer-mixed-resident-cta-windows"]
    point["partition_placement"] = placement_scope(1, None, 80, 4, 10)
    assert balanced_valu(raw, point) is None


@pytest.mark.parametrize("patch", [dict(failure="unpriced"), dict(calendar_demand_pruned=True),
                                   dict(valu_partition_demand_ns=None)])
def test_incomplete_calendar_is_not_priced(patch):
    raw, point = fixture()
    point.update(patch)
    assert balanced_valu(raw, point) is None


def test_matched_prices_require_every_receipt_and_preserve_placement_gap():
    from types import SimpleNamespace
    from triton.backends.hcu.layout_opt.models.pointwise_completion import completion_pair
    from triton.backends.hcu.layout_opt.scheduling.evaluator import event_evidence
    profiles = [(None, str(i), None) for i in range(6)]
    ev = SimpleNamespace(policy="unified-v2", profiles=profiles, grid=(480,), context_sha="ctx",
                         has_partition_issue_bounds=True, partitions=4, compute_units=80,
                         partition_saturated_single_cta=False)
    rows = []
    for width in (1, 4):
        points = []
        for _, sha, _ in profiles:
            raw, point = fixture(width)
            point["profile_sha256"] = sha
            point["service_receipt"].update(profile_sha256=sha, input_sha256=str(width), context_sha256="ctx")
            point["partition_placement"]["balanced_valu"] = balanced_valu(raw, point)
            points.append(point)
        rows.append(dict(scenarios=points, num_warps=width, trial=0, input_sha256=str(width),
                         materialized_input_sha256=str(width)))
    pair = completion_pair(*rows, ev)
    assert all(p.primary_ns > 2000 for p in pair)
    result = event_evidence(*rows, ev)
    assert result["completion_quote"]["candidate_ns"] == pair[1].primary_ns
    assert result["rejection"] == "missing-reference-cost" and not result["admitted"]
    rows[1]["scenarios"][-1]["service_receipt"]["context_sha256"] = "stale"
    assert completion_pair(*rows, ev) is None
    assert "completion_quote" not in event_evidence(*rows, ev)

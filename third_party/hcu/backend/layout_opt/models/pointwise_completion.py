"""Device completion estimate for straight-line gfx936 Wave64 buffer streams.

The calendar remains the schedule price. This independent completion quote
includes a device floor, so adding it to the calendar would double count.
"""

from math import isclose, prod

from ..core.cost import WaveCost, valid_cost
from ..core.identity import event_input_identity
from ..core.profiles import BW1000_LAUNCH_FLOOR_NS, STAGE, OWNERSHIP_MODEL_VERSION, UNIFIED_V2

VERSION = "gfx936-bf16-stream-v1"

# Independent control sweep pb27cal/controls.json (200 device activities per
# point), sha256 b60f58ac07918d76d1f9af8c36fb470c65b7c8002731634dc6785011688da63a.
# 1 and 3 contiguous reads, one write. W4 wave slopes from grids 80,320.
# Median W1/2/4 CTA slopes and intercepts from grids 640,2560. Last column:
# control VALU issue per 256-element tile at grid 320, from the TTGIR model.
# All times in ns. Interpolate in packets/wave, never in kernel names.
_ONE_READ = (0.168333333333, 1983.528333, 3.319997396, 780.866667, 21.987529732)
_THREE_READS = (0.176661458333, 2058.468333, 3.3808359375, 886.466667, 87.950118926)


def stream_completion(raw, point, issue):
    """Estimate a common submission regime. Return None outside the price domain."""
    placement = point["partition_placement"]
    receipt = point["service_receipt"]
    domain = receipt.get("buffer_domain") or {}
    counts = domain.get("counts") or {}
    ops = domain.get("operations")
    grid, width = placement["grid_ctas"], placement["waves_per_cta"]
    calendar = point.get("predicted_ns")
    if (raw.get("pipeline_stage") != STAGE or raw.get("model_version") != OWNERSHIP_MODEL_VERSION
            or raw.get("target_candidate_timings_used") is not False
            or raw.get("ISA_instructions_counted") is not False
            or raw.get("grid_ctas") != grid or raw.get("num_warps") != width
            or not 320 <= grid <= 2560 or width not in (1, 2, 4)
            or not valid_cost(calendar) or not valid_cost(point.get("critical_path_ns"))
            or not valid_cost(point.get("resource_demand_ns")) or not valid_cost(point.get("valu_partition_demand_ns"))
            or placement.get("hard_veto") is not False or point.get("failure") or "calendar_demand_pruned" in point
            or receipt.get("status") != "scheduled" or domain.get("warnings")
            or (receipt.get("exchange") or {}).get("geometries") != 0
            or (receipt.get("memory") or {}).get("partial") is not False
            or type(ops) is not int or ops not in (2, 3, 4)
            or counts.get("primary_bytes") != grid * ops * 512
            or any(counts.get(k) != 0 for k in ("replica_bytes", "known_repeated_reference_bytes",
                                               "multi_packet_batches", "equal_address_reads"))
            or counts.get("wave_packets") != ops * issue["waves"]):
        return None
    coverage = raw["semantic_coverage"]
    reads = writes = 0
    for op, count in coverage.items():
        kind = op.partition("|")[0]
        if kind == "hcug.buffer_load" and op.endswith("->tensor:bf16"):
            reads += count
        elif kind == "hcug.buffer_store" and op.startswith("hcug.buffer_store|tensor:bf16,"):
            writes += count
        elif not (kind.startswith(("arith.", "math.")) or kind in (
                "tt.make_range", "tt.get_program_id", "tt.splat", "tt.broadcast", "tt.expand_dims")):
            return None
    if reads != (ops - 1) * grid or writes != grid:
        return None
    if not isclose(issue["service_ns"], point["valu_partition_demand_ns"], rel_tol=1e-9):
        return None
    fraction = (ops - 2) / 2
    wave, start, cta, drain, base = (a + (b - a) * fraction for a, b in zip(_ONE_READ, _THREE_READS))
    waves, partitions = issue["waves"], issue["partitions"]
    # Two overlapping limits of one device stream. The slope includes its
    # associated packet cost. Do not add an independent bandwidth charge.
    stream = max(BW1000_LAUNCH_FLOOR_NS, start + wave * waves)
    turnover = drain + cta * grid
    # Remove control work already represented in the stream measurement.
    # Average and peak loads expose sensitivity to placement and tail hiding.
    excess = max(0.0, issue["wave_ns"] - base / width)
    mean_work = excess * waves / partitions
    peak_work = excess * issue["peak_waves"]
    lower = max(calendar, point["critical_path_ns"], point["resource_demand_ns"], turnover)
    return dict(model=VERSION, calendar_ns=calendar, waves=waves, packets=counts["wave_packets"],
                primary_bytes=counts["primary_bytes"], stream_ns=stream, turnover_ns=turnover,
                extra_valu_mean_ns=mean_work, extra_valu_peak_ns=peak_work,
                mean_load_ns=max(lower, stream + mean_work), completion_ns=max(lower, stream + peak_work),
                includes_device_floor=True, same_submission_regime_required=True)


def completion_pair(reference, candidate, evaluator):
    """Quote the same payload and all profiles together, before ordinary eligibility checks."""
    if (getattr(evaluator, "policy", None) != UNIFIED_V2 or not getattr(evaluator, "grid", None)
            or not getattr(evaluator, "context_sha", None)):
        return None
    rows = (reference, candidate)
    if any(len(row["scenarios"]) != 6 or row.get("failure") or not row.get("input_sha256")
           or not row.get("materialized_input_sha256") or row.get("ordinary_event_identity_conflict")
           for row in rows):
        return None
    profiles = [p[1] for p in getattr(evaluator, "profiles", ())]
    if len(profiles) != 6 or len(set(profiles)) != 6 or not all(profiles):
        return None
    grid = prod(evaluator.grid)
    payload = None
    costs = []
    for row in rows:
        prices = []
        for sha, point in zip(profiles, row["scenarios"], strict=True):
            scope = point.get("partition_placement") or {}
            quote = (scope.get("balanced_valu") or {}).get("completion")
            if not quote or quote.get("model") != VERSION:
                return None
            receipt = point.get("service_receipt") or {}
            domain = receipt.get("buffer_domain") or {}
            current = (domain.get("operations"), (domain.get("counts") or {}).get("primary_bytes"))
            if payload is None:
                payload = current
            if (point.get("failure") or "calendar_demand_pruned" in point or scope.get("hard_veto") is not False
                    or receipt.get("status") != "scheduled" or point.get("profile_sha256") != sha
                    or receipt.get("profile_sha256") != sha or receipt.get("context_sha256") != evaluator.context_sha
                    or receipt.get("input_sha256") != event_input_identity(row)
                    or scope.get("grid_ctas") != grid or scope.get("waves_per_cta") != row["num_warps"]
                    or current != payload or not all(current) or quote.get("primary_bytes") != current[1]
                    or quote.get("waves") != grid * row["num_warps"]
                    or quote.get("calendar_ns") != point.get("predicted_ns")
                    or not valid_cost(quote.get("completion_ns"))):
                return None
            prices.append((sha, quote["completion_ns"]))
        costs.append(WaveCost(VERSION, tuple(prices)))
    return tuple(costs)

"""Associate whole wave returns with the exact native price inventory."""
from collections import Counter, defaultdict


def packet_range(item):
    """Read the packet inventory of a native whole-result batch class."""
    wait = item["packet_wait"]
    packets, batches = item["wave_packets"], item["wave_batches"]
    if packets == batches and wait.get("multi_packet_wave_batches") == 0:
        if (wait.get("packets_per_wave_batch_min", 1) == 1
                and wait.get("packets_per_wave_batch_max", 1) == 1
                and wait.get("whole_result_wave_batches", batches) == batches
                and wait.get("uniform_packet_progress_wave_batches", 0) == 0):
            return 1, 1
        return None
    lower, upper = wait.get("packets_per_wave_batch_min"), wait.get("packets_per_wave_batch_max")
    multi = wait.get("multi_packet_wave_batches")
    if (type(lower) is not int or type(upper) is not int or type(multi) is not int
            or not 1 <= lower <= upper or upper <= 1 or not 1 <= multi <= batches
            or not batches + multi * (max(2, lower) - 1) <= packets <= batches + multi * (upper - 1)
            or (lower > 1 and multi != batches) or (lower == 1 and multi == batches)
            or wait.get("whole_result_wave_batches") != batches
            or wait.get("uniform_packet_progress_wave_batches") != 0):
        return None
    return lower, upper


def packet_upper(item):
    packet_counts = packet_range(item)
    return packet_counts[1] if packet_counts is not None else None


def _lane_width(row, *, operation):
    if operation:
        lower, upper = row.get("lane_bytes_min"), row.get("lane_bytes_max")
        if lower is None and upper is None:
            return None
        if type(lower) is int and lower > 0 and type(upper) is int and lower == upper:
            return lower
    else:
        width = row.get("lane_bytes")
        if width is None or type(width) is int and width > 0:
            return width
    raise ValueError("unbound-return-lane-width")


def _exact_coverage(operations, quoted, open_quotes):
    """Reconcile every packet count before binding a mixed-size cohort."""
    fixed = Counter()
    by_count = defaultdict(set)
    mixed = []
    for op, item, span in operations:
        if span is None:
            return set()
        lower, upper = span
        if lower == upper:
            fixed[lower] += item["wave_batches"]
            by_count[lower].add(op)
        else:
            mixed.append((op, item, span))
    if not mixed:
        if any(count > fixed[k] for k, count in (quoted + open_quotes).items()):
            return set()
        return {op for k, sites in by_count.items() if quoted[k] == fixed[k] and not open_quotes[k] for op in sites}
    remaining = quoted.copy()
    remaining.subtract(fixed)
    if len(mixed) != 1 or open_quotes or any(count < 0 for count in remaining.values()):
        return set()
    remaining = +remaining
    op, item, (lower, upper) = mixed[0]
    if (not remaining or min(remaining) != lower or max(remaining) != upper
            or sum(remaining.values()) != item["wave_batches"]
            or sum(k * count for k, count in remaining.items()) != item["wave_packets"]
            or sum(count for k, count in remaining.items() if k > 1)
            != item["packet_wait"]["multi_packet_wave_batches"]):
        return set()
    return {op, *(site for sites in by_count.values() for site in sites)}


def return_classes(raw, work, *, linear_required):
    """Credit exact whole-result selections from the same native evaluation.

    The native scorer checks the address and mask key before emitting a table
    hit. Same-work linear selections are one-knot hits. A workload fit is an
    estimate even when its interpolation is clamped to a calibration point.
    """
    layer = raw.get("global_buffer_linear_pricing") or {}
    batches = layer.get("batches") or ()
    residency = raw.get("buffer_concurrency") or {}
    if residency and (not residency.get("source")
                      or residency.get("completion_granularity") != "whole wave batch result"):
        return set(), False
    if (linear_required or batches) and (
            not batches or layer.get("mode") != "workload-v1" or not layer.get("source")
            or layer.get("partial_schedule") is not False or layer.get("target_candidate_timings_used") is not False):
        return set(), False
    resident_batches = residency.get("batches", ())
    exact, estimates, expected = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    ambiguous = set()
    for op, item in work.items():
        try:
            width = _lane_width(item, operation=True)
        except ValueError:
            ambiguous.add(item["direction"])
            continue
        expected[item["direction"], width].append((op, item, packet_range(item)))

    modeled = 0
    for direct, entries in ((True, resident_batches), (False, batches)):
        for batch in entries:
            direction, count, total = batch.get("direction"), batch.get("packets"), batch.get("wave_batches")
            if (direction not in ("load", "store") or type(count) is not int or count <= 0
                    or batch.get("active_ctas_per_cu") != 1 or batch.get("waves_per_cta") != raw["num_warps"]
                    or type(total) is not int or total <= 0):
                return set(), False
            width = _lane_width(batch, operation=False)
            scope = direction, width
            if scope not in expected:
                ambiguous.add(direction)
            if direct or (batch.get("method"), batch.get("pricing_level")) == ("same-work", "strict"):
                exact[scope][count] += total
            elif batch.get("pricing_level") == "workload":
                estimates[scope][count] += total
                modeled += total
            else:
                return set(), False
    if batches and (sum(batch["wave_batches"] for batch in batches) != layer.get("wave_batches")
                    or modeled != layer.get("workload_wave_batches")):
        return set(), False
    warnings = raw["buffer_service_domain_diagnostics"]["warnings"]
    if "unvalidated-workload-geometry-prices" in warnings and not modeled:
        return set(), False
    bound = set()
    for scope, operations in expected.items():
        if scope[0] not in ambiguous:
            bound.update(_exact_coverage(operations, exact[scope], estimates[scope]))
    return bound, bool(modeled)

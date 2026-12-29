"""Price the independently observed native FP32 blocked scan lowering."""

from math import fsum, log2


_TYPED = {
    "add": "arith.addf|tensor:f32,tensor:f32->tensor:f32",
    "select": "arith.select|tensor:i1,tensor:f32,tensor:f32->tensor:f32",
    "compare": "arith.cmpi|tensor:i32,tensor:i32->tensor:i1",
}


def _count(row, key, minimum=0):
    count = row[key]
    if type(count) is not int or count < minimum:
        raise ValueError(f"invalid normal scan {key}")
    return count


def scan_prices(row, profile, partitions, actual_shared):
    """Per-CTA service for one visit; controls and reuse are priced outside."""
    wave_size = profile["caps"]["wave_size"]
    if row["dtype"] != "f32" or wave_size != 64 or partitions < 1:
        raise ValueError("unsupported normal FP32 scan tariff")
    waves = _count(row, "physical_waves", 1)
    chunks = _count(row, "chunks_per_lane", 1)
    lanes = _count(row, "axis_lanes", 1)
    axis_waves = _count(row, "axis_warps", 1)
    scratch = _count(row, "scratch_bytes")
    stages = row["stages"]
    if not 1 <= lanes <= wave_size or lanes & (lanes - 1) or not 1 <= axis_waves <= waves:
        raise ValueError("invalid native scan wave ownership")
    cross_wave = axis_waves > 1
    expected = ("scan_warp_partial_store", "scan_all_warp_partials_load") if cross_wave else ()
    if (tuple(stage["phase"] for stage in stages) != expected
            or cross_wave != bool(scratch) or scratch > actual_shared):
        raise ValueError("scan phases disagree with native normal LDS")
    if cross_wave and _count(row, "parallel_rows_per_wave", 1) > 32:
        raise ValueError("unpriced scan LDS bank geometry")

    parts = {name: profile["typed_services"][key] for name, key in _TYPED.items()}
    if any(price["pipeline"] != "valu" for price in parts.values()):
        raise ValueError("invalid typed scan arithmetic price")
    alu, permute = (profile["wave"][op] for op in ("lane_alu", "ds_bpermute"))
    prefix = _count(row, "prefix_steps")
    if prefix != chunks * int(log2(lanes)):
        raise ValueError("scan prefix differs from wave geometry")
    shifts = _count(row, "carry_shifts")
    broadcasts = _count(row, "carry_broadcasts")
    adds = _count(row, "local_adds") + prefix + _count(row, "carry_adds")
    selects = prefix + _count(row, "carry_selects")
    compares = prefix + _count(row, "carry_compares")
    # Native shuffleUp builds, clamps and scales an indexed lane address.
    # Chunk carry uses the same up-shuffle plus a wave-indexed broadcast.
    indices = 4 * (prefix + shifts) + broadcasts
    addresses = fsum(stage["scalar_sites"] for stage in stages)
    exchanges = prefix + shifts + broadcasts
    counts = {"add": adds, "select": selects, "compare": compares}
    vector = fsum(counts[name] * wave_size / price["rate_elements_per_ns_cu"]
                  for name, price in parts.items()) * waves
    vector += indices * alu["issue_ns"] * waves / partitions
    shuffle = exchanges * permute["issue_ns"] * waves / partitions
    issue = vector + shuffle
    lds_issue, lds_ready = 0., 0.
    for index, stage in enumerate(stages):
        sites = _count(stage, "scalar_sites", 1)
        active = _count(stage, "active_warps_per_site", 1)
        direction = "read" if index else "write"
        if (stage["storage_bits"] != 32 or stage["kind"] != direction
                or sites != chunks * (axis_waves if index else 1)
                or stages[index]["vector_elements"] != 1 or active > waves):
            raise ValueError("invalid native scan scratch phase")
        # Dense 32-bit parallel-row addresses use distinct banks within
        # each half wave; repeated row addresses in one wave broadcast.
        cost = profile["lds"][direction, 4, 1]
        lds_issue += max(sites * active * cost["issue_ns"] / partitions,
                         stage["active_lane_bytes"] / profile["parameters"]["shared_bandwidth"])
        lds_ready += max(cost["completion_ns"], cost["issue_ns"]) + (sites - 1) * cost["issue_ns"]

    barrier = profile["parameters"]["barrier_latency"] if cross_wave else 0.
    hop = 4 * alu["completion_ns"] + permute["completion_ns"]
    latency = {name: price["latency_ns"] for name, price in parts.items()}
    prefix_ready = int(log2(lanes)) * (hop + fsum(latency.values()))
    local_ready = (_count(row, "local_adds") // chunks) * latency["add"]
    carry = _count(row, "carry_chain")
    carry_ready = (min(carry, _count(row, "carry_adds")) * latency["add"]
                   + min(carry, _count(row, "carry_selects")) * latency["select"]
                   + min(carry, shifts + broadcasts) * hop)
    ready = local_ready + prefix_ready + lds_ready + barrier + carry_ready
    # Serial scope includes address work, all potential shuffle chains
    # and one possible fence before reusing the scan scratch. The interval
    # is a schedule model for generic lowering, prior to LLVM folding.
    issue += lds_issue
    serial = fsum(counts[name] * latency[name] for name in counts)
    serial += exchanges * hop + addresses * alu["completion_ns"] + lds_ready + 2 * barrier
    return (dict(issue_ns=issue + barrier, dependency_ns=max(issue + barrier, ready), cta_barriers=0),
            dict(issue_ns=issue + barrier, dependency_ns=max(issue + barrier, ready, serial), cta_barriers=0))

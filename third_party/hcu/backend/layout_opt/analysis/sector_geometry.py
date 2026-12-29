"""Wave64 request geometry over the common, runtime-unknown pointer phases."""

from collections import Counter, defaultdict
from math import prod
import re


SECTORS = (32, 64, 128)


_BLOCKED_TENSOR = re.compile(
    r"tensor<((?:[1-9]\d*x)+)([bfi]+\d+), #ttg\.blocked<\{"
    r"sizePerThread = \[([\d, ]+)\], threadsPerWarp = \[([\d, ]+)\], "
    r"warpsPerCTA = \[([\d, ]+)\], order = \[([\d, ]+)\]\}>>"
)


def blocked_tensor(value, wave_count):
    # Integer layout fields are not exposed by the Python IR binding.
    match = _BLOCKED_TENSOR.fullmatch(str(value.get_type()))
    if match is None:
        return None
    dimensions, dtype, *dims = match.groups()
    shape = tuple(map(int, dimensions.rstrip("x").split("x")))
    per_lane, lanes, waves, order = (tuple(map(int, values.split(","))) for values in dims)
    if any(len(values) != len(shape) for values in (per_lane, lanes, waves, order)):
        return None
    if sorted(order) != list(range(len(shape))) or prod(lanes) != 64 or prod(waves) != wave_count:
        return None
    if any(value <= 0 for values in (per_lane, lanes, waves) for value in values):
        return None
    repeat = tuple(a * b * c for a, b, c in zip(per_lane, lanes, waves, strict=True))
    if any(size % period for size, period in zip(shape, repeat, strict=True)):
        return None  # An undersized tile can replicate the logical element.
    return shape, dtype, per_lane, lanes, waves, order, repeat


def scalar_store_geometry(module, work, width):
    """Expose unvectorized store ownership hidden by a packet-count tie.

    The address itself may depend on input data. Quantify the exposure
    under a common dense inner slice, without assuming a runtime stride,
    imposing a service price, or substituting for an exact sector trace.
    """
    receipts = [r for r in (work.get("projected_memory_request_bounds") or {}).get("operations", ())
                if r.get("kind") == "store"]
    if not any(r.get("data_dependent_address") is True for r in receipts):
        return []
    values = []

    def collect(op):
        name = op.get_name()
        if name in ("hcug.buffer_store", "tt.store"):
            values.append((name, op.get_operand(int(name == "tt.store"))))

    module.walk(collect)
    if len(values) != len(receipts):
        return []
    result = []
    for index, ((name, value), r) in enumerate(zip(values, receipts, strict=True)):
        if not (r.get("bound_available") is True and r.get("data_dependent_address") is True
                and r.get("control_region") and r.get("charged_wave_packets") == r.get("maximum_wave_issue_slots")
                and r.get("charged_payload_bytes") == r.get("maximum_payload_bytes")):
            continue
        layout = blocked_tensor(value, width)
        if not layout:
            continue
        shape, dtype, per_lane, lanes, _, order, _ = layout
        count = prod(shape)
        packets, payload, segment = (r.get(k) for k in
                                     ("charged_wave_packets", "charged_payload_bytes", "segment_bytes"))
        if (any(type(t) is not int or t <= 0 for t in (packets, payload, segment))
                or count != packets * 64 or count != r.get("maximum_element_request_slots")
                or payload % count or lanes[order[0]] != 64):
            continue
        unit = payload // count
        if unit > 16 or segment % unit or int(re.search(r"\d+$", dtype).group()) != unit * 8:
            continue
        step = per_lane[order[0]]
        # Distinct segments for lane offsets i * step * unit, once per
        # scalar instruction, with the segment origin at lane zero.
        segments = min(64, 1 + (63 * step * unit) // segment)
        result.append(dict(index=index, operation=name, region=r["control_region"], dtype=dtype, shape=list(shape),
                           axis=order[0], masked=r.get("has_ssa_mask"), packets=packets, segment_bytes=segment,
                           elements_per_lane=step, dense_segments_per_packet=segments))
    return result


def batch_sectors(access, sector):
    """Return counts indexed by the byte phase of the base within a sector."""
    atom = access["segment_bytes"]
    if sector % atom or not access.get("base_alignment_bytes"):
        raise ValueError("sector size not representable by the base segment grid")
    rows = access["batches"]
    if any("relative_segments" not in row for row in rows):
        return None
    width = sector // atom
    counts = {}
    for offset in range(0, sector, min(sector, access["base_alignment_bytes"])):
        if offset % atom:
            raise ValueError("base phase is finer than known segments")
        # Repeated sectors in different instructions still use separate requests.
        by_instruction = [{(index + offset//atom)//width for index in row["relative_segments"]}
                          for row in rows]
        counts[offset] = dict(requests=sum(map(len, by_instruction)),
                              unique=len(set().union(*by_instruction)))
    return counts


def weighted_count(node, nodes, trips):
    n = 1
    parent = node.get("parent")
    while parent is not None:
        if parent in trips:
            if trips[parent] is None:
                return None
            n *= trips[parent]
        parent = nodes[parent].get("parent")
    return n


def summarize(report):
    nodes = {n["id"]:n for n in report["nodes"]}
    values = {v["id"]:v for v in report["values"]}
    trips = {r["operation"]:r.get("trip_count") for r in report["execution_graph"]["loops"]}
    encoded = defaultdict(lambda:defaultdict(Counter))
    traffic = defaultdict(Counter)
    widths = Counter()
    unknown = Counter()
    scalars = Counter()
    for row in report["memory_accesses"]:
        node = nodes[row["operation"]]
        mode = node["memory_effect"]
        n = weighted_count(node,nodes,trips)
        if row.get("executed_in_scenario") is False:
            continue
        if n is None:
            unknown["unbound memory loop"] += 1
            continue
        type0 = values[node["inputs"][0]].get("type","")
        scalar = (node["operation"] in ("tt.load","tt.store") and type0.startswith("!tt.ptr<"))
        if scalar:
            scalars[(node["operation"],type0)] += n
            continue
        if not row["available"] or row.get("pointer_argument") is None or mode not in ("read","write"):
            unknown[mode+" "+row.get("reason","unknown root or effect")] += n
            continue
        root = row["pointer_argument"]
        sector_rows = {sector:batch_sectors(row, sector) for sector in SECTORS}
        if not all(sector_rows.values()):
            unknown[mode+" unresolved relative addresses"] += n
            continue
        for sector, phases in sector_rows.items():
            for phase, counts in phases.items():
                encoded[(mode,root)][sector][phase] += n*counts["requests"]
        width = row["element_bytes"]*row["vector_elements"]
        for batch in row["batches"]:
            lanes = batch["active_lanes"]
            if not lanes:
                continue
            stride = batch.get("relative_active_lane_stride_bytes")
            widths[(mode,width,stride,lanes)] += n
            traffic[mode]["packets"] += n
            traffic[mode]["payload"] += n*batch["unique_bytes"]
    phased = {f"{mode}:{root}":{str(size):{str(phase):v for phase,v in counts.items()}
                                 for size,counts in sectors.items()}
              for (mode,root),sectors in encoded.items()}
    return dict(phase_requests=phased,traffic=dict(traffic),unknown=dict(unknown),
                scalar_sites={f"{op} {ty}":count for (op,ty),count in scalars.items()},
                batch_widths=[dict(effect=op,bytes=width,lane_stride=stride,lanes=lanes,count=count)
                              for (op,width,stride,lanes),count in widths.items()])

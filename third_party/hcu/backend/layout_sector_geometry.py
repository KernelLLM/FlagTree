"""Wave64 request geometry over the common, runtime-unknown pointer phases."""

from collections import Counter, defaultdict


SECTORS = (32, 64, 128)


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

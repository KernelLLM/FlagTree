"""Physical key for a calibrated short-read and two-exchange TTGIR region."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json


PORTS = {0: "long_read", 1: "short_read", 2: "long_write"}
PACKET_FIELDS = (
    "register_group", "warp", "active_lanes", "active_element_slots",
    "relative_active_lane_stride_bytes", "unique_bytes", "covered_segments", "relative_segments",
)
REGION_OPERATIONS = frozenset((
    "builtin.module", "tt.func", "tt.return", "tt.load", "tt.store", "ttg.convert_layout",
    "tt.addptr", "tt.broadcast", "tt.expand_dims", "tt.get_program_id", "tt.make_range", "tt.splat",
    "arith.addf", "arith.addi", "arith.andi", "arith.cmpi", "arith.constant", "arith.divsi",
    "arith.extsi", "arith.extui", "arith.muli", "arith.remsi", "arith.select", "arith.subi", "arith.trunci",
))


def physical_digest(data):
    payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode()).hexdigest()


def scene(cta):
    return json.dumps(dict(schema="early-layout-scenario-v1", program_id=[cta, 0, 0],
                           loop_iterations=[], report_wave_stride=True))


def linear(point, shape):
    offset = 0
    for component, extent in zip(point, shape, strict=True):
        offset = offset * extent + component
    return offset


def owners(value):
    if not value["ownership_available"]:
        raise ValueError("incomplete physical ownership")
    slots = [(linear(row["coordinate"], value["shape"]), row["warp"], row["lane"], row["register"])
             for row in value["slots"] if row["in_bounds"]]
    copies = defaultdict(set)
    for offset, wave, lane, register in slots:
        copies[offset].add((wave, lane, register))
    return dict(shape=value["shape"], bits=value["element_bits"], owner_sha256=physical_digest(sorted(slots)),
                copies=dict(Counter(len(placements) for placements in copies.values())))


def describe(module, execution_context, group_ctas):
    """Return a key with exact element owners and access batches, or fail closed."""
    from triton._C.libtriton import hcu
    from .layout_analytic import STAGE

    ctas = (0, 1, group_ctas - 1, group_ctas)
    report = json.loads(hcu.analyze_early_layout(module, execution_context, STAGE, segment_bytes=16,
                                                 max_lane_access_bytes=16, scenario=scene(ctas[0])))
    if not (report["available"] and report["ownership_coordinates_exported"] and report["ownership_complete"]):
        raise ValueError("incomplete native ownership")
    values = {row["id"]: row for row in report["values"]}
    nodes = {row["id"]: row for row in report["nodes"]}
    for node in nodes.values():
        operation = node["operation"]
        if operation not in REGION_OPERATIONS or (node["region_count"] and operation not in {"tt.func", "builtin.module"}):
            raise ValueError("unpriced operation or control flow")
        expected = {"tt.load": "read", "tt.store": "write"}.get(operation, "none")
        if node["memory_effect"] != expected:
            raise ValueError("unpriced memory effect")
    scenes = [json.loads(hcu.early_sector_graph(module, execution_context, scene(cta))) for cta in ctas]
    if not all(row["available"] for row in scenes):
        raise ValueError("incomplete access geometry")

    memory = {row["operation"]: PORTS[row["pointer_argument"]] for row in scenes[0]["memory_accesses"]}
    if sorted(memory.values()) != sorted(PORTS.values()):
        raise ValueError("memory region has other accesses")
    add, = [row for row in nodes.values() if row["operation"] == "arith.addf"]
    exchanges = [row for row in nodes.values() if row["operation"] == "ttg.convert_layout"]
    if len(exchanges) != 2:
        raise ValueError("unpriced exchange count")
    tagged = {**memory, add["id"]: "add"}
    tagged.update({node["id"]: f"exchange_{i}" for i, node in enumerate(exchanges)})
    operations = {name: op for op, name in tagged.items()}
    long_read = nodes[operations["long_read"]]
    short_read = nodes[operations["short_read"]]
    store = nodes[operations["long_write"]]
    before, after = exchanges
    if long_read["operation"] != "tt.load" or short_read["operation"] != "tt.load" or store["operation"] != "tt.store":
        raise ValueError("unpriced memory operation")
    if (before["inputs"] != long_read["outputs"] or
        sorted(add["inputs"]) != sorted(before["outputs"] + short_read["outputs"]) or
        after["inputs"] != add["outputs"] or store["inputs"][1:2] != after["outputs"]):
        raise ValueError("unpriced path from reads to write")
    payloads = long_read["outputs"] + short_read["outputs"] + before["outputs"] + add["outputs"] + after["outputs"]
    if any(values[v].get("element_type") != "bf16" for v in payloads):
        raise ValueError("unpriced arithmetic type")
    dependencies = {}
    ports = {}
    graph = {row["id"]: row["producer"] for row in values.values() if "producer" in row}

    @lru_cache(maxsize=None)
    def ancestors(value):
        op = graph.get(value)
        if op is None:
            return frozenset()
        return frozenset.union(frozenset([op]), *(ancestors(i) for i in nodes[op]["inputs"]))

    for name in ("long_read", "short_read"):
        read = operations[name]
        rhs, = [v for v in add["inputs"] if read in ancestors(v)]
        deps = [n for n in sorted(ancestors(rhs)) if any(read in ancestors(v) for v in nodes[n]["inputs"])]
        dependencies[name] = [tagged.get(n, nodes[n]["operation"]) for n in deps]

    for op, name in tagged.items():
        node = nodes[op]
        payload = node["inputs"][1] if name == "long_write" else node["outputs"][0]
        record = dict(operation=node["operation"], **owners(values[payload]))
        if name.startswith("exchange"):
            motion = next(row for row in report["communication_requirements"] if row["operation"] == op)
            if not motion["available"]:
                raise ValueError("unproved exchange")
            record.update(source=owners(values[node["inputs"][0]]),
                          motion={k: v for k, v in motion.items() if k not in {"operation", "kind"}})
        if op in memory:
            access = []
            for cta, snapshot in zip(ctas, scenes, strict=True):
                port = next(row for row in snapshot["memory_accesses"] if row["operation"] == op)
                if not port["available"]:
                    raise ValueError("unproved memory access")
                access.append(dict(cta=cta, element_bytes=port["element_bytes"], vector_elements=port["vector_elements"],
                                   wave_packets=[{field: packet.get(field) for field in PACKET_FIELDS}
                                                 for packet in port["batches"]]))
            record["access"] = access
        ports[name] = record
    return dict(order=[tagged[i] for i in sorted(tagged)], dependencies=dependencies, ports=ports,
                hardware=dict(warp_size=report["wave_size"], cta_waves=report["num_warps"]))

"""Physical SSA identity of a supported ordinary dual paged-transfer region."""

from collections import Counter
from functools import cache
from hashlib import sha256
import json
import re


REGION_COUNTS = {"builtin.module": 1, "tt.func": 1, "tt.reduce": 2}
PORTS = ("bulk_read", "row_read", "bulk_write", "row_write", "page_map", "prefix")
PORT_COUNTS = dict(bulk_read=1, row_read=1, bulk_write=1, row_write=1, page_map=2, prefix=8)
COMMUTATIVE = {"arith.addi", "arith.muli", "arith.andi", "arith.maxsi", "arith.minsi"}
OPERATIONS = {*REGION_COUNTS, *COMMUTATIVE, "arith.constant", "arith.select", "arith.cmpi", "arith.divsi",
              "arith.remsi", "arith.extsi", "arith.trunci", "arith.subi", "tt.get_program_id", "tt.make_range", "tt.broadcast",
              "tt.expand_dims", "tt.splat", "ttg.convert_layout", "tt.reduce.return", "tt.return",
              "hcug.buffer_load", "hcug.buffer_store"}
MEMORY = re.compile(r"(?m)^\s*(?:%[\w.]+ = )?hcug\.buffer_(?:load|store) (.*?) : ")
CONSTANT = re.compile(r"(?m)^\s*%[\w.]+ = arith\.constant (.*?) : ")
AXIS = re.compile(r"(?m)^\s*%[\w.]+ = tt\.get_program_id ([xyz]) : i32$")
COMPARE = re.compile(r"(?m)^\s*%[\w.]+ = arith\.cmpi (\w+),")
SMALL_LOAD_HINT = " {hcug.buffer_load_from_small_tensor}"


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def describe(module, execution, native, stage):
    """Extract typed ports, ordered memories, closed SSA, and all tensor owners."""
    text = module.str_nodebug()
    if (text.count("hcug.buffer_") < 14 or text.count('"tt.reduce"(') != 2
            or text.count("arith.divsi ") != 2 or text.count("arith.remsi ") != 2
            or module.get_int_attr("ttg.num-ctas") != 1):
        raise ValueError("ordinary suffix is not a supported dual transfer")
    launches = MEMORY.findall(text)
    if len(launches) != 14 or any("{" in line.removesuffix(SMALL_LOAD_HINT) for line in launches):
        raise ValueError("unsupported memory modifiers")
    raw = json.loads(native.analyze_early_layout(module, execution, stage, segment_bytes=16, max_lane_access_bytes=16))
    if (not raw["available"] or not raw["ownership_complete"] or raw["wave_size"] != 64
            or raw["target"] != "hip:gfx936"):
        raise ValueError("native ordinary ownership unavailable")
    nodes = {row["id"]: row for row in raw["nodes"]}
    values = {row["id"]: row for row in raw["values"]}
    inventory = Counter(node["operation"] for node in nodes.values())
    if (set(inventory) - OPERATIONS or any(inventory[name] != count for name, count in REGION_COUNTS.items())
            or any(node["region_count"] != int(node["operation"] in REGION_COUNTS) for node in nodes.values())):
        raise ValueError("unsupported operation or region")
    extra = {}
    for name, pattern in (("arith.constant", CONSTANT), ("tt.get_program_id", AXIS), ("arith.cmpi", COMPARE)):
        extra.update(zip((ref for ref,node in nodes.items() if node["operation"] == name), pattern.findall(text), strict=True))

    for node in (node for node in nodes.values() if node["operation"] == "tt.reduce"):
        [block] = [block for block in raw["blocks"] if block["parent_operation"] == node["id"]]
        [combiner, ret] = [nodes[op] for op in block["operations"]]
        if (combiner["operation"] != "arith.maxsi" or sorted(combiner["inputs"]) != sorted(block["arguments"])
                or ret["operation"] != "tt.reduce.return" or ret["inputs"] != combiner["outputs"]):
            raise ValueError("unmatched reduction combiner")

    @cache
    def owner(value_type):
        row = next(value for value in values.values() if value["type"] == value_type)
        slots = [(item["coordinate"], item["warp"], item["lane"], item["register"]) for item in row.get("slots", ())
                 if item["in_bounds"]]
        if not slots or not row["ownership_available"]:
            raise ValueError("missing logical coordinate owners")
        return digest(sorted(slots))

    @cache
    def typed(value):
        row = values[value]
        if "shape" not in row:
            return row["type"]
        return row["shape"], row["element_type"], owner(row["type"])

    memory = {}
    for ref, node in nodes.items():
        name = node["operation"]
        if name not in ("hcug.buffer_load", "hcug.buffer_store"):
            continue
        read = name == "hcug.buffer_load"
        ptr = values[node["inputs"][0 if read else 1]]
        expected = {"!tt.ptr<i8>", "!tt.ptr<i32>", "!tt.ptr<f32>"}
        if ptr["type"] not in expected or ptr.get("owner_operation") not in nodes or nodes[ptr["owner_operation"]]["operation"] != "tt.func":
            raise ValueError("unmatched memory pointer root")
        role = PORTS[ptr["block_argument"]]
        if read != (role not in ("bulk_write", "row_write")) or len(node["inputs"]) != (3 if read else 4):
            raise ValueError("unmatched masked memory operation")
        payload = node["outputs"][0] if read else node["inputs"][0]
        memory[ref] = dict(role=role, payload=typed(payload), effect=node["memory_effect"])
    if Counter(row["role"] for row in memory.values()) != PORT_COUNTS:
        raise ValueError("unmatched memory ports")

    producer = {value: ref for ref,node in nodes.items() for value in node["outputs"]}

    @cache
    def ancestors(op):
        return frozenset((op,)).union(*(ancestors(producer[value]) for value in nodes[op]["inputs"] if value in producer))

    @cache
    def topology(op):
        row = nodes[op]
        name = row["operation"]
        operands = [(typed(value), topology(producer[value]) if value in producer else ("arg", values[value]["block_argument"]))
                    for value in row["inputs"]]
        if name in COMMUTATIVE:
            operands.sort(key=digest)
        return digest((name, memory.get(op), operands, [typed(value) for value in row["outputs"]],
                       row["integer_attributes"], extra.get(op)))

    terminal = [op for op, row in memory.items() if row["effect"] == "write"]
    reachable = frozenset.union(*(ancestors(op) for op in terminal))
    if any(node["operation"] not in ("builtin.module", "tt.func", "tt.return")
           and nodes.get(node.get("parent"), {}).get("operation") != "tt.reduce"
           and op not in reachable for op, node in nodes.items()):
        raise ValueError("operations outside the two priced SSA roots")
    return dict(ordered_memory=[{**row, "dag": topology(op)} for op, row in memory.items()],
                exchanges=[{key: value for key, value in item.items() if key not in ("operation", "kind")}
                           for item in raw["communication_requirements"]],
                operation_inventory=dict(inventory), terminal=[topology(op) for op in terminal])

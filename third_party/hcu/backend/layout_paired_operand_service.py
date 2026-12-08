"""Matched independent prices for a dependency-carrying aligned matrix loop."""

from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median


POLICY = "keyed-paired-operand-service-v1"
PRICE_SHA256 = "8b0cea19d94b50a7985d4a13e47d0d6293d6376420a084694b2d37a773502410"
PRICE_FILE = Path(__file__).with_name("layout_prices") / "gfx936_paired_operand_service.json"
OP = re.compile(r"(%[\w.]+) = (\S+) (.*)")
VALUE = re.compile(r"%[\w.]+")
OPTIONS = {
    "arch": "gfx936",
    "num_stages": 1,
    "waves_per_eu": 1,
    "num_ctas": 1,
    "matrix_instr_nonkdim": 0,
    "mmac_layout_force": -1,
    "kpack": 1,
    "enable_fp_fusion": True,
    "async_copy_use_single_buffer": True,
    "schedule_hint": "none",
    "sched_latency": "none",
    "debug": False,
    "sanitize_overflow": True,
}
TRANSPORT = {"ttg.convert_layout", "ttg.local_alloc", "ttg.local_load"}


@lru_cache(maxsize=1)
def profile():
    payload = PRICE_FILE.read_bytes()
    # The sealed export used CRLF. Preserve its identity in an LF checkout.
    source_bytes = payload.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if sha256(source_bytes).hexdigest() != PRICE_SHA256:
        raise ValueError("independent paired service profile hash mismatch")
    data = json.loads(payload)
    if (data["schema"] != "gfx936-aligned-paired-operand-service-v1"
            or data["endpoint"] != "incremental_ns_per_grid_trip"
            or data["trip_pair"] != [32, 128] or len(data["raw_sha256"]) != 3):
        raise ValueError("independent paired service profile contract mismatch")
    for key, graph in data["regions"].items():
        if sha256(json.dumps(graph, separators=(",", ":")).encode()).hexdigest() != key:
            raise ValueError("independent paired service graph hash mismatch")
        table = data["prices"][key]
        if (len(table) != len(data["grids"])
                or any(len(row) != len(data["valid_rows"]) for row in table)
                or any(len(cell) != 3 or any(not math.isfinite(ns) or ns <= 0 for ns in cell)
                       for row in table for cell in row)):
            raise ValueError("independent paired service table is incomplete")
    return data


def geometry(options, contract, binding):
    if any(getattr(options, key, None) != val for key, val in OPTIONS.items()):
        raise ValueError("compiler options differ from independent paired service calibration")
    if (contract["keys"] != 8 or contract["topk"] != 2 or contract["column_tiles"] != 16
            or contract["tile_rows"] != 16 or contract["weight_bytes"] != 8 * 1024**2
            or contract["trips"] != 128):
        raise ValueError("unpriced independent paired service geometry")
    arguments = {a["index"]: a.get("tensor", {}) for a in binding["arguments"]}
    lhs, rhs = arguments[0], arguments[1]
    if (lhs["shape"] != [contract["tokens"], 4096] or rhs["shape"] != [8, 1024, 4096]
            or lhs["strides"] != [4096, 1] or rhs["strides"] != [4194304, 4096, 1]
            or lhs["element_bytes"] != rhs["element_bytes"] or lhs["element_bytes"] != 2):
        raise ValueError("unpriced operand address geometry")


def depth_alignment(definitions, constants, initial):
    """Prove one unit depth ramp plus offsets divisible by at least 8 BF16 elements."""
    @lru_cache(maxsize=None)
    def form(value):
        if value in constants:
            return abs(constants[value]), 0
        entries = definitions.get(value, ())
        if len(entries) != 1:
            return 1, 0
        definition, = entries
        kind, _, rest = definition.partition(" ")
        if kind == "tt.make_range":
            return (0, 1) if rest.startswith("{end = 32 : i32, start = 0 : i32}") else (1, 0)
        if kind == "arith.constant":
            scalar = re.match(r"(?:dense<)?(-?\d+)(?:>| )", rest)
            return (abs(int(scalar[1])), 0) if scalar else (1, 0)
        args = VALUE.findall(rest.partition(" : ")[0])
        if kind in ("arith.extsi", "arith.trunci", "tt.expand_dims", "tt.splat", "tt.broadcast"):
            return form(args[0])
        if kind in ("arith.addi", "arith.subi", "arith.muli"):
            lhs, rhs = (form(arg) for arg in args)
            if kind == "arith.muli":
                return (lhs[0] * rhs[0], 0) if lhs[1] == rhs[1] == 0 else (1, 0)
            return math.gcd(lhs[0], rhs[0]), lhs[1] + (-rhs[1] if kind == "arith.subi" else rhs[1])
        return 1, 0

    multiple, ramps = form(initial)
    return ramps == 1 and multiple % 8 == 0


def checked_signature(text, definitions, binding):
    attributes = next((line for line in text.splitlines() if line.startswith("module attributes ")), "")
    if any(value not in attributes for value in ('ttg.target = "hip:gfx936"',
                                                 '"ttg.threads-per-warp" = 64 : i32',
                                                 '"ttg.num-ctas" = 1 : i32')):
        raise ValueError("normal TTGIR target, wave size or CTA cluster is unpriced")
    header, rest = text.split(" = scf.for ", 1)
    body, tail = rest.split("scf.yield ", 1)
    induction, *lines = body.splitlines()
    declaration = header.split("tt.func public", 1)[1].splitlines()[0]
    for index in (0, 1):
        pattern = rf"%arg{index}: !tt.ptr<bf16> \{{[^}}]*tt.divisibility = 16 : i32(?:,|\}})"
        if not re.search(pattern, declaration):
            raise ValueError("aligned BF16 stream has no 16-byte argument proof")
    carry = re.findall(r"(%arg\d+) = (%[^ ,)]+)", induction.partition("iter_args")[2])
    operations = [OP.fullmatch(line.strip()) for line in lines if line.strip()]
    if len(carry) != 3 or len(operations) < 5 or any(item is None for item in operations):
        raise ValueError("unpriced loop-carried operands")
    _, lhs_kind, lhs_load = operations[0].groups()
    _, rhs_kind, rhs_load = operations[1].groups()
    lhs_match = re.match(r"%arg0\[(%arg\d+)\], %[\w.]+ \{hcug.buffer_load_from_small_tensor\} :", lhs_load)
    rhs_match = re.match(r"%arg1\[(%arg\d+)\] \{hcug.buffer_load_from_small_tensor\} :", rhs_load)
    dot_result, kind, raw = operations[-3].groups()
    references = VALUE.findall(raw.partition(" : ")[0])
    if (lhs_kind != rhs_kind or lhs_kind != "hcug.buffer_load"
            or not lhs_match or not rhs_match or kind != "tt.dot" or len(references) != 3):
        raise ValueError("masked row stream and dense keyed stream must use carried tile offsets")
    lhs_offset, rhs_offset, accumulator = lhs_match[1], rhs_match[1], references[2]
    if {lhs_offset, rhs_offset, accumulator} != set(dict(carry)):
        raise ValueError("paired operand address and dot do not use the expected carries")
    carries = dict(carry)
    constants = {f'%arg{row["index"]}': row["value"] for row in binding["arguments"] if row["kind"] == "integer"}
    if not all(depth_alignment(definitions, constants, carries[offset]) for offset in (lhs_offset, rhs_offset)):
        raise ValueError("cannot prove aligned initial addresses and unit depth ramps for both streams")
    init, = definitions[carries[accumulator]]
    if not re.match(r"arith.constant dense<0\.0+e\+00> : tensor<16x64xf32, ", init):
        raise ValueError("independent paired service requires zero-initialized accumulation")
    operands = {operations[0][1]: "lhs", operations[1][1]: "rhs"}
    for operation in operations[2:-3]:
        name, kind, raw = operation.groups()
        refs = VALUE.findall(raw.partition(" : ")[0])
        if len(refs) != 1 or refs[0] not in operands or kind not in TRANSPORT:
            raise ValueError("paired operand transport graph has an extra dependency")
        producer = next(item[2] for item in operations if item[1] == refs[0])
        if ((kind == "ttg.local_load") != (producer == "ttg.local_alloc")
                or (kind in {"ttg.local_alloc", "ttg.convert_layout"} and producer != "hcug.buffer_load")):
            raise ValueError("unpriced operand transport chain")
        operands[name] = operands[refs[0]]
    if [operands.get(ref) for ref in references[:2]] != ["lhs", "rhs"]:
        raise ValueError("paired streams do not feed the same carried dot")
    advances = {}
    for operation in operations[-2:]:
        name, kind, raw = operation.groups()
        refs = VALUE.findall(raw.partition(" : ")[0])
        if kind != "arith.addi" or len(refs) != 2 or refs[0] not in (lhs_offset, rhs_offset):
            raise ValueError("loop does not advance each operand exactly once")
        step, = definitions[refs[1]]
        if not step.startswith("arith.constant dense<32> : tensor<"):
            raise ValueError("operand step differs from the calibrated contiguous depth tile")
        advances[refs[0]] = name
    if advances.keys() != {lhs_offset, rhs_offset}:
        raise ValueError("loop does not advance both operand streams")
    yielded = advances | {accumulator: dot_result}
    if VALUE.findall(tail.splitlines()[0].partition(" : ")[0]) != [yielded[var] for var, _ in carry]:
        raise ValueError("paired loop yield differs from the calibrated carry graph")
    definitions_by_name = dict(re.findall(r"^(#\w+) = (.*)", text, re.M))
    graph = [
        (item[2], re.sub(r"#\w+", lambda match: definitions_by_name.get(match[0], match[0]),
                         item[3].split(" : ", 1)[1].strip()))
        for item in operations[:-2]
    ]
    return sha256(json.dumps(graph, separators=(",", ":")).encode()).hexdigest()


def bracket(value, anchors):
    if not anchors[0] <= value <= anchors[-1]:
        raise ValueError("workload is outside the independent calibration")
    lo = max(index for index, anchor in enumerate(anchors) if anchor <= value)
    hi = min(index for index, anchor in enumerate(anchors) if anchor >= value)
    if lo == hi:
        return [(lo, 1.)]
    fraction = (value - anchors[lo]) / (anchors[hi] - anchors[lo])
    return [(lo, 1. - fraction), (hi, fraction)]


def score(record, signature, data):
    """Replace the internal loop service once, retaining its device demand."""
    work = record["distribution"]["balanced"]
    original = record["models"]["balanced"]
    trips = record["contract"]["trips"]
    phases = original["phases"]
    if len(phases) != 4 or phases[2]["trips"] != trips:
        raise ValueError("cannot separate the paired matrix loop service")
    rates = data["prices"].get(signature)
    if rates is None:
        raise ValueError("physical aligned operand signature is unpriced")
    grids = bracket(work["active_ctas"], data["grids"])
    rows = bracket(work["real_rows_per_active_cta"], data["valid_rows"])
    outside = sum(max(phases[index]["issue_ns"], phases[index]["dependency_ns"]) for index in (0, 1, 3))
    targets = []
    loop_ns = []
    for process in range(3):
        rate = 0.
        for grid, grid_probability in grids:
            for row, row_probability in rows:
                rate += grid_probability * row_probability * rates[grid][row][process]
        loop_ns.append(rate * trips)
        targets.append(max(outside + loop_ns[-1], original["first_service_ns"]))
    return dict(signature=signature, predicted_ns=median(targets), process_ns=targets,
                paired_loop_process_ns=loop_ns, outside_ns=outside,
                first_service_ns=original["first_service_ns"])


def pick(rows, default, time):
    # Within a single physical signature preserve the genuine default and
    # then low trial in the declared 1% resolution band.
    representatives = []
    for signature in sorted({row["paired_service"]["signature"] for row in rows}):
        group = [row for row in rows if row["paired_service"]["signature"] == signature]
        low = min(time(row) for row in group)
        close = [row for row in group if time(row) <= low * 1.01]
        representatives.append(default if any(row is default for row in close) else min(
            close, key=lambda row: (row["t"], row["normal_sha256"])))
    candidate = min(representatives, key=lambda row: (time(row), row is not default, row["normal_sha256"]))
    baseline = time(default)
    gain = baseline / time(candidate)
    accepted = gain > 1.10
    selected = candidate if accepted else default
    return dict(w=selected["w"], t=selected["t"], normal=selected["normal_sha256"], gain=gain,
                picked_gain=baseline / time(selected), selected_ns=time(selected), default_ns=baseline,
                selected=accepted)


def summarize(rows, default):
    picked = pick(rows, default, lambda row: row["paired_service"]["predicted_ns"])
    processes = [
        pick(rows, default, lambda row: row["paired_service"]["process_ns"][process])
        for process in range(3)
    ]
    return dict(picked, independent_processes=[[row["w"], row["t"]] for row in processes])

"""Physical SSA and affine access matching for dual-recurrence service points."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
import re


@dataclass(frozen=True)
class PhysicalPoint:
    """One compiled recurrence, tensor ownership, and launch contract."""

    arch: str
    rows: int
    tile: int
    pitch: int
    active_columns: int
    wave_size: int
    elements_per_lane: int
    pointer_alignment: int
    cta_groups: int
    pipeline_depth: int
    waves_per_execution_unit: int
    fp_fusion: bool
    flush_denorm: bool


def from_region(region, options):
    """Use this only after matching SSA, layout ownership, and affine bounds."""
    if not (region["dual_feedback"] and region["shared_max_then_exp_edges"]
            and region["tail_math_is_full_tile"] and region["dtype"] == "bf16"
            and region["state_dtype"] == "f32" and region["logical_dims"] == 1 and region["spt"] == 1):
        return None
    return PhysicalPoint(options["arch"], region["vertex_grid_rows"], region["tile"], region["row_pitch_elements"],
                         region["affine_column_bound"], region["lanes_per_issue"], region["elements_owned_per_lane"],
                         region["aligned_bytes"], options["num_ctas"], options["num_stages"], options["waves_per_eu"],
                         options["enable_fp_fusion"], options["allow_flush_denorm"])


VARIABLE = r"%[\w]+(?:#\d+)?"
LOOP = re.compile(
    rf"^(?P<indent>\s*)(?P<result>{VARIABLE}):2 = scf\.for (?P<index>{VARIABLE}) = "
    rf"(?P<lower>{VARIABLE}) to (?P<upper>{VARIABLE}) step (?P<step>{VARIABLE}) "
    rf"iter_args\((?P<m>{VARIABLE}) = (?P<m0>{VARIABLE}), (?P<s>{VARIABLE}) = (?P<s0>{VARIABLE})\)"
    r"[^\n]*\n(?P<body>.*?^\s*scf\.yield [^\n]+\n)^    \}\n", re.S | re.M)
TYPED_LAYOUT = re.compile(r"#blocked = #ttg\.blocked<\{sizePerThread = \[([\d, ]+)\], threadsPerWarp = \[([\d, ]+)\], warpsPerCTA = \[([\d, ]+)\], order = \[([\d, ]+)\]\}>")
LABEL_OVERRIDE = re.compile(r"wave_score_value = -?\d+ : i64")


def match_region(text, binding):
    """Return the one supported graph and launch-invariant ownership fields."""
    found = list(LOOP.finditer(text))
    if len(found) != 1:
        raise ValueError("expected one two-result loop")
    match, = found
    compiled = TYPED_LAYOUT.search(text)
    if compiled is None:
        raise ValueError("no supported blocked ownership")
    spt, lanes, waves, order = [tuple(map(int, group.split(","))) for group in compiled.groups()]
    if spt not in ((1,), (1,1)) or lanes not in ((64,), (64,1)) or sorted(order) != list(range(len(lanes))):
        raise ValueError("lane ownership differs")
    if waves[1:] not in ((), (1,)):
        raise ValueError("second axis has real wave work")
    declarations = dict(re.findall(rf"^\s*({VARIABLE}) = ([^\n]+)$", match["body"], re.M))
    ordinary_task_counts = {"hcug.buffer_load": 1, "arith.extf": 1, "arith.maxnumf": 1,
                            "arith.subf": 2, "math.exp": 2, "arith.mulf": 1, "arith.addf": 1}
    address_ops = {"tt.splat", "tt.expand_dims", "arith.addi", "arith.extsi", "arith.trunci", "arith.cmpi"}
    observed = Counter(body.split(" ",1)[0] for body in declarations.values())
    if (len(declarations) != len(match["body"].strip().splitlines())-1
            or observed.keys() - ordinary_task_counts.keys() - address_ops
            or any(observed[op] != expected for op,expected in ordinary_task_counts.items())
            or "fastmath" in match["body"]):
        raise ValueError(f"unmatched recurrence operation inventory: {dict(observed)}")
    program = dict(re.findall(rf"^\s*({VARIABLE}) = ([^\n]+)$", text[:match.start()], re.M))
    program.update(declarations)

    def operands(value, op, count):
        head, args = declarations[value].split(" ", 1)
        values = re.findall(VARIABLE, args.split(" : ", 1)[0])
        if head != op or len(values) != count:
            raise ValueError(f"{value} differs from {op} dependency contract")
        return values

    m, s = match["m"], match["s"]
    new_m, new_s = re.findall(VARIABLE, match["body"].split("scf.yield ", 1)[1].split(" : ")[0])
    old_m, f = operands(new_m, "arith.maxnumf", 2)
    weight, contribution = operands(new_s, "arith.addf", 2)
    old_s, discount = operands(weight, "arith.mulf", 2)
    new_delta, = operands(contribution, "math.exp", 1)
    old_delta, = operands(discount, "math.exp", 1)
    measured, pivot = operands(new_delta, "arith.subf", 2)
    state, reference = operands(old_delta, "arith.subf", 2)
    if (old_m, old_s, measured, pivot, state, reference) != (m, s, f, new_m, m, new_m):
        raise ValueError("recurrence graph differs")
    loaded, = operands(f, "arith.extf", 1)
    pointer, address, active, inactive = operands(loaded, "hcug.buffer_load", 4)
    if not re.search(r"tensor<1024x(?:1x)?bf16, #blocked>", declarations[loaded]):
        raise ValueError("read tensor extent or scalar type differs")
    compared, limit = operands(active, "arith.cmpi", 2)
    operands(address, "arith.trunci", 1)
    if not declarations[active].startswith("arith.cmpi slt, "):
        raise ValueError("mask is not the signed legal-column bound")
    if not re.search(rf"{re.escape(inactive)} = arith\.constant dense<0xFF80>", text):
        raise ValueError("masked arithmetic filler differs")
    if not re.search(rf"{re.escape(pointer)}: !tt\.ptr<bf16> \{{tt\.divisibility = 16 : i32", text):
        raise ValueError("pointer proof differs")
    if not re.search(rf"{re.escape(match['step'])} = arith\.constant 1024 : i32", text):
        raise ValueError("tile step differs")
    if not re.search(rf"{re.escape(match['lower'])} = arith\.constant 0 : i32", text):
        raise ValueError("nonzero starting offset")
    if any(not re.search(rf"{re.escape(match[state])} = arith\.constant dense<0\.000000e\+00>", text)
           for state in ("m0","s0")):
        raise ValueError("initial recurrence states are not the measured constants")
    if not re.search(r'"ttg.num-ctas" = 1 : i32,.*ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64', text):
        raise ValueError("launch geometry differs")
    indexed = {f"%arg{entry['index']}": entry for entry in binding["arguments"]}
    tensor = indexed[pointer]["tensor"]
    rows, columns = tensor["shape"]
    if (tensor["element_bytes"] != 2 or tensor["strides"] != [columns,1]
            or binding["grid"] != [1,rows,1] or rows*columns+1023 > 2**31-1):
        raise ValueError("non-matching launch or row address contract")

    @cache
    def affine(value):
        """(constant, row coefficient, loop-column coefficient, lane coefficient)."""
        if value == match["index"]:
            return 0,0,1,0
        if value in indexed:
            return indexed[value]["value"],0,0,0
        op, text = program[value].split(" ", 1)
        inputs = re.findall(VARIABLE, text.split(" : ", 1)[0])
        if op == "arith.constant":
            return int(text.split(" ", 1)[0]),0,0,0
        if op == "tt.get_program_id":
            return 0,int(text.startswith("y ")),0,0
        if op == "tt.make_range" and text.startswith("{end = 1024 : i32, start = 0 : i32}"):
            return 0,0,0,1
        if op in ("arith.extsi", "arith.trunci", "tt.splat", "tt.expand_dims"):
            source, = inputs
            return affine(source)
        if op in ("arith.addi", "arith.muli"):
            left, right = map(affine, inputs)
            if op == "arith.addi":
                return tuple(a+b for a,b in zip(left,right,strict=True))
            if not any(right[1:]):
                return tuple(a*right[0] for a in left)
            if not any(left[1:]):
                return tuple(left[0]*b for b in right)
        raise ValueError(f"unsupported affine expression {op}")

    if (affine(limit) != (columns,0,0,0) or affine(match["upper"]) != affine(limit)
            or affine(compared) != (0,0,1,1) or affine(address) != (0,columns,1,1)):
        raise ValueError("load address, induction, or exact tail coverage differs")
    return match, dict(dtype="bf16", state_dtype="f32", tile=1024, logical_dims=1, spt=spt[0],
                       lanes_per_issue=lanes[0], participating_waves=waves[0]*lanes[0]//64,
                       elements_owned_per_lane=1024//(waves[0]*lanes[0]), aligned_bytes=16,
                       dual_feedback=True, shared_max_then_exp_edges=True, tail_math_is_full_tile=True,
                       affine_column_bound=columns, row_pitch_elements=columns, vertex_grid_rows=rows,
                       source_value=pointer)


def without_region(text, match):
    start = match.start()
    end = match.end()
    remainder = text[:start] + "\n" + text[end:]
    for index, initial in enumerate((match["m0"], match["s0"])):
        remainder = remainder.replace(match["result"] + f"#{index}", initial)
    assert match["result"] + "#" not in remainder
    return remainder


def without_indexed_fetch(text):
    """Lower work arm for unknown label. The original buffer read stays in actual IR."""
    vector_fetch = re.compile(rf"^(    {VARIABLE} = )hcug\.buffer_load {VARIABLE}\[[^\n]+?( : tensor<1xbf16,[^\n]+)$", re.M)
    text, count = vector_fetch.subn(r"\1arith.constant dense<0.0>\2", text)
    if count != 1:
        raise ValueError("unsupported indirect fetch")
    return text

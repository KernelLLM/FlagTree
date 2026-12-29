"""Check the fixed 64x64 FP32 TTGIR subset supported by the C550 estimator.

The input must already be legal TTGIR. This checker recognizes the printed
forms of the supported layouts, address expressions and value chains. The
caller is responsible for the actual grid, buffer alignment and device.
"""

import re

PARSE_ERRORS = (ValueError, KeyError, TypeError, IndexError, AttributeError, StopIteration)

_TILE = 64
_SSA = re.compile(r"%[\w.]+")
_BLOCKED = re.compile(r"#blocked=#ttg.blocked<\{sizePerThread=\[1,(\d+)\],"
                      r"threadsPerWarp=\[(\d+),(\d+)\],warpsPerCTA=\[(\d+),(\d+)\],"
                      r"order=\[1,0\]\}>")
_BINARY = {
    "arith.addi": "+",
    "arith.subi": "-",
    "arith.muli": "*",
    "arith.divui": "//",
    "arith.andi": "&",
    "arith.addf": "+f",
    "arith.subf": "-f",
    "arith.mulf": "*f",
    "arith.divf": "/f",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _statements(text):
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith(("//", "#loc")):
            continue
        # Function arguments can have inline locations between declarations.
        if "tt.func " not in line:
            line = re.sub(r"\s+loc\(.*$", "", line)
        yield line


def _geometry(lines):
    raw = "".join("".join(lines).split())
    require(
        raw.count("tt.func") == raw.count("tt.return") == raw.count("ttg.blocked<") == 1,
        "requires one function and one mapping",
    )
    for key, value in (("num-warps", 4), ("threads-per-warp", 64), ("num-ctas", 1)):
        require(f'"ttg.{key}"={value}:' in raw, "CTA geometry")
    args = re.findall(r"(%[\w.]+):!tt.ptr<f32>\{tt.divisibility=(\d+):", raw)
    require([d for _, d in args] == ["1", "16"], "FP32 input/output pointer promises")
    layouts = _BLOCKED.findall(raw)
    require(len(layouts) == 1, "mapping format")
    v, tr, tc, wr, wc = map(int, layouts[0])
    require((v, tr, tc) in {(2, 16, 4), (2, 8, 8), (4, 16, 4)}, "thread mapping")
    require((wr, wc) in {(4, 1), (2, 2), (1, 4)}, "warp mapping")
    tiles = set(re.findall(r"tensor<(\d+)x(\d+)x!tt.ptr<f32>,#blocked>", raw))
    require(tiles == {("64", "64")}, "requires 64x64 FP32 tile")
    return [name for name, _ in args], v, tr, tc, wr, wc


def _reduction(lines, operand):
    """Consume a single-combiner reduction region from the statement stream."""
    params = next(lines)
    names = _SSA.findall(params)
    require(params.startswith("^bb") and len(names) == 2, "reduction arguments")
    lhs, rhs = next(lines).split(" = ", 1)
    op = rhs.split()[0]
    require(
        op in ("arith.maximumf", "arith.addf") and _SSA.findall(rhs) == names,
        "unsupported reduction combiner",
    )
    end = next(lines)
    require(end.startswith("tt.reduce.return ") and _SSA.findall(end) == [lhs], "reduction result")
    axis = re.match(r"}\)\s*\{axis\s*=\s*([01])\s*:", next(lines))
    require(axis is not None, "reduction axis")
    return ("sum" if op == "arith.addf" else "max", int(axis[1]), operand)


def _constant(head, expr):
    if "xf32" in expr:
        return float(re.fullmatch(r"arith.constant dense<([^>]+)>", head)[1])
    require("i32" in expr, "index type")
    return int(re.fullmatch(r"arith.constant (?:dense<)?(\d+)>?", head)[1])


def _value_chain(lines, args):
    """Resolve SSA references into expressions and record synchronization order."""
    env = dict(zip(args, ("input", "output")))
    events = []
    count = 0
    stream = iter(lines)
    for line in stream:
        if line.startswith(("#blocked =", "tt.func ", "module ", "tt.return", "}")):
            continue
        if line == "gpu.barrier":
            events.append("barrier")
            continue
        if line.startswith("tt.store "):
            operands = line.split(":", 1)[0].split(None, 1)[1].replace(" ", "").split(",")
            require(len(operands) == 2, "masked or annotated store")
            destination, result = (env[name] for name in operands)
            events.append("store")
            continue

        require(line.startswith("%") and " = " in line, "unsupported statement")
        count += 1
        require(count <= 80, "expression budget exceeded")
        name, expr = line.split(" = ", 1)
        require(name not in env, "redefined SSA value")
        head = expr.split(":", 1)[0].strip()
        op = head.split()[0]
        refs = _SSA.findall(head)
        values = [env[ref] for ref in refs]

        if op == "arith.constant":
            value = _constant(head, expr)
        elif op == "tt.get_program_id":
            require(head == "tt.get_program_id x", "expected x program id")
            value = "pid"
        elif op == "tt.make_range":
            dim = int(re.search(r"dim = ([01])", expr)[1])
            require("start = 0" in expr and int(re.search(r"end = (\d+)", expr)[1]) == _TILE, "range extent")
            value = ("col", "row")[dim]
        elif op in ("tt.expand_dims", "tt.broadcast", "tt.splat"):
            # Preserve value views for the reduction checks. Index views do
            # not change the symbolic row-major address expression.
            value, = values
            if "xf32" in expr:
                if op == "tt.expand_dims":
                    value = ("expand", int(re.search(r"axis = ([01])", expr)[1]), value)
                else:
                    value = (op, value)
        elif op == "tt.addptr":
            base, offset = values
            value = ("ptr", base, offset)
        elif op == "tt.load":
            require(head == "tt.load " + refs[0] and not events, "masked or repeated load")
            source, = values
            value = "x"
            events.append("load")
        elif expr.startswith('"tt.reduce"('):
            operand, = values
            value = _reduction(stream, operand)
            events.append("reduce")
        else:
            index_op = op in _BINARY and op.endswith("i")
            require(index_op or (events and events[-1] != "store"), "unexpected computation position")
            require("fastmath" not in expr, "unvalidated fast math")
            if op in _BINARY:
                left, right = values
                value = (_BINARY[op], left, right)
            elif op in ("math.exp", "math.rsqrt"):
                operand, = values
                value = (op, operand)
            else:
                raise ValueError("unsupported operation " + op)
            if not index_op:
                events.append("compute")
        env[name] = value

    require(events and events[0] == "load" and events[-1] == "store" and events.count("store") == 1, "load/store chain")
    offset = ("+", ("+", ("*", "pid", _TILE * _TILE), ("*", "row", _TILE)), "col")
    require(source == ("ptr", "input", offset), "unsupported source address")
    require(destination == ("ptr", "output", offset), "unsupported destination address")
    return result, events


def _pattern(result):
    """Match the actual stored value, independently of the function name."""
    if result == "x":
        return "copy", None, ["barrier"]
    if result == ("+f", "x", 1.0):
        return "add1", None, ["barrier", "compute"]

    for axis in (0, 1):

        def broadcast(op, arg):
            return ("tt.broadcast", ("expand", axis, (op, axis, arg)))

        if result == broadcast("sum", "x"):
            return "sum_broadcast", axis, ["reduce"]
        exp = ("math.exp", ("-f", "x", broadcast("max", "x")))
        if result == ("/f", exp, broadcast("sum", exp)):
            return "softmax", axis, ["reduce", "compute", "compute", "reduce", "compute"]
        squares = broadcast("sum", ("*f", "x", "x"))
        inv = ("math.rsqrt", ("+f", ("*f", squares, 1.0 / _TILE), 1e-5))
        if result == ("*f", "x", inv):
            return "rms", axis, ["compute", "reduce"] + ["compute"] * 4
    raise ValueError("unsupported reduction or value chain")


def parse(text):
    """Return static mapping and reduction facts or raise one of PARSE_ERRORS."""
    require(isinstance(text, str), "TTGIR text required")
    lines = list(_statements(text))
    args, v, tr, tc, wr, wc = _geometry(lines)
    result, events = _value_chain(lines, args)
    family, axis, body = _pattern(result)
    require(events == ["load", *body, "store"], "unexpected computation or barrier order")
    return {
        "family": family,
        "axis": axis,
        "size_per_thread": [1, v],
        "threads_per_warp": [tr, tc],
        "warps_per_cta": [wr, wc],
        "reductions": events.count("reduce"),
        "span_bytes": 4 * v * tc,
    }

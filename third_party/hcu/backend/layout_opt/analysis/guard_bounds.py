"""Conservative reachability of native scalar guards on a fixed launch.

A memory value may take *any* representable value. A clamp or a typed
comparison can still prove a branch constant. No value is read from memory
and two loads, even at the same address, are never assumed to be equal.
"""
from .heavy_load_order import Visits
from ..models.grid_predicate_direction import bounds, compare


def _require(valid):
    if not valid:
        raise ValueError("unbound-scalar-guard")


def _type(expr):
    return expr[2] if expr[0] == "argument" else expr[1]


def _bits(expr):
    ty = _type(expr)
    _require(ty in ("i1", "i8", "i16", "i32", "i64"))
    return int(ty[1:])


def _attr(attrs, key):
    n, ty = attrs[key].split(" : ")
    _require(ty in ("i8", "i16", "i32", "i64"))
    return int(n)


def _span(expr, grid, arguments, pid, budget):
    budget[0] -= 1
    _require(budget[0] >= 0)
    op = expr[0]
    bits = _bits(expr)

    def checked(x, y):
        _require(bounds((x, y), bits) is not None)
        return x, y

    if op == "argument":
        arg = arguments[expr[1]]
        _require(arg["kind"] == "integer" and arg["bits"] == bits and arg["unsigned"] is False
                 and type(arg["value"]) is int)
        return checked(arg["value"], arg["value"])
    _, _, attrs, children = expr
    attrs = dict(attrs)
    if op == "tt.load":
        _require(attrs.get("isVolatile") == "false")
        return (0, 1) if bits == 1 else (-(1 << (bits - 1)), (1 << (bits - 1)) - 1)
    if op == "arith.constant":
        _require(not children)
        n = _attr(attrs, "value")
        return checked(n, n)
    if op in ("tt.get_program_id", "tt.get_num_programs"):
        axis = _attr(attrs, "axis")
        _require(not children and bits == 32 and axis in range(3))
        n = grid[axis]
        _require(type(n) is int and n > 0)
        if op == "tt.get_num_programs":
            return checked(n, n)
        if pid is None:
            return checked(0, n - 1)
        _require(type(pid[axis]) is int and 0 <= pid[axis] < n)
        return checked(pid[axis], pid[axis])

    parts = [_span(x, grid, arguments, pid, budget) for x in children]
    if op in ("arith.extsi", "arith.trunci"):
        _require(len(parts) == 1 and _bits(children[0]) > 1 and bits > 1)
        return checked(*parts[0])
    if op == "arith.select":
        cond, yes, no = parts
        _require(_bits(children[0]) == 1 and _bits(children[1]) == _bits(children[2]) == bits)
        if cond[0] == cond[1]:
            return yes if cond[0] else no
        return min(yes[0], no[0]), max(yes[1], no[1])
    (a, b), (c, d) = parts
    _require(_bits(children[0]) == _bits(children[1]))
    if op == "arith.cmpi":
        pred = _attr(attrs, "predicate")
        _require(bits == 1 and 0 <= pred < 6 and (pred <= 1 or _bits(children[0]) > 1))
        val = compare(("eq", "ne", "slt", "sle", "sgt", "sge")[pred], (a, b), (c, d))
        return (0, 1) if val is None else (val, val)
    _require(_bits(children[0]) == bits)
    if bits == 1 and op in ("arith.andi", "arith.ori"):
        fn = min if op == "arith.andi" else max
        return fn(a, c), fn(b, d)
    _require(bits > 1)
    if op in ("arith.minsi", "arith.maxsi"):
        fn = min if op == "arith.minsi" else max
        return fn(a, c), fn(b, d)
    if op == "arith.addi":
        return checked(a + c, b + d)
    if op == "arith.subi":
        return checked(a - d, b - c)
    if op == "arith.muli":
        values = (a * c, a * d, b * c, b * d)
        return checked(min(values), max(values))
    if op in ("arith.divsi", "arith.remsi"):
        _require(a >= 0 and c == d and c > 0)
        if op == "arith.divsi":
            return a // c, b // c
        return (a % c, b % c) if a // c == b // c else (0, c - 1)
    raise ValueError("unsupported-scalar-guard")


def known_condition(expr, grid, arguments, pid=None):
    """Return an exact Boolean, or None when both arms are possible."""
    try:
        _require(_bits(expr) == 1)
        lo, hi = _span(expr, grid, arguments, pid, [256])
        return lo if lo == hi else None
    except (ValueError, IndexError, KeyError, TypeError, RecursionError, AttributeError):
        return None


def loop_domain(exprs, grid, arguments):
    """Positive, non-wrapping signed loops. Never infer a nonempty runtime array."""
    try:
        start, stop, step = exprs
        w = _bits(start)
        _require(w == _bits(stop) == _bits(step) and w > 1)
        (a, b), (c, d), (u, v) = [_span(x, grid, arguments, None, [256]) for x in exprs]
        _require(u == v and u > 0 and d <= (1 << (w - 1)) - u)
        # Do not substitute a machine integer limit for a dynamic trip cap.
        if a == -(1 << (w - 1)) or d == (1 << (w - 1)) - 1:
            return None
        return Visits(max(0, (c - b + u - 1) // u), max(0, (d - a + u - 1) // u))
    except (ValueError, IndexError, KeyError, TypeError, RecursionError, AttributeError):
        return None

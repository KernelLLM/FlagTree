"""Joint distributions of TTGIR branches under a bound launch.

Only integer SSA rooted at the entry arguments, constants and launch axes is
eligible. An opaque guard stays in the visit tree, even inside a known arm.
"""
from collections import Counter, defaultdict
from itertools import product
import json
from math import comb, fsum, isfinite, prod

from ...core.budget import unified_task_budget
from .shared_loop_cost import _tree_bounds

_OPS = {"arith.extsi", "arith.trunci", "arith.addi", "arith.subi", "arith.muli",
        "arith.divsi", "arith.remsi", "arith.andi", "arith.ori", "arith.cmpi"}
_ERRORS = (IndexError, KeyError, OverflowError, TypeError, ValueError)


def _expression(value, types, source, entry, grid, remaining):
    """Adapt the early graph's typed integers to the shared wave evaluator."""
    remaining[0] -= 1
    ty = types[value]
    if remaining[0] < 0 or ty not in ("i1", "i32", "i64"):
        raise ValueError("unsupported-guard-expression")
    if value in entry:
        return ("argument", entry[value], ty)
    node = source[value]
    name, attrs = node["operation"], node["integer_attributes"]
    if node["memory_effect"] != "none" or len(node["outputs"]) != 1:
        raise ValueError("opaque-guard-producer")

    def number(key):
        n = attrs[key]
        if type(n) is not int:
            raise ValueError("unbound-guard-integer")
        return n

    raw = ()
    if name in ("tt.get_program_id", "tt.get_num_programs"):
        axis = number("axis")
        if axis not in (0, 1, 2) or ty != "i32":
            raise ValueError("invalid-grid-axis")
        if name == "tt.get_num_programs":
            name, raw = "arith.constant", (("value", f"{grid[axis]} : i32"),)
        else:
            raw = (("axis", f"{axis} : i32"),)
    elif name == "arith.constant":
        n = number("value")
        if ty == "i1" and n == -1:
            n = 1
        raw = (("value", f"{n} : {'i32' if ty == 'i1' else ty}"),)
    elif name == "arith.cmpi":
        raw = (("predicate", f"{number('predicate')} : i32"),)
    elif name not in _OPS:
        raise ValueError("unsupported-guard-producer")
    children = tuple(_expression(v, types, source, entry, grid, remaining) for v in node["inputs"])
    return name, ty, raw, children


def observe(graph, control, context, grid):
    """Compute a common histogram without assuming any CTA placement."""
    from ...analysis.wave_visits import _predicate

    binding = json.loads(context)
    if (binding["schema"] != "hcu-layout-execution-context-v1" or binding["grid"] != list(grid)
            or len(grid) != 3 or any(type(n) is not int or n <= 0 for n in grid)):
        raise ValueError("invalid-predicate-launch")
    args = {a["index"]: a for a in binding["arguments"]}
    if len(args) != len(binding["arguments"]):
        raise ValueError("duplicate-launch-argument")
    nodes = {n["id"]: n for n in graph["nodes"]}
    function, = [i for i, n in nodes.items() if n["operation"] == "tt.func"]
    block = [b for b in graph["blocks"] if b["parent_operation"] == function][0]
    entry = {v: i for i, v in enumerate(block["arguments"])}
    types = {v["id"]: v["type"] for v in graph["values"]}
    source = {v: n for n in nodes.values() for v in n["outputs"]}
    indices = defaultdict(int)
    predicates, axes = {}, set()
    work = 0
    for op in control["operations"]:
        name, region = op["name"], op["region_id"]
        if name not in ("scf.for", "scf.if", "cf.cond_br"):
            continue
        ordinal = indices[region] if name != "cf.cond_br" else 0
        indices[region] += 1
        if name == "scf.for":
            continue
        node = nodes[op["operation"]]
        if node["operation"] != name or node["inputs"] != op["inputs"]:
            raise ValueError("unbound-guard-operation")
        value = op["inputs"][0]
        if types[value] != "i1":
            continue
        local, remaining = set(), [64]
        try:
            expr = _expression(value, types, source, entry, grid, remaining)
            fn = _predicate(expr, grid, args, local)
        except _ERRORS:
            continue
        predicates[f"{region}/{name}.{ordinal}"] = fn
        axes.update(local)
        work += 64 - remaining[0]
    if not predicates:
        return []
    shape = [n if i in axes else 1 for i, n in enumerate(grid)]
    if prod(shape) * work > unified_task_budget():
        return []
    copies = prod(grid) // prod(shape)
    groups = Counter()
    ordered = sorted(predicates.items())
    for pid in product(*(range(n) for n in shape)):
        # True selects region 0 for scf.if and successor 0 for cf.cond_br.
        # A failed arithmetic proof discards the histogram, never a CTA.
        path = tuple((key, 1 - fn(pid)) for key, fn in ordered)
        groups[path] += copies
    return [dict(ctas=count, taken=dict(path)) for path, count in sorted(groups.items())]


def _specialize(node, choices):
    children = [_specialize(child, choices) for child in node["children"]]
    row = dict(node, children=children)
    if node["region_id"] in choices:
        taken = choices[node["region_id"]]
        if node["kind"] != "branch" or taken not in (0, 1) or node["taken_arm"] not in (None, taken):
            raise ValueError("inconsistent-branch-proof")
        row["taken_arm"] = taken
    return row


def paired(tree, before, after, grid):
    """Only specialize a certified common control tree with matching proofs."""
    groups = before.get("launch_groups")
    if (not groups or groups != after.get("launch_groups")
            or sum(g["ctas"] for g in groups) != grid
            or any(type(g["ctas"]) is not int or g["ctas"] <= 0 for g in groups)):
        return [(grid, tree)], []
    _, nodes = _tree_bounds(tree, {})
    if len(groups) * len(nodes) > unified_task_budget():
        return [(grid, tree)], []
    result = []
    for g in groups:
        if g["taken"].keys() - nodes.keys():
            raise ValueError("unbound-branch-region")
        result.append((g["ctas"], _specialize(tree, g["taken"])))
    return result, groups


def bounds(classes, prices):
    return [(count, _tree_bounds(tree, prices)[0]) for count, tree in classes]


def subset(rows, size):
    """Extrema over any subset of size CTAs, including an unknown tail.

    Program identifiers constrain multiplicities, not scheduler order. Pick
    the smallest lower endpoints and largest upper endpoints with repetition.
    """
    def end(upper):
        remaining, terms = size, []
        for value, count in sorted(((v.high if upper else v.low, n) for n, v in rows), reverse=upper):
            take = min(count, remaining)
            terms.append(take * value)
            remaining -= take
            if not remaining:
                return fsum(terms)
        raise ValueError("insufficient-launch-multiplicity")

    return [end(False), end(True)]


def total(classes, prices):
    rows = bounds(classes, prices)
    return [x if isfinite(x) else None for x in subset(rows, sum(n for n, _ in classes))]


def _populated(plan, count):
    """Fewest batches that can hold count distinguished CTAs."""
    occupied = 0
    for batch in sorted(plan, key=lambda b: b["ctas"], reverse=True):
        size, repeat = batch["ctas"], batch["repeat"]
        taken = min(repeat, (count + size - 1) // size)
        occupied += taken
        count = max(0, count - taken * size)
    if count:
        raise ValueError("incomplete-launch-batches")
    return occupied


def maximum_sum(rows, plan):
    """Sum of batch maxima with one shared population over the launch."""
    levels = sorted({b.low for _, b in rows if b.low > 0})
    certain = fsum((level - previous) * _populated(plan, sum(n for n, b in rows if b.low >= level))
                   for previous, level in zip([0., *levels], levels))
    possible = subset(rows, sum(b["repeat"] for b in plan))[1]
    return [certain, possible]


def shared_max_difference(rows, plans):
    """Compare batch maxima of the same uncertain per-CTA quantity.

    At each threshold k CTAs qualify in both plans. The least occupied
    batches grow by at most one per new CTA, while the greatest occupied
    batches grow as min(k, batch count). Their difference is minimized
    at the clipping point in the feasible interval for k.
    """
    levels = sorted({v for _, b in rows for v in (b.low, b.high) if v > 0})
    floor = []
    for left, right in (plans, plans[::-1]):
        batches = sum(b["repeat"] for b in right)
        terms = []
        for previous, level in zip([0., *levels], levels):
            lower = sum(n for n, b in rows if b.low >= level)
            upper = sum(n for n, b in rows if b.high >= level)
            count = max(lower, min(batches, upper))
            terms.append((level - previous) * (_populated(left, count) - min(batches, count)))
        floor.append(fsum(terms))
    return [floor[0], -floor[1]]


def _allocations(counts, size):
    """Distribute exactly size slots among the remaining CTA classes."""
    if len(counts) == 1:
        if size <= counts[0]:
            yield (size,)
        return
    for take in range(max(0, size - sum(counts[1:])), min(size, counts[0]) + 1):
        for tail in _allocations(counts[1:], size - take):
            yield (take, *tail)


def partition_bounds(rows, plan, price, budget):
    """Bound additive batch endpoints over every feasible class allocation.

    Return no refinement if the exact composition search exceeds budget.
    CTA placement within a batch remains part of the supplied envelope.
    """
    counts = tuple(n for n, _ in rows)
    if len(counts) < 2 or len(counts) ** 2 > budget:
        return None
    if max(comb(b["ctas"] + len(counts) - 1, len(counts) - 1) for b in plan) > budget:
        return None
    work = 0
    states = {counts: None}
    for batch in plan:
        cached = {}
        for _ in range(batch["repeat"]):
            upcoming = {}
            for remaining, previous in states.items():
                for taken in _allocations(remaining, batch["ctas"]):
                    work += len(counts)
                    if work > budget:
                        return None
                    rest = tuple(n - k for n, k in zip(remaining, taken, strict=True))
                    current = cached.get(taken)
                    if current is None:
                        current = cached[taken] = price(
                            [(k, row) for k, (_, row) in zip(taken, rows, strict=True) if k], batch)
                    if previous is not None:
                        current = tuple((l + a, h + b) for (l, h), (a, b) in zip(previous, current, strict=True))
                    existing = upcoming.get(rest)
                    if existing is not None:
                        current = tuple((min(l, a), max(h, b)) for (l, h), (a, b) in
                                        zip(existing, current, strict=True))
                    upcoming[rest] = current
            states = upcoming
    return states[(0,) * len(counts)]

"""Bound an uncertain conditional on the shared grid of two frozen normal layouts.

Keep known visits exact. A runtime scalar load has two possible outcomes, with
no prior on the data. Use the midpoint for ranking only and check every paired
outcome separately. Never construct an independent worst input for each arm.
"""
from collections import Counter
from itertools import product
import json
from math import fsum, isfinite, prod

from ..models.control.default_source_cost import _normal_memory, price_normal_regions
from ..models.grid_predicate_direction import bounds, compare, width
from .source_visits import _Scope, _hash, _outline_graph
from ..core.budget import unified_task_budget


def _check(ok):
    if not ok:
        raise ValueError("unproved paired grid visits")


def outline(module, flow):
    """Use the existing block/terminator checks, including aliases at CFG joins."""
    _check(module.verify() and not any(term in module.str_nodebug() for term in ("unsignedCmp", "scf.for unsigned")))
    scope = _Scope(_outline_graph(module), flow, module.get_entry_func_name())
    return scope.tree()


def _attr(attrs, name):
    value, kind = attrs[name].split(" : ")
    number = int(value)
    _check(width(kind) in (32, 64) and bounds((number, number), width(kind)))
    return number


def _type(expr):
    return expr[2] if expr[0] == "argument" else expr[1]


def _predicate(expr, grid, args, axes):
    """Compile a supported signed scalar expression. None denotes an opaque load."""
    name = expr[0]
    if name == "argument":
        _, index, ty = expr
        arg = args[index]
        _check(type(index) is int and arg["kind"] == "integer" and arg["unsigned"] is False and arg["bits"] == width(ty)
               and type(arg["value"]) is int and bounds((arg["value"], arg["value"]), width(ty)))
        return lambda pid: arg["value"]
    _, ty, raw, operands = expr
    attrs = dict(raw)
    bits = width(ty)
    _check(bits in (1, 8, 16, 32, 64))
    if name == "tt.load":
        _check(attrs.get("isVolatile") == "false")
        return lambda pid: None
    if name == "arith.constant":
        n = _attr(attrs, "value")
        _check(not operands and bounds((n, n), bits))
        return lambda pid: n
    if name == "tt.get_program_id":
        axis = _attr(attrs, "axis")
        _check(not operands and axis in range(3) and bits == 32 and bounds((0, grid[axis] - 1), bits))
        axes.add(axis)
        return lambda pid: pid[axis]
    if name == "tt.get_num_programs":
        axis = _attr(attrs, "axis")
        _check(not operands and axis in range(3) and bits == 32 and bounds((grid[axis], grid[axis]), bits))
        return lambda pid: grid[axis]

    children = [_predicate(e, grid, args, axes) for e in operands]
    if name in ("arith.extsi", "arith.trunci"):
        _check(len(children) == 1 and _type(operands[0]) != "i1")
        fn = children[0]
    elif name in ("arith.minsi", "arith.maxsi", "arith.select"):
        from .guard_bounds import _span
        # A runtime value is not determined by the captured argument list.
        # Keep its range until the final comparison (e.g. max(slot,0) >= 0).
        def fn(pid):
            lo, hi = _span(expr, grid, args, pid, [256])
            return lo if lo == hi else None
    else:
        a, b = children
        _check(_type(operands[0]) == _type(operands[1]))
        if name == "arith.cmpi":
            pred = _attr(attrs, "predicate")
            _check(bits == 1 and 0 <= pred < 6 and (pred <= 1 or _type(operands[0]) != "i1"))
            relation = ("eq", "ne", "slt", "sle", "sgt", "sge")[pred]

        def fn(pid):
            x, y = a(pid), b(pid)
            if name in ("arith.andi", "arith.ori") and bits == 1:
                controlling = int(name == "arith.ori")
                if controlling in (x, y):
                    return controlling
                return None if None in (x, y) else 1 - controlling
            if name == "arith.cmpi":
                if None in (x, y):
                    from .guard_bounds import known_condition
                    return known_condition(expr, grid, args, pid)
                return compare(relation, (x, x), (y, y))
            _check(None not in (x, y) and bits != 1)
            if name in ("arith.divsi", "arith.remsi"):
                _check(x >= 0 and y > 0)
                return x // y if name == "arith.divsi" else x % y
            return {"arith.addi": x + y, "arith.subi": x - y, "arith.muli": x * y}[name]

    def checked(pid):
        n = fn(pid)
        _check(n is None or bounds((n, n), bits))
        return n

    return checked


def _paths(node, pid, predicates, scale=1):
    """At most one unknown split per program. Count exact loops in the parent path."""
    if node["kind"] == "loop":
        n = node["count"]
        _check(type(n) is int and n >= 0)
        return _paths(node["children"][0], pid, predicates, scale * n) if n else [Counter()]
    if node["kind"] == "branch":
        taken = node["count"]
        if taken is None:
            value = predicates[node["guard"]](pid)
            _check(value in (0, 1, None))
            if value is None:
                _check(scale == 1)
                paths = [p for arm in node["children"] for p in _paths(arm, pid, predicates)]
                _check(len(paths) == 2)
                return paths
            taken = 1 - value
        return _paths(node["children"][taken], pid, predicates, scale)
    _check(node["kind"] == "sequence")
    paths = [Counter({node["region"]: scale}) if node["region"] else Counter()]
    for child in node["children"] + node.get("aliases", []):
        suffix = _paths(child, pid, predicates, scale)
        _check(len(paths) * len(suffix) <= 2)
        paths = [a + b for a in paths for b in suffix]
    return paths


def distribution(tree, controls, context, grid, budget):
    binding = json.loads(context)
    _check(binding["schema"] == "hcu-layout-execution-context-v1" and binding["grid"] == list(grid)
           and len(grid) == 3 and all(type(n) is int and n > 0 for n in grid))
    args = {x["index"]: x for x in binding["arguments"]}
    _check(len(args) == len(binding["arguments"]))
    axes, predicates = set(), {}
    for control in controls:
        if control["kind"] not in ("cf.cond_br", "scf.if") or control.get("exact_condition") is not None:
            continue
        expr, = control["expressions"]
        _check(control["scalar_expression_available"] is True and _type(expr) == "i1")
        predicates[_hash(["native", [expr]])] = _predicate(expr, grid, args, axes)
    shape = [n if i in axes else 1 for i, n in enumerate(grid)]
    _check(prod(shape) * max(1, len(controls)) <= unified_task_budget(budget))
    copies = prod(grid) // prod(shape)
    groups = Counter()
    for pid in product(*(range(n) for n in shape)):
        paths = _paths(tree, pid, predicates)
        groups[tuple(tuple(sorted(v.items())) for v in paths)] += copies
    _check(sum(groups.values()) == prod(grid))
    return groups


def _scenarios(arm, grid, profile):
    physical = arm["physical"]
    source = dict(closure=arm["closure"], normal_shared_bytes=0, width=arm["width"],
                  resident_cta_limit=arm["peak"], grid_ctas=prod(grid), dot_regions={},
                  memory_regions=_normal_memory(arm["service"], physical),
                  physical_regions=physical, synchronous_local_only=False)
    modes = ["nominal", "segment-upper"]
    if any(r["has_ssa_mask"] for r in arm["memory"]):
        modes.append("masked-empty")
    limit = min(profile["partitions"], arm["peak"])
    for slots, mode, wait in product(range(1, limit + 1), modes, ("issue-ready", "operand-ready")):
        priced = price_normal_regions(source, profile, slots, mode, wait)
        _check(priced.keys() == physical.keys() and all(x == y and isfinite(x) and x >= 0
                                                      for x, y in priced.values()))
        yield f"{slots}/{mode}/{wait}", {k: value[0] for k, value in priced.items()}


def paired_cost(groups, left, right):
    """Endpoint guard precedes the weighted ratio. The middle value is not a measured mean."""
    _check(left.keys() == right.keys())
    sums = [[], []]
    intervals = [[], []]
    coupled = []
    for paths, count in groups.items():
        totals = []
        for path in paths:
            x, y = (fsum(cost.get(k, 0) * n for k, n in path) for cost in (left, right))
            if y > x:
                raise ValueError("a possible shared path became more expensive")
            totals.append((x, y))
        coupled.append((count, tuple(totals)))
        for i, arm in enumerate(zip(*totals)):
            sums[i].append(count * fsum(arm) / len(paths))
            intervals[i].append((count * min(arm), count * max(arm)))
    programs = sum(groups.values())
    result = [fsum(arm) / programs for arm in sums]
    limits = [[fsum(points) / programs for points in zip(*ends)] for ends in intervals]
    _check(all(isfinite(x) and x > 0 for x in result))
    always = sum(n for n, paths in coupled if all(x > y for x, y in paths))
    possible = sum(n for n, paths in coupled if any(x > y for x, y in paths))
    return dict(reference=result[0], candidate=result[1], speedup=result[0] / result[1],
                improving_ctas=[always, possible],
                reference_bounds=limits[0], candidate_bounds=limits[1], coupled_paths=coupled)


def paired_review(a, b, options, grid, profile):
    _check(a["tree"] == b["tree"])
    groups = distribution(a["tree"], a["cfg"], options.layout_execution_context, grid,
                          options.layout_analytic_unified_task_budget)
    visits, low, high = Counter(), Counter(), Counter()
    for paths, count in groups.items():
        paths = [Counter(dict(p)) for p in paths]
        for key in set().union(*paths):
            values = [p[key] for p in paths]
            visits[key] += sum(values) * count / len(paths)
            low[key] += min(values) * count
            high[key] += max(values) * count
    left, right = (dict(_scenarios(arm, grid, profile)) for arm in (a, b))
    _check(left.keys() == right.keys())
    trials = {k: paired_cost(groups, left[k], right[k]) for k in left}
    nominal = min(v["speedup"] for k, v in trials.items() if "/nominal/" in k)
    _check(nominal > 1)
    return dict(grid=prod(grid), uncertain_ctas=sum(n for p, n in groups.items() if len(p) == 2),
                midpoint_visits=dict(visits), uncertain_visits={k: [low[k], high[k]] for k in sorted(visits)
                                                             if low[k] != high[k]},
                nominal_floor=nominal, scenarios=trials,
                # Cost-only callers can inspect path bounds, never claim a bound pair.
                paired_identity=(dict(reference=a["identity"], candidate=b["identity"])
                                 if a.get("identity") and b.get("identity") else None),
                expected_scenarios=sorted(left))

"""Replay a bounded, concrete input prefix through verified scalar source control."""

from collections import Counter
from functools import cache
from itertools import product
import json
from math import prod

from .source_visits import _SINGLE_ALIASES


# Bound static interpretation work, with no launch-shape exception.
_LIMIT = 4096
_ARITHMETIC = {
    "arith.addi", "arith.subi", "arith.muli", "arith.divsi", "arith.remsi",
    "arith.minsi", "arith.maxsi", "arith.cmpi", "arith.select", "arith.extsi",
    "arith.extui", "arith.trunci", "arith.andi", "arith.ori", "arith.xori",
}


def _need(condition):
    if not condition:
        raise ValueError("unproved-concrete-source-control")


def _bits(element):
    if element in {"i1", "i8", "i16", "i32", "i64"}:
        return int(element[1:])
    raise ValueError("unsupported-concrete-scalar-type")


def _integer(value, bits):
    lower = 0 if bits == 1 else -(1 << (bits - 1))
    upper = 1 if bits == 1 else (1 << (bits - 1)) - 1
    _need(type(value) is int and lower <= value <= upper)
    return value


def observe_control_plan(scope, tree, context):
    """Retain only scalar guard dependencies and ordered memory effects."""
    _need(not scope.outline_only)
    launch = json.loads(context)
    _need(len(launch["grid"]) == 3 and all(type(n) is int and n > 0 for n in launch["grid"])
          and prod(launch["grid"]) <= _LIMIT)
    read_specs = {}

    @cache
    def expression(value):
        element, rank = scope.singleton_type(value)
        if value in scope.arguments:
            block, index = scope.arguments[value]
            if block == scope.top[0]:
                return ["argument", element, index]
            owner = scope.blocks[block]["parent_operation"]
            _need(index == 0 and scope.nodes[owner]["operation"] == "scf.for" and rank == 0)
            return ["induction", element, scope.stems[owner]]
        oid, result = scope.defs[value]
        node = scope.nodes[oid]
        kind = node["operation"]
        attrs = node["integer_attributes"]
        _need(result == 0 and len(node["outputs"]) == 1)
        if kind in _SINGLE_ALIASES:
            arg, = node["inputs"]
            _need(scope.singleton_type(arg)[0] == element)
            return expression(arg)
        if kind == "tt.reduce":
            return expression(scope.singleton_reduce_input(oid, element, rank))
        if kind == "tt.addptr":
            base, offset = node["inputs"]
            _need(element.startswith("!tt.ptr<") and scope.singleton_type(base)[0] == element)
            return ["address", element, [expression(base), expression(offset)]]
        bits = _bits(element)
        if kind == "arith.constant":
            value = node.get("singleton_integer_constant") if rank else attrs["value"]
            if bits == 1 and value == -1:
                value = 1
            return ["constant", element, _integer(value, bits)]
        if kind in {"tt.get_program_id", "tt.get_num_programs"}:
            axis = attrs["axis"]
            _need(not rank and bits == 32 and axis in (0, 1, 2))
            return [kind, element, axis]
        if kind == "tt.load":
            ptr, = node["inputs"]
            _need(node["memory_effect"] == "read" and attrs.get("isVolatile", 0) == 0
                  and scope.singleton_type(ptr)[0] == f"!tt.ptr<{element}>")
            read_specs[str(oid)] = [bits, expression(ptr)]
            return ["read", element, str(oid)]
        _need(node["memory_effect"] == "none" and kind in _ARITHMETIC)
        return [kind, element, [expression(arg) for arg in node["inputs"]], attrs.get("predicate")]

    def expressions(inputs):
        try:
            return [expression(value) for value in inputs]
        except (IndexError, KeyError, TypeError, ValueError, RecursionError):
            return None

    def store_root(node):
        # Existential witness only: choose independent allocations for distinct
        # pointer arguments. A pointer reconstructed from memory is not a root.
        if node["operation"] != "tt.store":
            return None
        value = node["inputs"][0]
        seen = set()
        while value not in seen:
            seen.add(value)
            if value in scope.arguments:
                block, index = scope.arguments[value]
                return index if block == scope.top[0] else None
            if value not in scope.defs:
                return None
            op = scope.nodes[scope.defs[value][0]]
            if op["operation"] not in {"tt.addptr", "tt.splat", "tt.broadcast", "tt.expand_dims",
                                      "tt.reshape", "ttg.convert_layout"}:
                return None
            value = op["inputs"][0]
        return None

    def compile_block(node):
        block = scope.block_of.get(node["region"])
        compiled = dict(path=node["path"], actions=[])
        if block is None:
            return compiled
        controls = iter(enumerate(node["children"]))
        for oid in scope.blocks[block]["operations"]:
            native = scope.nodes[oid]
            op = native["operation"]
            effect = native.get("memory_effect")
            if op in {"scf.if", "cf.cond_br", "scf.for"}:
                ordinal, term = next(controls)
                if op == "scf.for":
                    test = expressions(native["inputs"][:3])
                else:
                    test = expressions(native["inputs"][:1]) if term["count"] is None else None
                token = f"source/{node['path']}/control-{ordinal}"
                compiled["actions"].append([op, token, term["key"], term["count"], test,
                                            [compile_block(child) for child in term["children"]]])
            elif op == "cf.br":
                alias, = node["aliases"]
                compiled["actions"].append(["jump", compile_block(alias)])
            elif op == "tt.load" and effect == "read":
                compiled["actions"].append(["read", str(oid)])
            elif effect == "write":
                compiled["actions"].append(["write", store_root(native)])
            elif (effect not in {"none", "read", "synchronize"}
                  or op in {"tt.assert", "cf.assert", "ub.poison", "tt.call", "tt.extern_elementwise"}):
                compiled["actions"].append(["opaque"])
        return compiled

    body = compile_block(tree)
    return dict(context=context, body=body, reads=read_specs)


def _offset_exists(tensor, offset, bits):
    """Prove that a scalar read is backed by a logical tensor element."""
    shape, strides = tensor["shape"], tensor["strides"]
    _need(tensor["element_bytes"] * 8 == bits and len(shape) == len(strides)
          and all(type(n) is int and n > 0 for n in shape)
          and all(type(s) is int and s >= 0 for s in strides) and offset >= 0)
    if offset == 0:
        return True
    expected = 1
    for stride, size in sorted(zip(strides, shape)):
        if size != 1:
            if stride != expected:
                return prod(shape) <= _LIMIT and any(
                    sum(i * s for i, s in zip(indices, strides, strict=True)) == offset
                    for indices in product(*(range(n) for n in shape)))
            expected *= size
    return offset < expected


def _compare(predicate, a, b):
    _need(type(predicate) is int and predicate in range(6))
    return int((a == b, a != b, a < b, a <= b, a > b, a >= b)[predicate])


def _integer_op(kind, bits, children, predicate, ev):
    if kind == "arith.select":
        cond, yes, no = children
        _need(cond[1] == "i1" and yes[1] == no[1] == f"i{bits}")
        return ev(yes if ev(cond) else no)
    if kind in {"arith.extsi", "arith.extui", "arith.trunci"}:
        child, = children
        previous = _bits(child[1])
        val = ev(child)
        if kind == "arith.trunci":
            _need(previous > bits)
            return _integer(val, bits)
        _need(previous < bits)
        if kind == "arith.extui":
            return val % (1 << previous)
        return -val if previous == 1 else val
    left, right = children
    _need(left[1] == right[1])
    a, b = ev(left), ev(right)
    if kind == "arith.cmpi":
        _need(bits == 1 and (left[1] != "i1" or predicate in (0, 1)))
        return _compare(predicate, a, b)
    _need(left[1] == f"i{bits}")
    _need(bits > 1 or kind in {"arith.andi", "arith.ori", "arith.xori"})
    if kind in {"arith.divsi", "arith.remsi"}:
        _need(bits > 1 and b != 0 and not (a == -(1 << (bits - 1)) and b == -1))
        quotient = (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)
        return quotient if kind == "arith.divsi" else a - quotient * b
    if kind == "arith.addi":
        return a + b
    if kind == "arith.subi":
        return a - b
    if kind == "arith.muli":
        return a * b
    if kind == "arith.minsi":
        return min(a, b)
    if kind == "arith.maxsi":
        return max(a, b)
    if kind == "arith.andi":
        return a & b
    if kind == "arith.ori":
        return a | b
    _need(kind == "arith.xori")
    return a ^ b


def replay(plan, tree, sample):
    """Compute exact source visits for one launch and a consistent initial value."""
    launch = json.loads(plan["context"])
    grid = launch["grid"]
    _need(len(grid) == 3 and all(type(n) is int and n > 0 for n in grid) and prod(grid) <= _LIMIT)
    arguments = {arg["index"]: arg for arg in launch["arguments"]}
    controls, sequence_ids = {}, set()

    def inventory(node):
        token = node["region_id"]
        _need(token.startswith("source/") and token not in controls and token not in sequence_ids)
        if node["kind"] in {"root", "sequence"}:
            sequence_ids.add(token)
        else:
            _need(node["kind"] in {"loop", "branch"})
            controls[token] = node
        for child in node["children"]:
            inventory(child)

    inventory(tree)
    counts, reads, trace = Counter(), {}, []
    per_cta = []
    # Keep each interpretation bounded even for shared early exits.
    budget = [_LIMIT * min(prod(grid), 64)]
    writes = set()

    def tick():
        budget[0] -= 1
        _need(budget[0] >= 0)

    for pid in product(*(range(n) for n in grid)):
        live = {}
        iv = {}

        def ev(expr):
            tick()
            kind, element, data, *extra = expr
            if kind == "argument":
                arg = arguments[data]
                if element.startswith("!tt.ptr<"):
                    _need(arg["kind"] == "pointer")
                    return data, 0
                bits = _bits(element)
                _need(arg["kind"] == "integer" and arg["bits"] == bits and arg["unsigned"] is False)
                return _integer(arg["value"], bits)
            if kind == "address":
                base, offset = data
                arg, initial = ev(base)
                return arg, _integer(initial + ev(offset), 64)
            bits = _bits(element)
            if kind == "constant":
                return _integer(data, bits)
            if kind == "induction":
                return _integer(iv[data], bits)
            if kind == "read":
                return _integer(live[data], bits)
            if kind in {"tt.get_program_id", "tt.get_num_programs"}:
                return _integer((pid if kind == "tt.get_program_id" else grid)[data], bits)
            predicate, = extra
            return _integer(_integer_op(kind, bits, data, predicate, ev), bits)

        def run(block, token, *, alias=False):
            tick()
            _need(token in sequence_ids and (alias or token == f"source/{block['path']}"))
            if not alias:
                counts[token] += 1
            for action in block["actions"]:
                tick()
                op, *args = action
                if op == "write":
                    writes.add(args[0] if args else None)
                    continue
                _need(op != "opaque")
                if op == "jump":
                    run(args[0], token, alias=True)
                    continue
                if op == "read":
                    key, = args
                    if key in plan["reads"]:
                        # Multi-CTA memory effects can interleave in an order
                        # other than pid order. Check them after the replay.
                        _need(not iv)
                        bits, ptr = plan["reads"][key]
                        index, offset = ev(ptr)
                        _need(index not in writes and None not in writes)
                        _need(_offset_exists(arguments[index]["tensor"], offset, bits))
                        live[key] = _integer(sample, bits)
                        reads[index, offset, bits] = sample
                    continue
                control, key, fixed, exprs, blocks = args
                node = controls[control]
                if op == "scf.for":
                    _need(node["kind"] == "loop" and len(blocks) == len(node["children"]) == 1)
                    start, stop, step = map(ev, exprs)
                    _need(exprs[0][1] == exprs[1][1] == exprs[2][1] and step > 0)
                    count = max(0, (stop - start + step - 1) // step)
                    _integer(start + count * step, _bits(exprs[0][1]))
                    exact = node["trip_count"]
                    if fixed is not None:
                        _need(count == fixed)
                    if exact is not None:
                        _need(count == exact)
                    else:
                        maximum = node.get("maximum_visits")
                        _need(count >= node.get("minimum_visits", 0) and (maximum is None or count <= maximum))
                    _need(count <= _LIMIT)
                    trace.append([list(pid), control, count, start, step])
                    for iteration in range(count):
                        iv[key] = start + iteration * step
                        run(blocks[0], node["children"][0]["region_id"])
                    iv.pop(key, None)
                else:
                    _need(op in {"scf.if", "cf.cond_br"} and node["kind"] == "branch" and len(blocks) == 2)
                    arm = fixed if fixed is not None else 1 - ev(exprs[0])
                    _need(type(arm) is int and arm in (0, 1) and node["taken_arm"] in (None, arm))
                    trace.append([list(pid), control, arm])
                    run(blocks[arm], node["children"][arm]["region_id"])

        before = counts.copy()
        run(plan["body"], tree["region_id"])
        per_cta.append(dict(counts - before))
    # This is a feasible input for a proof of *some* gain. The independent
    # universal non-regression proof may never rely on this storage choice.
    if reads and writes and prod(grid) > 1:
        _need(all(type(index) is int and arguments[index]["kind"] == "pointer"
                  and arguments[index].get("tensor") for index in writes))
        _need(not writes.intersection(index for index, _, _ in reads))
    # Keep the assigned words in one typed allocation. No premise about
    # separateness of actual tensor pointer arguments is needed.
    _need(len({(index, bits) for index, _, bits in reads}) <= 1)
    return dict(visits=dict(sorted(counts.items())), trace=trace, cta_visits=per_cta,
                independent_write_roots=sorted(writes) if reads and prod(grid) > 1 else [],
                initial_reads=[[*key, value] for key, value in sorted(reads.items())])


def candidate_samples(plan):
    """Try small integers and boundaries derived solely from scalar control."""
    if not plan["reads"]:
        return (0,)
    seeds = {0: None, 1: None, -1: None}

    def inspect(node):
        if isinstance(node, list):
            if len(node) == 3 and node[0] == "constant" and type(node[2]) is int:
                for value in (node[2], node[2] - 1, node[2] + 1):
                    seeds.setdefault(value, None)
            else:
                for child in node:
                    inspect(child)
        elif isinstance(node, dict):
            for child in node.values():
                inspect(child)

    inspect(plan["body"])
    return tuple(seeds)[:16]

"""Check the steady feed and both ends of a rotating Normal LDS queue."""
from collections import defaultdict
import json

from .source_visits import _inspect


def _require(condition):
    if not condition:
        raise ValueError("unbound-rotating-feed")


def rotating_feed(module, native, context):
    scope = _inspect(module, native, context)
    nodes = scope.nodes
    users = defaultdict(list)
    for op in nodes.values():
        for value in op["inputs"]:
            users[value].append(op)

    def find(kind):
        return [x for x in nodes.values() if x["operation"] == kind]

    def producer(value, *kinds):
        oid, index = scope.defs[value]
        op = nodes[oid]
        _require(index == 0 and op["operation"] in kinds)
        return op

    def constant(value):
        return producer(value, "arith.constant")["integer_attributes"]["value"]

    def output(op):
        value, = op["outputs"]
        return value

    def one_user(value, kind):
        op, = users[value]
        _require(op["operation"] == kind)
        return op

    loop, = find("scf.for")
    top, = scope.top
    body, = scope.children[loop["id"]]
    steps = scope.controls[loop["id"]][0]["exact_trips"]
    _require(loop["block"] == top and type(steps) is int and steps > 0)
    args = scope.blocks[body]["arguments"][1:]
    yielded = scope.yielded(body)
    initial = loop["inputs"][3:]
    dot, = [op for op in find("tt.dot") if op["block"] == body]
    drains = sorted((x for x in find("tt.dot") if x != dot), key=lambda x: x["id"])
    depth = len(drains)
    _require(depth >= 2 and steps >= depth and len(scope.controls) == 1 + depth)
    _require(len({x["parent"] for x in drains}) == depth)
    _require(all(nodes[x["parent"]]["operation"] == "scf.if"
                 and nodes[x["parent"]]["block"] == top and x["parent"] > loop["id"] for x in drains))
    _require(not any("async" in op["operation"] for op in nodes.values()))

    # Check wraparound of the exact index carried by the same loop.
    def rotation(index):
        test, inc, zero = producer(index, "arith.select")["inputs"]
        cmp = producer(test, "arith.cmpi")
        lhs, rhs = cmp["inputs"]
        prev, one = producer(inc, "arith.addi")["inputs"]
        slot = args.index(prev)
        _require(cmp["integer_attributes"]["predicate"] == 2 and lhs == inc
                 and constant(rhs) == depth and constant(zero) == 0 and constant(one) == 1
                 and yielded[slot] == index and constant(initial[slot]) == depth - 1)

    roots, stores, loads, sources = set(), set(), set(), []
    roles = []
    for role, value in enumerate(dot["inputs"][:2]):
        load = producer(value, "ttg.local_load")
        _require(load["block"] == body and one_user(value, "tt.dot") == dot)
        loads.add(load["id"])
        head, = load["inputs"]
        slot = args.index(head)
        chain = []
        for position, drain in enumerate(drains):
            chain.append(initial[slot])
            read = one_user(loop["outputs"][slot], "ttg.local_load")
            actual = output(read)
            _require(one_user(actual, "tt.dot") == drain and drain["inputs"][role] == actual)
            loads.add(read["id"])
            if position + 1 < depth:
                slot = args.index(yielded[slot])
        chain.append(yielded[slot])
        alloc = None
        stages = []
        for position, descriptor in enumerate(chain):
            index = producer(descriptor, "ttg.memdesc_index")
            base, offset = index["inputs"]
            if position == 0:
                alloc = producer(base, "ttg.local_alloc")
                _require(not alloc["inputs"] and alloc["block"] == top and base not in roots)
                roots.add(base)
                _require(all(u["operation"] in {"ttg.memdesc_index", "ttg.local_dealloc"} for u in users[base]))
            _require(base == output(alloc))
            store, = [x for x in users[descriptor] if x["operation"] == "ttg.local_store"]
            src, dst = store["inputs"]
            read = producer(src, "tt.load", "hcug.buffer_load")
            _require(dst == descriptor and one_user(src, "ttg.local_store") == store)
            _require(len(users[descriptor]) == 2 and store["block"] == read["block"] == index["block"])
            if position == depth:
                _require(store["block"] == body and store["id"] > dot["id"])
                rotation(offset)
            else:
                _require(store["block"] == top and store["id"] < loop["id"] and constant(offset) == position)
            stores.add(store["id"])
            sources.append(read["id"])
            stages.append([read["operation"], scope.values[src]["type"].split(",")[0], read["inputs"][0]])
        roles.append(stages)

    for kind, used in (("ttg.local_store", stores), ("ttg.local_load", loads)):
        _require(used == {x["id"] for x in find(kind)})
    _require(len(roots) == len(find("ttg.local_alloc")) == 2 and len(find("ttg.memdesc_index")) == len(stores))
    closure = json.loads(native.analyze_current_layout_transport_closure(module, context))
    explicit = [p for p in closure["operations"] if p["transport_kind"] == "explicit-local"]
    _require(len(explicit) == len(stores | loads) and {p["operation"] for p in explicit} == stores | loads)
    _require(all(p["available"] and p["read"] == (p["operation"] in loads)
                 and not p.get("dynamic_padding_address") for p in explicit))
    # Compare native argument identities rather than ordinal numbers of
    # layout-dependent temporaries. Reject indirect or ambiguous pointers.
    for stages in roles:
        for stage in stages:
            block, arg = scope.arguments[stage[2]]
            _require(block == top)
            stage[2] = arg
    _require(len(sources) == len(set(sources)))
    return dict(loop=scope.region_of[body], visits=steps, depth=depth, roles=roles,
                guards=scope.tree(), packets=len(explicit))

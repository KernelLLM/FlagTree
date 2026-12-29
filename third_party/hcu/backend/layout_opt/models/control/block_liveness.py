"""Validate the native pressure envelope at forward TTGIR block boundaries.

The common control observer already checks target ordering, dominance via
verified SSA, single entry and no joins. This check independently recomputes
upward-exposed uses, including captures in nested structured regions.
"""
from collections import defaultdict


def _require(ok):
    if not ok:
        raise ValueError("unproved-block-liveness")


def observe(graph, control, function):
    pressure = graph["resources"]
    _require(pressure["available"] is True and pressure["unknown_values"] == [])
    nodes = {n["id"]: n for n in graph["nodes"]}
    entry, = [n["id"] for n in nodes.values() if n["operation"] == "tt.func"]
    children = defaultdict(list)
    for block in graph["blocks"]:
        children[block["parent_operation"]].append(block)
    blocks = {f"{function}/0.{i}": b for i, b in enumerate(children[entry])}
    tree = control["region_tree"]
    _require(len(blocks) > 1 and tree["region_id"] == f"{function}/0.0")
    points = {p["operation"]: p for p in pressure["live_points"]}
    footprints = {v["value"]: v for v in pressure["footprints"]}
    bindings = {o["operation"]: o["region_id"] for o in control["operations"]}
    targets, visited = {}, set()

    def capture(block):
        # A structured child's block arguments and local results never
        # escape. Only free operands must survive at the enclosing op.
        required = set()
        for oid in reversed(block["operations"]):
            n = nodes[oid]
            _require(n["block"] == block["id"] and n["operation"] not in ("cf.cond_br", "cf.br"))
            required.difference_update(n["outputs"])
            required.update(n["inputs"])
            for nested in children[oid]:
                required.update(capture(nested))
        return required.difference(block["arguments"])

    def check(live, oid):
        point = points[oid]
        _require(live <= set(point["live_values"]))
        result = {}
        for mode in ("packed", "unpacked"):
            by_alias = {}
            for value in live:
                f = footprints[value]
                words = f[mode + "_words"]
                _require(f["known"] is True and type(words) is int and words >= 0)
                group = f["alias_group"]
                by_alias[group] = max(by_alias.get(group, 0), words)
            total = sum(by_alias.values())
            _require(total <= point[mode + "_words"] <= pressure[mode + "_peak_words_per_thread"])
            result[mode] = total
        return result

    def visit(node):
        name = node["region_id"]
        _require(name in blocks and name not in visited)
        visited.add(name)
        block = blocks[name]
        _require(not block["arguments"] or node is tree)
        ops = block["operations"]
        last = nodes[ops[-1]]
        endpoints = []
        if last["operation"] == "cf.cond_br":
            _require(len(last["inputs"]) == 1 and not last["outputs"])
            jump = node["children"][-1]
            _require(jump["kind"] == "branch" and jump["region_id"] == name + "/cf.cond_br.0")
            _require(len(jump["children"]) == 2)
            endpoints = jump["children"]
        else:
            _require(last["operation"] == "tt.return")
        out = set()
        edges = {}
        for child in endpoints:
            values = visit(child)
            out.update(values)
            edges[child["region_id"]] = dict(count=len(values), words=check(values, last["id"]))
        live = set(out)
        for oid in reversed(ops):
            n = nodes[oid]
            _require(bindings[oid] == name and n["block"] == block["id"])
            _require(oid == ops[-1] or n["operation"] not in ("cf.cond_br", "cf.br", "tt.return"))
            live.difference_update(n["outputs"])
            live.update(n["inputs"])
            for nested in children[oid]:
                live.update(capture(nested))
        incoming = check(live, ops[0])
        targets[name] = dict(live_in=sorted(live), live_out=sorted(out), successors=edges,
                             in_words=incoming, out_words=check(out, last["id"]))
        return live.difference(block["arguments"])

    _require(not visit(tree) and visited == blocks.keys())
    return dict(blocks=targets, region_tree_sha256=control["region_tree_sha256"])

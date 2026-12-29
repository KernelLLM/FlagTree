"""Value DAG and compressed warp-to-resource maps for a representative CTA."""
from collections import Counter, defaultdict
from functools import lru_cache
import math
import re

from .parser import parse, require

SSA = re.compile(r"%[\w.]+")


def operations(text):
    """Value DAG after the address and template verifier. Preserve SSA joins and barriers."""
    nodes, ids = [], {}
    stage, control = 0, None
    lines = iter(text.splitlines())
    for line in lines:
        line = line.strip().split(" loc(")[0]
        if not line or line.startswith(("//", "#")):
            continue
        axis = None
        name = None
        if line.startswith("gpu.barrier"):
            kind, op, parents = "barrier", "gpu.barrier", []
        elif line.startswith("tt.store "):
            kind, op = "store", "tt.store"
            parents = [ids[SSA.findall(line.split(":")[0])[1]]]
        elif " = " in line and line.startswith("%"):
            name, rhs = line.split(" = ", 1)
            head = rhs.split(":", 1)[0]
            op = head.split()[0]
            if op == "tt.load":
                kind, parents = "load", []
            else:
                parents = list(dict.fromkeys(ids[x] for x in SSA.findall(head) if x in ids))
                if not parents:
                    continue  # address generation and constants
                if op.startswith('"tt.reduce"'):
                    next(lines)
                    combiner = next(lines).split(" = ")[1].split()[0]
                    next(lines)
                    axis = int(re.search(r"axis\s*=\s*([01])", next(lines))[1])
                    kind, op = "reduce", "reduce." + combiner
                elif op in ("tt.expand_dims", "tt.broadcast"):
                    kind = "view"
                else:
                    kind = "alu"
        else:
            continue
        i = len(nodes)
        order = [n["id"]
                 for n in nodes
                 if n["stage"] == stage] if kind == "barrier" else ([control] if control is not None else [])
        nodes.append(dict(id=i, op=op, kind=kind, stage=stage, data=parents, order=order, axis=axis))
        if name is not None:
            ids[name] = i
        if kind == "barrier":
            control, stage = i, stage + 1
        if kind == "store":
            break
    require(nodes and nodes[0]["kind"] == "load" and nodes[-1]["kind"] == "store", "value DAG")
    return nodes


@lru_cache(maxsize=16)
def _resources(tr, tc, v, wr, wc):
    """Compress equal warp incidence lists. Each edge is (warp ID, contributed bytes)."""
    chunk = tc * v
    assert 16 % chunk == 0 and tr * tc == 64 and wr * wc == 4
    windows = {}
    for size in (64, 128, 256):
        groups = Counter()
        for row in range(0, 64, tr):
            first = ((row // tr) % wr) * wc
            for start in range(0, 64, size // 4):
                weights = Counter()
                for col in range(start, start + size // 4, chunk):
                    weights[first + (col // chunk) % wc] += 4 * chunk
                groups[tuple(sorted(weights.items()))] += tr
        windows[size] = tuple((count, edges) for edges, count in groups.items())
    # Each partial result contributes one FP32 value per participating warp.
    reductions = {}
    for axis in (0, 1):
        groups = Counter()
        for j in range(64):
            warps = ([i * wc + (j // chunk) % wc for i in range(wr)] if axis == 0 else [((j // tr) % wr) * wc + i
                                                                                        for i in range(wc)])
            groups[tuple((w, 4) for w in warps)] += 1
        reductions[axis] = tuple((count, edges) for edges, count in groups.items())
    return windows, reductions


def build(text):
    facts = parse(text)
    ops = operations(text)
    require([o["axis"] for o in ops if o["kind"] == "reduce"] == [facts["axis"]] * facts["reductions"],
            "inconsistent reduction axes")
    tr, tc = facts["threads_per_warp"]
    wr, wc = facts["warps_per_cta"]
    windows, reductions = _resources(tr, tc, facts["size_per_thread"][1], wr, wc)
    # The same geometry describes two disjoint buffers. No address alias is inferred.
    links = []
    for node in ops:
        kind, axis, i = node["kind"], node["axis"], node["id"]
        if kind in ("load", "store"):
            for size, groups in windows.items():
                links.append(dict(op=i, space="input" if kind == "load" else "output", bytes=size, groups=groups))
        if kind == "reduce":
            links.append(dict(op=i, space="partial", groups=reductions[axis]))
    return dict(facts=facts, ops=ops, warps=list(range(4)), resources=links)


def analyse(graph):
    """Extract structural features. The path weights count reduction levels."""
    output, = (r for r in graph["resources"] if r["space"] == "output" and r["bytes"] == 64)
    total = sum(count for count, _ in output["groups"])
    dispersion = sum(count * (1 - sum((nbytes / 64)**2
                                      for _, nbytes in writers))
                     for count, writers in output["groups"]) / total

    degrees = {}
    for resource in graph["resources"]:
        if resource["space"] == "partial":
            counts = {len(edges) for _, edges in resource["groups"]}
            require(len(counts) == 1, "irregular reduction")
            degrees[resource["op"]] = counts.pop()

    nodes = graph["ops"]
    after_reduce = {}
    depth = {}
    stage_max = defaultdict(float)
    early = False
    for node in nodes:
        i, stage = node["id"], node["stage"]
        # Only value dependencies carry reduction ancestry across stages.
        prior = any(after_reduce[p] for p in node["data"])
        early |= node["kind"] == "alu" and not prior
        after_reduce[i] = prior or i in degrees
        parents = (p for p in node["data"] + node["order"] if nodes[p]["stage"] == stage)
        weight = math.log2(degrees.get(i, 1))
        depth[i] = weight + max((depth[p] for p in parents), default=0)
        stage_max[stage] = max(stage_max[stage], depth[i])
    return dict(early=early, dispersion=dispersion, tree_depth=sum(stage_max.values()),
                private_ids={i
                             for i, count in degrees.items()
                             if count == 1})

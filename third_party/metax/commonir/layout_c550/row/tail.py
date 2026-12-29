"""Bound the exposed tail of a reduction producing a compact output."""
from . import prices
from .broadcast import EXTRA_US
from .layout import slots


def _terms(graph, base):
    """A proxy price for post-reduction sqrt and an exposed overlap fraction."""
    none = dict(eligible=False, post_sqrt=0, A=0., overlap=0.)
    if (graph.reductions != 1 or len(graph.accesses) != 2 or any(p.dtype != 'f32' for p in graph.packets.values())):
        return none
    ops = graph.program.ops
    red, = [o.index for o in ops if o.name == 'tt.reduce']
    read, write = sorted(graph.accesses)
    if not (read < red < write and ops[read].name == 'tt.load' and ops[write].name == 'tt.store'):
        return none
    r, w = (graph.accesses[k].offsets for k in (read, write))
    if (None in r or None in w or len(set(r)) != len(r) or not 1 < len(w) < len(r)):
        return none
    # Propagate value dependence without including address or sync-only edges.
    defs = {o.result: o.index for o in ops if o.result}

    def ancestors(arg):
        pending, seen = [arg], set()
        while pending:
            cur = defs.get(pending.pop())
            if cur is not None and cur not in seen:
                seen.add(cur)
                pending.extend(ops[cur].args)
        return seen

    upstream = ancestors(ops[write].args[1])
    if red not in upstream or read not in ancestors(ops[red].args[0]):
        return none
    roots = {i for i in upstream if ops[i].name == 'math.sqrt' and red in ancestors(ops[i].args[0])}
    n = sum(op in roots and e.kind == 'sqrt' for op, e in zip(graph.origin, graph.events, strict=True))
    extra = n * graph.grid * prices.REF_SCALE / prices.REF_GRID * (prices.alu('div')[1] - prices.alu('sqrt')[1])
    overlap = min(base['request'], base['H']) / graph.program.warps
    return dict(eligible=True, post_sqrt=n, A=extra, overlap=overlap)


def single_group(graph, reduction):
    """One SIMD result slot per warp, with no replicated outputs."""
    width = graph.program.warps
    results = tuple(slots(reduction.type, width))
    return (len(results) == width and len({x.warp
                                           for x in results}) == width
            and sum(len(x.ids) for x in results) == len({i
                                                         for x in results
                                                         for i in x.ids}))


def exposure_cap(graph, base):
    """Return the cap in us, or None outside the scoped local-reduction case."""
    if not base['compressed_write'] or graph.program.warps != 4:
        return None
    ops = graph.program.ops
    if (any(op.name == 'gpu.barrier' for op in ops) or any(e.kind == 'partial_st' for e in graph.events)):
        return None
    reduction = next(op for op in ops if op.name == 'tt.reduce')
    if not single_group(graph, reduction):
        return None
    work = 0.
    for e, idx in zip(graph.events, graph.origin, strict=True):
        if e.port != 'exchange' or ops[idx].name != 'ttg.convert_layout':
            continue
        if idx < reduction.index:
            return None
        work += e.issue
    return work * prices.REF_SCALE * graph.grid / prices.REF_GRID


def fraction(graph, b):
    if not b["compressed_write"] or graph.program.warps != 4:
        return 0.
    ops = graph.program.ops
    if any(o.name == "gpu.barrier" for o in ops):
        return 0.
    red, = [op for op in ops if op.name == 'tt.reduce']
    w = graph.program.warps
    if sum(e.kind == "partial_st" for e in graph.events) != w:
        return 0.
    if any(ops[i].name == 'ttg.convert_layout' and e.port == "exchange" and (e.kind != 'shuffle' or i < red.index)
           for i, e in zip(graph.origin, graph.events, strict=True)):
        return 0.
    groups = list(slots(red.type, w))
    if (len(groups) != w or len({s.warp for s in groups}) != w or len({frozenset(s.ids) for s in groups}) != 1):
        return 0.
    writers = {v for i, pkt in graph.packets.items() if pkt.direction == 'store' for v in graph.events[i].warps}
    return 1 - len(writers) / w if writers else 0.


def _credit(graph, b):
    empty = dict(credit=0., unconsumed=(), tail_issue=0., tail_sqrt=0., limit=0.)
    # A non-writing replica can only hide work within the available slack.
    if any(op.combiner != "arith.addf" for op in graph.program.ops if op.name == "tt.reduce"):
        return empty
    slack = max(b["B"] - b["request"], 0.0)
    limit = fraction(graph, b) * min(slack, b["exposed"])
    if not limit:
        return empty
    red, = [o.index for o in graph.program.ops if o.name == 'tt.reduce']
    gates = [i for i, e in enumerate(graph.events) if e.kind == 'barrier' and graph.origin[i] == red]
    if not gates:
        return empty
    stop = max(gates)
    stores = [i for i, p in graph.packets.items() if p.direction == 'store']
    if len(stores) != 1 or stores[0] <= stop:
        return empty
    cone = set()
    stack = stores.copy()
    while stack:
        i = stack.pop()
        if i <= stop or i in cone:
            continue
        cone.add(i)
        stack.extend(graph.events[i].parents)
    # Restrict to the final result reload, the optional sqrt and intra-warp shuffle.
    # No charge reduction for an unrecognised epilogue or a different fanout.
    events = graph.events
    post = [i for i in range(stop + 1, stores[0]) if events[i].port != 'observe']
    if any(events[i].kind not in ('result_ld', 'sqrt', 'shuffle') for i in post):
        return empty
    w = graph.program.warps
    for kind in ('result_ld', 'sqrt', 'shuffle'):
        group = [i for i in post if events[i].kind == kind]
        if not group and kind != 'result_ld':
            continue
        if (len(group) != w or {tuple(events[i].warps)
                                for i in group} != {(j, )
                                                    for j in range(w)} or sum(i in cone for i in group) != 1):
            return empty
    unused = tuple(i for i in post if i not in cone)
    unit = prices.REF_SCALE * graph.grid / prices.REF_GRID
    issue = unit * sum(events[i].issue for i in unused)
    # A is an empirical increment above the issue price, not a replicated issue.
    # Only the writer's share gives the output chain additional time to hide O.
    extra = b['sqrt_extra'] * sum(i in cone and events[i].kind == 'sqrt' for i in post) / w
    return dict(credit=min(limit, issue + extra), unconsumed=unused, tail_issue=issue, tail_sqrt=extra, limit=limit)


def apply(graph, base):
    """Add only the exposed work after accounting for unused replicas."""
    raw = base["scheduled_us"]
    terms = _terms(graph, base)
    active = terms["eligible"] and graph.program.warps == 4
    extra, merged, exposed = 0.0, 0.0, 0.0
    if active:
        extra, exposed = terms["A"], terms["overlap"]
        if terms["post_sqrt"]:
            partials = sum(e.kind == "partial_st" for e in graph.events)
            merged = EXTRA_US * (max(partials - 4, 0) / 4) * graph.grid / prices.REF_GRID
            extra += merged
    base.update(compressed_write=active, sqrt_extra=extra, sqrt_merged_us=merged)
    if active:
        raw = max(base["request"], max(base["B"], base["F"], base["H"]) + extra)
        cap = exposure_cap(graph, base)
        if cap is not None:
            exposed = min(exposed, cap)
    base["exposed"] = exposed
    credit = _credit(graph, base)
    base["replica_tail"] = credit
    base["exposed"] -= credit["credit"]
    return raw + exposed - credit["credit"]

"""Single-IR graph and C550 research scoring API. No kernel registry."""
from dataclasses import asdict
from math import isfinite, fsum

from .engine import run_ctas
from . import broadcast, prices, space, tail
from .graph import build
from .prices import REF_GRID, REF_SCALE, limits


def _schedule(graph, *, cta=None):
    if cta is not None and (type(cta) is not int or not 0 <= cta < 24):
        raise ValueError('trace CTA must be in [0,24)')
    # Terminal window joins have no service or consumers.
    size = len(graph.events)
    active = graph.events if cta is not None else graph.events[:size - len(graph.windows)]
    run = run_ctas(active, count=24, resident=8, trace=cta is not None)
    bounds = limits(graph)
    f = run['finish'] * REF_SCALE / 24 * (graph.grid / REF_GRID)
    score = max(f, bounds['M'], bounds['H'])
    if not isfinite(score) or score <= 0:
        raise ValueError('invalid simulated cost')
    ops = graph.program.ops
    structural = ('single-stream' if len(graph.accesses) == 2 and all(
        len(a.offsets) == 1024
        for a in graph.accesses.values()) and graph.program.warps == 4 and graph.grid == REF_GRID else 'extrapolated')
    report = dict(us=score, F=f, **bounds, ops=len(ops), packets=len(graph.packets),
                  loads=sum(op.name == 'tt.load' for op in ops), stores=sum(op.name == 'tt.store' for op in ops),
                  reductions=graph.reductions, windows=len(graph.windows), events=size, grid=graph.grid,
                  warps=graph.program.warps, split=graph.split, scope=structural)
    if cta is not None:
        rows = run['events'][cta * size:(cta + 1) * size]
        records = []
        for i, e in enumerate(graph.events):
            r = dict(id=i, op=graph.origin[i], kind=e.kind, warps=e.warps, port=e.port, parents=e.parents,
                     **{k: rows[i][k]
                        for k in ('ready', 'start', 'release', 'end')})
            if i in graph.packets:
                packet = asdict(graph.packets[i])
                for key in ('masks64', 'masks128'):
                    packet[key] = [(index, hex(mask)) for index, mask in packet[key]]
                r['packet'] = packet
            records.append(r)
        for key, i in graph.windows.items():
            records[i]['window'] = key
        report.update(
            cta=cta, time_unit='simulator ticks', timeline=records, ssa=[
                dict(id=o.index, name=o.name, result=o.result, args=o.args, axis=o.axis, combiner=o.combiner,
                     text=o.text, parents=graph.parents[o.index]) for o in ops
            ])
    return report


# Offsets correspond to specific measurement protocols, in microseconds.
# They are not universal kernel launch latencies.
OFFSETS = {
    "throughput": 0.0, "event": 18.555949605070055, "flaggems": 15.882377444470878, "guarded_event":
    18.555949605070055 - 5.120
}


def explain(ir, *, shape, grid, scalars=None, device="C550", alignment=128, disjoint=True, timer="throughput",
            cta=None):
    """Report microseconds and optional event trace for one complete launch.

    CTA indices refer to the 24 simulated CTAs, not to the launch grid.
    Raise ValueError when the program or launch lies outside the domain.
    """
    if not isinstance(timer, str) or timer not in OFFSETS:
        raise ValueError("unknown measurement protocol")
    # Keep the public score within the exact domain offered by generation.
    space.from_ir(ir, shape=shape, grid=grid, scalars=scalars)
    graph = build(ir, shape=shape, grid=grid, scalars=scalars, device=device, alignment=alignment, disjoint=disjoint)
    features = broadcast.fork_features(graph)
    scheduled = broadcast.coalesced(graph) if features else graph
    b = _schedule(scheduled, cta=cta)
    b["scheduled_us"] = b.pop("us")
    stat = broadcast.penalty(graph, features) if features else {}
    pressure, groups = broadcast.pressure(graph)
    path = b["scheduled_us"] + stat.get("calc", 0.0) + stat.get("move", 0.0)
    branch = "fork" if features else max(("F", "M", "H"), key=b.get)
    terms = {branch: path, "concentrated": pressure, "reduction_tail": tail.apply(graph, b)}
    active = max(terms, key=terms.get)
    cost = terms[active] + OFFSETS[timer]
    if not isfinite(cost) or cost <= 0:
        raise ValueError("nonpositive or non-finite cost")
    exchange = fsum(e.issue for e in graph.events if e.kind in ("partial_st", "result_ld"))
    return dict(b, version="fg94", timer=timer, offset_us=OFFSETS[timer], us=cost, concentrated=pressure,
                broadcast_groups=groups, shared_payload=scheduled is not graph, active=active, statistic=stat,
                body_us=terms[active], terms=terms,
                exchange_us=exchange * prices.REF_SCALE * graph.grid / prices.REF_GRID)


def score(ir, **ctx):
    """Return microseconds or None when IR or launch conditions are unsupported."""
    try:
        return explain(ir, **ctx)["us"]
    except ValueError:
        return None

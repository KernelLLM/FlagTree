"""Dependency and resource discrete-event model. All times are abstract ticks."""
from dataclasses import dataclass, replace
from heapq import heappush, heappop, heapify
from math import isfinite


@dataclass(frozen=True, slots=True)
class Event:
    kind: str
    port: str
    warps: tuple[int, ...]
    parents: tuple[int, ...]
    latency: float
    issue: float
    node: int = -1
    slot: int = -1
    step: int = 0
    cta: int = 0


def _count(x):
    return type(x) is int and x >= 1


def schedule(events, *, capacities=None, trace=True):
    """Reserve in data-ready order. FIFO per port, event ID breaks simultaneous ties.

    Completions propagate to dependants at end, never at issue release. Reservations
    cannot be overtaken by later arrivals. A bounded port also reserves the earliest
    finishing in-flight slot. No tick-by-tick loops or final instruction traces.
    """
    return _schedule(tuple(events), capacities, trace)


def _schedule(events, capacities, trace, count=1, resident=1):
    # For scalar scoring only, repeat the adjacency table implicitly. Traces use
    # explicit residency edges so tied parent IDs remain directly inspectable.
    n = len(events)
    caps = {} if capacities is None else dict(capacities)
    if not n or not all(_count(v) for v in caps.values()):
        raise ValueError("nonempty graph and positive integer capacities required")
    children = [[] for _ in events]
    degree = []
    arrivals = []
    for i, e in enumerate(events):
        if (not e.port or not e.kind
                or not all(type(t) in (int, float) and isfinite(t) and t >= 0 for t in (e.latency, e.issue))):
            raise ValueError("expected named events with finite nonnegative prices")
        if len(e.parents) != len(set(e.parents)):
            raise ValueError("duplicate parent")
        degree.append(len(e.parents))
        if not e.parents:
            arrivals.append((0, i))
        for j in e.parents:
            if type(j) is not int or not 0 <= j < n or j == i:
                raise ValueError("invalid dependency")
            children[j].append(i)
    roots = tuple(i for _, i in arrivals)
    stride = n
    if count > 1:
        arrivals = [(0, c * stride + i) for c in range(min(count, resident)) for i in roots]
        left = [sum(not ls for ls in children)] * count
        terminals = [0] * count
        degree *= count
        n *= count
    heapify(arrivals)
    ready = [0] * n
    ends = [0] * n if trace else None
    finish = 0
    ports, slots = {}, {p: [] for p in caps}
    if trace:
        rows = [None] * n
    done = 0
    while arrivals:
        r, i = heappop(arrivals)
        local = i % stride
        e = events[local]
        port = e.port
        free, previous = ports.get(port, (0, None))
        limit, owner = 0, None
        if port in caps:
            heap = slots[port]
            if len(heap) == caps[port]:
                limit, owner = heappop(heap)
        start = max(r, free, limit)
        end = start + e.latency
        release = start + e.issue
        if not isfinite(end) or not isfinite(release):
            raise ValueError("non-finite event time")
        ports[port] = (release, i)
        if port in caps:
            heappush(heap, (end, i))
        if end > finish:
            finish = end
        if trace:
            ends[i] = end
            why = []
            for j in e.parents:
                if ends[j] != start:
                    continue
                p = events[j]
                reason = ("residency" if p.cta != e.cta else "sync" if "barrier" in (p.kind, e.kind) else "data")
                why.append(dict(id=j, reason=reason))
            if previous is not None and free == start and (events[previous].issue > 0 or start > r):
                why.append(dict(id=previous, reason="port"))
            if owner is not None and limit == start and (events[owner].latency > 0 or start > r):
                why.append(dict(id=owner, reason="capacity"))
            rows[i] = dict(id=i, kind=e.kind, port=port, warps=e.warps, parents=e.parents, node=e.node, slot=e.slot,
                           step=e.step, cta=e.cta, ready=r, start=start, release=release, end=end, blocked_by=why)
        offset = i - local
        if count > 1 and not children[local]:
            c = i // stride
            left[c] -= 1
            terminals[c] = max(terminals[c], end)
            nxt = c + resident
            if not left[c] and nxt < count:
                for root in roots:
                    heappush(arrivals, (terminals[c], nxt * stride + root))
        for child in children[local]:
            j = offset + child
            if end > ready[j]:
                ready[j] = end
            degree[j] -= 1
            if not degree[j]:
                heappush(arrivals, (ready[j], j))
        done += 1
    if done != n:
        raise ValueError("cycle in event graph")
    result = dict(finish=finish, event_count=n)
    if trace:
        # Trace tight constraints on starts. A port edge ends at release, not end.
        stack = [i for i, t in enumerate(ends) if t == finish]
        critical = set()
        while stack:
            i = stack.pop()
            if i not in critical:
                critical.add(i)
                stack.extend(b["id"] for b in rows[i]["blocked_by"])
        result.update(events=rows, critical=sorted(critical))
    return result


def run_ctas(events, *, count=4, resident=2, capacities=None, trace=True):
    """Unroll a representative group with cyclic slot assignment, not a GPU grid."""
    base = tuple(events)
    size = len(base)
    if not _count(count) or not _count(resident) or not size:
        raise ValueError("positive count, residency and nonempty CTA required")
    if not trace:
        result = _schedule(base, capacities, False, count, resident)
        result.update(ctas=count, resident=resident)
        return result
    sinks = set(range(size))
    for e in base:
        for j in e.parents:
            if type(j) is not int or not 0 <= j < size:
                raise ValueError("invalid CTA dependency")
            sinks.discard(j)
    if not sinks:
        raise ValueError("CTA has no terminal")
    ends = sorted(sinks)
    expanded = []
    for k in range(count):
        offset = k * size
        fence = tuple((k - resident) * size + i for i in ends) if k >= resident else ()
        for e in base:
            parents = tuple(offset + i for i in e.parents) if e.parents else fence
            expanded.append(replace(e, parents=parents, cta=k))
    result = schedule(expanded, capacities=capacities, trace=trace)
    result.update(ctas=count, resident=resident)
    if trace:
        rows = result["events"]
        result["cta_finish"] = [max(rows[k * size + i]["end"] for i in ends) for k in range(count)]
    return result

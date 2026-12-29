"""A first-use sensitivity endpoint on already priced Normal TTGIR operations.

A zero issue window means no *credited* independent work, not an observed
stall. The original fully hidden endpoint is always retained. This model
never supplies positive evidence on its own.
"""
from collections import defaultdict
from math import isfinite


def observe_windows(ops, regions, accesses, dots, closure):
    """Bind producer and earliest SSA user to one native control invocation."""
    users = {}
    for i, op in enumerate(ops):
        for j in range(op.get_num_operands()):
            users.setdefault(op.get_operand(j).id(), i)
    events = defaultdict(list)
    unknown = defaultdict(list)
    def add(site, region, kind, packets=0, masked=False):
        op = ops[site]
        if regions.get(str(site)) != region:
            raise ValueError("unbound-first-use-region")
        end = None
        if kind != "dot":
            if op.get_num_results() != 1:
                raise ValueError("unbound-first-use-result")
            end = users.get(op.get_result(0).id())
            if (end is None or end <= site or regions.get(str(end)) != region or
                    op.get_block().id() != ops[end].get_block().id() or
                    any(ops[k].get_num_regions() or "barrier" in ops[k].get_name()
                        for k in range(site + 1, end))):
                # Do not transfer latency or issue credit between blocks.
                unknown[region].append((kind, packets, masked))
                return
        events[region].append((site, kind, end, packets, masked))
    for access in accesses:
        if access["kind"] == "load":
            add(access["operation"], access["control_region"], "load",
                access["charged_wave_packets"], access["has_ssa_mask"])
    for route in closure["conversion_routes"]:
        if route["route"] == "warp-shuffle":
            add(route["operation"], route["frequency"]["control_region"], "shuffle")
    for dot in dots:
        add(dot["operation"], dot["control_region"], "dot")
    return {r: dict(events=sorted(events[r]), unresolved=sorted(unknown[r]))
            for r in events.keys() | unknown.keys()}


def check_unknown_windows(arms, maps):
    """Only leave an unpriced window common if its visit and work match."""
    def uncovered(arm, mapping):
        missing = []
        for region, window in arm["first_use_windows"].items():
            if not window["unresolved"]:
                continue
            visits = mapping["region_map"].get(region)
            if not visits:
                raise ValueError("unmapped-first-use-window")
            # region_wait leaves the whole region unknown. Do not compare
            # one arm's modeled tail to an absent peer.
            work = [(kind, packets, masked) for _, kind, _, packets, masked in window["events"]]
            work.extend(window["unresolved"])
            for visit in visits:
                missing.append((visit["token"], visit["multiplier"], sorted(work)))
        return sorted(missing)

    if uncovered(arms[0], maps[0]) != uncovered(arms[1], maps[1]):
        raise ValueError("unpaired-first-use-window")


def first_use_wait(events):
    """Issue already priced work in program order, merging outstanding deadlines.

    Each tuple is (ordinal, first consumer or None, issue ns, residual ns).
    A consumer must wait before issuing its own work. Prior waits move the
    cursor for *all* outstanding requests. Only the uncovered tail is returned.
    """
    due = defaultdict(float)
    timeline = {}
    for site, end, issue, residual in events:
        if (site in timeline or type(site) is not int or site < 0 or
                (end is not None and (type(end) is not int or end <= site)) or
                any(type(x) not in (float, int) or not isfinite(x) or x < 0 for x in (issue, residual)) or
                (end is None and residual)):
            raise ValueError("invalid-first-use-event")
        timeline[site] = (end, issue, residual)
        if end is not None:
            due[end] = 0.
    cursor = stalled = 0.
    for site in sorted(timeline.keys() | due.keys()):
        wait = max(0., due.get(site, 0.) - cursor)
        cursor += wait
        stalled += wait
        if site in timeline:
            end, issue, residual = timeline[site]
            cursor += issue
            if end is not None:
                due[end] = max(due[end], cursor + residual)
    return stalled


def region_wait(window, params, issue, mode, terms, endpoint, dot_issue):
    """Same issue units as the enclosing model. No invented ALU distribution."""
    if not window or window["unresolved"]:
        return None
    events = []
    shuffle = {s["operation"]: s["bounds"][endpoint] for s in terms if s["kind"] == "warp-shuffle"}
    dots = iter(dot_issue)
    for site, kind, end, packets, masked in window["events"]:
        if kind == "load":
            if masked and mode == "masked-empty":
                continue
            # One regular-access latency proxy for the last packet. Earlier
            # packets' issue work is already on the parent issue branch.
            interval = params["global_batch_interval"]
            duration = packets * interval / issue
            residual = max(0., params["global_latency"] - interval)
        elif kind == "shuffle":
            duration = shuffle[site]["issue_ns"]
            residual = max(0., shuffle[site]["dependency_ns"] - duration)
        elif kind == "dot":
            duration = next(dots, None)
            residual = 0.
        else:
            raise ValueError("unknown-first-use-operation")
        events.append((site, end, duration, residual))
    if next(dots, None) is not None:
        raise ValueError("unmatched-first-use-dots")
    return first_use_wait(events)


def service_witness(bounds, witness=None):
    """Only a paired nominal improvement can justify a weak replacement.

    A segment ceiling, an empty predicate, a hypothetical spill or a
    positive upper delta is not affirmative evidence. Keep all as vetoes.
    """
    def positive(label):
        point = bounds.get(label)
        if point is None or type(point[1]) not in (int, float) or not isfinite(point[1]):
            return False
        value = witness.get(label) if witness is not None else point[0]
        return type(value) in (int, float) and isfinite(value) and 0 < value <= point[1]

    for label in sorted(bounds):
        fields = label.split("/")
        if (len(fields) not in (3, 4) or not fields[0].startswith("slots-") or
                fields[1] != "nominal" or fields[2] not in ("issue-ready", "serial-ready") or
                (len(fields) == 4 and fields[3] != "spill-none")):
            continue
        paired = "/".join([*fields[:2], "first-use-" + fields[2], *fields[3:]])
        if positive(label) and positive(paired):
            return label, paired
    return None

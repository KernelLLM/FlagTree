"""Conditional bounds for changed scheduled work on a frozen Normal pair."""
from collections import Counter
from math import fsum, isclose, isfinite
import json
import re

from ...core.identity import digest
from ...core.profiles import deployment_limits
from . import resident_bounds
from .workload_bounds import workload_bounds
from .batch_return import packet_upper as _packet_count, return_classes as _return_classes


SCHEMA = "paired-memory-calendar-service-v1"
LINEAR = "global-buffer-linear-pricing-unvalidated"
_WAIT_GROUPS = "multi-packet-backend-wait-groups-unmeasured"
WORKLOAD = "unvalidated-workload-geometry-prices"
_BUFFER_WARNINGS = {_WAIT_GROUPS, "cross-cta-read-address-reuse-unproved",
                    WORKLOAD}
_REFERENCE_LIMITS = {LINEAR, "buffer-static-masked-packet-composition"}
_REGIONS = "layout-region-pricing-unvalidated"
_MEMORY = re.compile(r"cta(\d+):w(\d+):(\d+):(?:hcug|amdg|amdgpu)\.buffer_(load|store)(:buffer_packet\d+)?\Z")
_ISSUE = re.compile(r"cu(\d+):slot(\d+):wave(\d+):memory_issue\Z")
_LINK = "global_device"
_REPLICA = "replicated_read_cache"


def _time(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _near(left, right):
    return isclose(left, right, rel_tol=1e-9, abs_tol=1e-10)


def _fallback(reason, **data):
    return dict(schema=SCHEMA, eligible=False, reason=reason, **data)


def _work(raw):
    """Check the byte and packet inventory before trusting individual reservations."""
    domain = raw.get("buffer_service_domain_diagnostics") or {}
    if (domain.get("reference_bytes_scope") != "model segments before device-service adjustments"
            or domain.get("grid_ctas") != raw["grid_ctas"]
            or domain.get("waves_per_cta") != raw["num_warps"]
            or domain.get("reference_bytes_are_hardware_transactions") is not False
            or domain.get("hardware_cache_hits_claimed") is not False
            or domain.get("hardware_wait_groups_claimed") is not False
            or set(domain.get("warnings", ())) - _BUFFER_WARNINGS):
        raise ValueError("unbound-buffer-domain")
    rows = {}
    for item in domain["operations"]:
        op = item["operation"]
        if (type(op) is not int or op < 0 or op in rows or item["reference_counts_available"] is not True
                or item.get("direction") not in ("load", "store")
                or any(type(item[k]) is not int or item[k] < 0 for k in (
                    "wave_packets", "wave_batches", "primary_reference_bytes", "replica_reference_bytes"))
                or not 0 < item["wave_batches"] <= item["wave_packets"]
                or not item["primary_reference_bytes"] + item["replica_reference_bytes"]):
            raise ValueError("unbounded-packet-or-replica-work")
        rows[op] = item
    if not rows:
        raise ValueError("missing-active-packet-work")
    return rows


def _region_price_identity(raw):
    """Carry no-copy register proofs and typed ordinary external price terms."""
    region = raw.get("layout_region_pricing") or {}
    aliases = region.get("register_forwarding") or ()
    extern = region.get("extern_scratch_proofs") or ()
    quotes = region.get("extern_price_quotes") or ()
    if (not (aliases or extern) or region.get("target_candidate_timings_used") is not False
            or region.get("matrix_operand_regions")
            or any(x.get("cross_lane_or_wave_work") is not False or type(x.get("new_scratch_bytes")) is not int
                   or x["new_scratch_bytes"] != 0 for x in aliases)
            or any(x.get("typed_compute_price_required") is not True or x.get("new_scratch_bytes") != 0 for x in extern)
            or len(extern) != len(quotes)
            or len({x.get("operation") for x in extern}) != len(extern)
            or {x.get("operation") for x in extern} != {x.get("operation") for x in quotes}
            or any(x.get("ordinary_llvm_pipeline") is not True or x.get("target_candidate_timings_used") is not False
                   or x.get("evidence") not in ("measured", "assumption") or not x.get("source") or not x.get("key")
                   or not _time(x.get("latency_ns")) or not _time(x.get("rate_elements_per_ns_cu"))
                   or not x["rate_elements_per_ns_cu"] for x in quotes)):
        return None
    # Aliases are proved zero work. The external service uses the same
    # physical pricing key on the two arms even if the number of dynamic
    # tasks changes. That multiplicity remains in each scheduled graph.
    return digest(json.dumps(dict(scope=extern, prices=quotes), sort_keys=True, separators=(",", ":"))) if extern else ""


def _domain(raw, rates, *, upper, resident):
    # Changes to other unvalidated services have separate obligations.
    # A reference lower endpoint can assume instant completion of unpriced
    # buffer batches. The same omission would be unsafe on the candidate.
    limits = deployment_limits(raw)
    external_scope = _region_price_identity(raw) if _REGIONS in limits else ""
    if external_scope is not None:
        limits.discard(_REGIONS)
    multi = rates["grid_ctas"] > rates["compute_units"]
    if multi:
        if not resident.get("eligible"):
            raise ValueError(resident.get("reason") or "unproved-resident-contention")
        limits.discard("global-read-write-multiple-resident-rounds")
    unsupported = limits - ({LINEAR} if upper else _REFERENCE_LIMITS)
    if unsupported:
        raise ValueError(("unpriced-candidate-service:" if upper else "unpriced-reference-service:")
                         + ",".join(sorted(unsupported)))
    if raw.get("omitted_pure_work") != []:
        raise ValueError("incomplete-priced-task-graph")
    if (raw.get("repeated_grid") or raw.get("exact_cta_graph_reuse")
            or raw["grid_ctas"] != rates["grid_ctas"]):
        raise ValueError("unproved-resident-contention")
    if (not all(_time(rates[k]) and rates[k] for k in ("device_bytes_per_ns", "wave_packet_ns"))
            or type(rates["segment_bytes"]) is not int or rates["segment_bytes"] < 1):
        raise ValueError("invalid-memory-tariffs")
    work = _work(raw)
    replicas = sum(w["replica_reference_bytes"] for w in work.values())
    if (upper and replicas or replicas != raw.get("replica_cache_effective_bytes", 0)
            or replicas % rates["segment_bytes"]):
        raise ValueError("unbounded-replica-service")
    bound_returns, workload = _return_classes(raw, work, linear_required=LINEAR in limits)
    if replicas:
        bound_returns.clear()
    boxes, gap = {}, None
    if workload and not replicas and bound_returns != work.keys():
        try:
            boxes = workload_bounds(raw, rates, work, bound_returns)
            bound_returns.update(boxes)
        except (KeyError, TypeError, ValueError, ArithmeticError) as error:
            gap = str(error)
    if upper and bound_returns != work.keys() and not workload:
        if LINEAR in limits:
            raise ValueError("unpriced-candidate-service:" + LINEAR)
        if any(w["wave_packets"] != w["wave_batches"] for op, w in work.items() if op not in bound_returns):
            raise ValueError("unbounded-candidate-packet-wait")
        raise ValueError("unbound-candidate-return-endpoint")
    covered = []
    if upper and bound_returns == work.keys():
        if LINEAR in limits:
            covered.append(LINEAR)
        if boxes and workload:
            covered.append(WORKLOAD)
        if any(_packet_count(w) > 1 for w in work.values()):
            covered.append(_WAIT_GROUPS)
    return work, external_scope, bound_returns, workload, covered, boxes, gap


def _trace(raw, rates, work, bound_returns):
    graph, schedule = raw["service_graph"], raw["schedule"]
    if (graph.get("schema") not in ("early-service-graph-v1", "early-service-graph-v2")
            or graph.get("unit") != "ns" or schedule.get("available") is not True):
        raise ValueError("missing-complete-task-trace")
    nodes, events = graph["tasks"], schedule["tasks"]
    assignments = raw["cta_assignments"]
    grid = raw["grid_ctas"]
    if len(nodes) != raw["service_task_count"] or len(events) != len(nodes) or len(assignments) != grid:
        raise ValueError("incomplete-task-inventory")
    owners = []
    for cta, assignment in enumerate(assignments):
        end = assignment.get("end_task")
        if (assignment.get("begin_task") != len(owners) or type(end) is not int
                or not len(owners) <= end < len(nodes) or assignment.get("cta") != cta
                or assignment.get("cu") != cta % rates["compute_units"] or assignment.get("resident_slot") != 0):
            raise ValueError("unmatched-cta-contention-domain")
        owners.extend([cta] * (end + 1 - len(owners)))
    channels = {r["id"]: r["channels"] for r in graph["resources"]}
    if (len(owners) != len(nodes) or len(channels) != len(graph["resources"]) or channels.get(_LINK) != 1
            or any(type(n) is not int or n <= 0 for n in channels.values())):
        raise ValueError("unmatched-device-link-domain")
    quotes = [None] * len(nodes)
    segments, tasks, replica_sites, whole_batches = Counter(), Counter(), set(), set()
    for event in events:
        i = event["id"]
        if type(i) is not int or not 0 <= i < len(nodes) or quotes[i] is not None:
            raise ValueError("invalid-scheduled-task-identity")
        node, cta = nodes[i], owners[i]
        start, duration, latency = event["start_ns"], event["duration_ns"], node["latency_ns"]
        delay = node.get("issue_release_delay_ns", 0)
        deps, issue_deps = node["dependencies"], node.get("issue_dependencies", ())
        demands = {x["resource"]: x["duration_ns"] for x in node["services"]}
        demands.update((name, duration) for name in node["holds"])
        if (node["id"] != i or node["label"] != event["label"] or len(demands) != len(node["services"]) + len(node["holds"])
                or any(not _time(t) for t in (start, duration, latency, delay, *demands.values()))
                or not _near(duration, max((latency, *demands.values()))) or delay > duration
                or not _near(event["finish_ns"], start + duration)
                or any(type(j) is not int or not 0 <= j < i for j in (*deps, *issue_deps))):
            raise ValueError("inconsistent-scheduled-task")
        active_issue = [name for name in demands if _ISSUE.fullmatch(name)]
        link, replica = demands.get(_LINK, 0.), demands.get(_REPLICA, 0.)
        memory = None
        if active_issue or link or replica or "buffer_packet" in node["label"]:
            match = _MEMORY.fullmatch(node["label"])
            if (not match or len(active_issue) != 1
                    or set(demands) - {*active_issue, _LINK, _REPLICA} or node["holds"]):
                raise ValueError("unbound-memory-task")
            location, wave, op = map(int, match.groups()[:3])
            direction, packet = match.groups()[3:]
            memory = op
            issue, = active_issue
            if (op not in work or location != cta or not 0 <= wave < raw["num_warps"]
                    or tuple(map(int, _ISSUE.fullmatch(issue).groups())) != (assignments[cta]["cu"], 0, wave)
                    or channels.get(issue) != 1):
                raise ValueError("unbound-wave-issue-domain")
            if direction != work[op]["direction"]:
                raise ValueError("unmatched-buffer-return-direction")
            if op in bound_returns:
                batch = (op, location, wave)
                if packet or (_packet_count(work[op]) > 1 and batch in whole_batches):
                    raise ValueError("unbound-whole-packet-batch")
                if latency < demands[issue] or delay > demands[issue]:
                    raise ValueError("unbound-whole-batch-service")
                whole_batches.add(batch)
            physical_segments = link * rates["device_bytes_per_ns"] / rates["segment_bytes"]
            whole_segments = round(physical_segments)
            if link and (whole_segments <= 0 or abs(physical_segments - whole_segments) > 1e-7):
                raise ValueError("unbound-segment-reservation")
            tasks[op] += 1
            segments[op] += whole_segments
            if replica:
                replica_sites.add(op)
        reservations = {}
        for reservation in event["reservations"]:
            name, channel = reservation["resource"], reservation["channel"]
            if (name not in demands or name in reservations or type(channel) is not int
                    or not 0 <= channel < channels.get(name, 0)
                    or not _near(start, reservation["start_ns"])
                    or not _near(start + demands[name], reservation["end_ns"])):
                raise ValueError("unbound-resource-reservation")
            reservations[name] = channel
        if reservations.keys() != demands.keys():
            raise ValueError("partial-resource-reservations")
        quotes[i] = (start, duration, delay, latency, deps, issue_deps, demands, reservations, memory)
    if any(segments[op] * rates["segment_bytes"] != w["primary_reference_bytes"] or
           bool(w["replica_reference_bytes"]) != (op in replica_sites) or
           not w["wave_batches"] <= tasks[op] <= (w["wave_batches"] if op in bound_returns else w["wave_packets"])
           for op, w in work.items()):
        raise ValueError("unreconciled-packet-or-segment-coverage")
    for start, _, _, _, deps, issue_deps, _, _, _ in quotes:
        if (any(quotes[j][0] + quotes[j][1] > start and not _near(quotes[j][0] + quotes[j][1], start) for j in deps)
                or any(quotes[j][0] + quotes[j][2] > start and not _near(quotes[j][0] + quotes[j][2], start)
                       for j in issue_deps)):
            raise ValueError("inconsistent-scheduled-dependency")
    _check_cta_completion(nodes, quotes, assignments, bound_returns)
    if not _near(schedule["makespan_ns"], max(q[0] + q[1] for q in quotes)):
        raise ValueError("partial-scheduled-completion")
    return quotes, channels


def _check_cta_completion(nodes, quotes, assignments, bound_returns):
    """A native CTA drain must see completion of each bound load and store."""
    for assignment in assignments:
        begin, end = assignment["begin_task"], assignment["end_task"]
        if nodes[end]["label"] != f"cta{assignment['cta']}:complete":
            continue
        completed = {end}
        for i in range(end, begin - 1, -1):
            if i in completed:
                completed.update(j for j in quotes[i][4] if j >= begin)
            elif quotes[i][-1] in bound_returns:
                raise ValueError("unbound-cta-buffer-drain")


def _window_lower(tasks, channels, heads, durations, delays, bound_returns, *, bound_link):
    """Bound resource work confined between a dependency head and tail."""
    remaining = durations.copy()
    for i in reversed(range(len(tasks))):
        _, _, _, _, deps, issue_deps, _, _, _ = tasks[i]
        for j in deps:
            remaining[j] = max(remaining[j], durations[j] + remaining[i])
        for j in issue_deps:
            remaining[j] = max(remaining[j], delays[j] + remaining[i])
    by_resource = {name: [] for name in channels}
    for i, (_, _, _, _, _, _, demands, _, memory) in enumerate(tasks):
        for name, demand in demands.items():
            if demand > 0 and (memory is None or memory in bound_returns or bound_link and name == _LINK):
                by_resource[name].append((heads[i], max(0., remaining[i] - demand), demand))
    witness = dict(bound_ns=0., resource=None)
    for name, jobs in by_resource.items():
        if not jobs:
            continue
        jobs.sort(reverse=True)
        tails = sorted(set(job[1] for job in jobs))
        # Checking fewer windows only weakens the lower bound. Bound the
        # sweep cost on device-wide resources shared by many CTAs.
        if len(tails) > 17:
            tails = [tails[i * (len(tails) - 1) // 16] for i in range(17)]
        for tail in tails:
            busy = 0.
            for head, required_tail, demand in jobs:
                if required_tail >= tail:
                    busy += demand
                    bound = head + busy / channels[name] + tail
                    if bound > witness["bound_ns"]:
                        witness = dict(bound_ns=bound, resource=name, channels=channels[name],
                                       head_ns=head, tail_ns=tail, busy_channel_ns=busy)
    return witness


def _exposure(raw, rates, *, upper, resident, cut=None):
    work, external_scope, bound_returns, workload, covered, boxes, gap = _domain(
        raw, rates, upper=upper, resident=resident)
    tasks, channels = _trace(raw, rates, work, bound_returns)
    predicted = raw["predicted_kernel_time_ns"]
    if not _time(predicted) or not predicted:
        raise ValueError("unbound-completion-floor")
    floor = 0.
    if turnover := raw.get("cta_turnover_floor"):
        floor = turnover["floor_ns"]
        if not _time(floor):
            raise ValueError("unbound-completion-floor")
    if not _near(predicted, max(floor, raw["schedule"]["makespan_ns"])):
        raise ValueError("unbound-completion-floor")
    if cut:
        if floor or rates["grid_ctas"] > rates["compute_units"]:
            raise ValueError("unpaired-cross-cut-floor")
        # Keep every order edge. The possible cost of the serial cut is
        # factored out on *both* arms only after verified identity matching.
        for i in range(cut["first_task"], cut["last_task"] + 1):
            start, _, _, _, deps, releases, _, _, memory = tasks[i]
            if memory is not None:
                raise ValueError("unpaired-cut-memory-state")
            tasks[i] = (start, 0., 0., 0., deps, releases, {}, {}, None)
    if not upper and rates["grid_ctas"] > rates["compute_units"]:
        floor = 0.  # The nominal turnover policy is not an independent lower bound.
    # Rate uncertainty belongs to the profile. Geometry and concurrency remain
    # arm-specific. Cover a continuous interval, not just a set of sample points.
    # A larger issue reservation can always be retained idle on the upper arm.
    # On the lower arm it is only a resource floor, never an added memory delay.
    tariff = rates["wave_packet_ns"]
    results = []
    cuts = (0., tariff / 2, tariff) if rates.get("buffer_concurrency") else (0., tariff)
    for lo, hi in zip(cuts, cuts[1:]):
        results.append(_schedule(tasks, channels, floor, rates, work, bound_returns, workload, boxes,
                                 issue_rate=hi if upper else lo, upper=upper, residual=bool(cut)))
    # A serialized reference ceiling is used only to compare peer intervals.
    # A missing ceiling never licenses treating a lower bound as an exact time.
    ceiling = None
    if (not upper and bound_returns == work.keys() and not any(
            w["replica_reference_bytes"] for w in work.values())
            and "buffer-static-masked-packet-composition" not in deployment_limits(raw)):
        serial = []
        for _, duration, _, latency, _, _, demands, _, memory in tasks:
            if memory is not None:
                issue = next(x for x in demands if _ISSUE.fullmatch(x))
                box = boxes.get(memory)
                issue_ns = box["issue_ns"][1] if box else demands[issue]
                tail = box["residual_ns"][1] if box else max(0., latency - issue_ns)
                duration = max(duration, max(issue_ns, _packet_count(work[memory]) * tariff)
                               + demands.get(_LINK, 0.) + tail)
            serial.append(duration)
        ceiling = max(fsum(serial), predicted)
    worst = (max if upper else min)(results, key=lambda x: x["endpoint_ns"])
    return dict(worst, serialized_upper_ns=ceiling, covered_limits=covered, external_price_sha256=external_scope,
                batch_boxes=boxes, batch_gap=gap,
                issue_windows=[dict(lo=lo, hi=hi, endpoint_ns=q["endpoint_ns"])
                               for lo, hi, q in zip(cuts, cuts[1:], results)],
                physical_domain={key: rates[key] for key in (
                    "wave_packet_ns", "device_bytes_per_ns", "segment_bytes", "grid_ctas", "compute_units")},
                direction_sites=sorted((op, w["direction"]) for op, w in work.items()))


def _schedule(tasks, channels, floor, rates, work, bound_returns, workload, boxes, *, issue_rate, upper, residual):
    # The dependency-only envelope ignores resource wait on the reference.
    # On the candidate, keep the trace's fixed resource-channel assignment
    # and move each affected reservation later until feasible.
    tasks = list(tasks)
    order = sorted(range(len(tasks)), key=lambda i: (tasks[i][0], i)) if upper else range(len(tasks))
    finish, releases = [None] * len(tasks), [None] * len(tasks)
    heads, durations, delays = [0.] * len(tasks), [0.] * len(tasks), [0.] * len(tasks)
    available, issue_work, open_returns = {}, Counter(), Counter()
    budget_steps = [0] * len(tasks) if upper and workload and work.keys() != bound_returns else None
    resource_steps = {}
    for i in order:
        start, duration, delay, latency, deps, issue_deps, demands, reservations, memory = tasks[i]
        requests = {(name, channel): (0., demands[name])
                    for name, channel in reservations.items() if demands[name] > 0}
        if memory is not None:
            issue = next(name for name in demands if _ISSUE.fullmatch(name))
            priced = memory in bound_returns
            count = _packet_count(work[memory])
            link = demands.get(_LINK, 0.)
            if box := boxes.get(memory):
                at = int(upper)
                for price, values in ((demands[issue], box["issue_ns"]),
                                      (latency - demands[issue], box["residual_ns"])):
                    if ((price < values[0] and not _near(price, values[0]))
                            or (price > values[1] and not _near(price, values[1]))):
                        raise ValueError("return-outside-anchor-envelope")
                demands = dict(demands)
                demands[issue] = box["issue_ns"][at]
                latency = demands[issue] + box["residual_ns"][at]
                duration = max(latency, link)
                delay = duration if upper else 0.
            if upper:
                if priced:
                    issue_ns = max(demands[issue], count * issue_rate)
                    residual = max(0., latency - demands[issue])
                    if count == 1 and box is None:
                        # The exact single-packet completion already includes
                        # its calibrated transport. Charge the same link view once.
                        duration = max(duration, issue_ns + max(residual, link))
                    else:
                        # A workload box may come from a different geometry.
                        # Make no overlap assumption for its residual, even
                        # with one packet. Hold consumers until full return.
                        duration = max(duration, issue_ns + link + residual)
                else:
                    # The zero-price intercept is diagnostic. Move every
                    # affected issue/release by an unknown nonnegative budget.
                    open_returns[work[memory]["direction"]] += 1
                    issue_ns, duration = 0., link
                delay = duration
                requests[(issue, reservations[issue])] = (0., issue_ns)
                if _LINK in demands:
                    requests[(_LINK, reservations[_LINK])] = (issue_ns, link)
            else:
                issue_ns = demands[issue] if priced else 0.
                if priced:
                    issue_ns = max(issue_ns, work[memory]["packet_wait"].get("packets_per_wave_batch_min", 1)
                                   * issue_rate)
                    demands = dict(demands)
                    demands[issue] = issue_ns
                    duration = max(duration, issue_ns)
                    tasks[i] = (start, duration, delay, latency, deps, issue_deps, demands, reservations, memory)
                if not priced:
                    duration, delay = (link if workload else 0.), 0.
            issue_work[issue] += issue_ns
        ready = [finish[j] for j in deps] + [releases[j] for j in issue_deps]
        if any(value is None for value in ready):
            raise ValueError("unproved-resource-order")
        # The order comes from the frozen calendar. For break-even, derive
        # starts from the graph and resource constraints so the nominal
        # workload estimate cannot enter through the original start times.
        start = max(start if upper and budget_steps is None and not boxes and not residual else 0., *ready, 0.)
        if upper:
            start = max(start, *(available.get(key, 0.) - offset for key, (offset, _) in requests.items()), 0.)
            available.update((key, start + offset + reservation)
                             for key, (offset, reservation) in requests.items())
        if budget_steps is not None:
            # For a shared budget x an open task occupies the issue slot for
            # x, then starts its fixed link work at offset x. Both downstream
            # returns and the two reservation ends advance by at most x.
            extra = int(memory is not None and memory not in bound_returns)
            step = max((0, *(budget_steps[j] for j in (*deps, *issue_deps)),
                        *(resource_steps.get(key, 0) - extra * (key[0] == _LINK) for key in requests)))
            budget_steps[i] = step + extra
            resource_steps.update((key, step + extra) for key in requests)
        finish[i], releases[i] = start + duration, start + delay
        heads[i], durations[i], delays[i] = start, duration, delay
    window = None if upper else _window_lower(tasks, channels, heads, durations, delays, bound_returns,
                                              bound_link=workload)
    segments = sum(w["primary_reference_bytes"] for w in work.values()) // rates["segment_bytes"]
    return dict(endpoint_ns=max(floor, max(finish), (window or {}).get("bound_ns", 0.)),
                path_ns=max(finish), resource_window=window,
                wave_packets=sum(w["wave_packets"] for w in work.values()),
                wave_batches=sum(w["wave_batches"] for w in work.values()),
                projected_segments=segments,
                projected_segment_bytes=segments * rates["segment_bytes"],
                replica_reference_bytes=sum(w["replica_reference_bytes"] for w in work.values()),
                device_link_busy_ns=segments * rates["segment_bytes"] / rates["device_bytes_per_ns"],
                peak_wave_issue_busy_ns=max(issue_work.values(), default=0.),
                open_batch_tasks=dict(open_returns), max_open_budget_steps=max(budget_steps or [0]))


def observe(raw, rates, *, upper, cut=None):
    resident = resident_bounds.inspect(raw, rates)
    try:
        endpoint = _exposure(raw, rates, upper=upper, resident=resident, cut=cut)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as error:
        reason, _, scope = str(error).strip("'").partition(":")
        endpoint = _fallback(reason, **({"unsupported": scope.split(",")} if scope else {}))
    endpoint["residency"] = resident
    return endpoint


def paired_windows(left, right):
    """A common wave tariff varies across the entire profile interval.

    Each cell uses a dependency lower bound at its low end and a feasible
    padded calendar at its high end. Independent return boxes never cancel.
    The cells must form an exact partition, even when a cell is lossless.
    """
    a, b = left["issue_windows"], right["issue_windows"]
    if not a or len(a) != len(b) or left["physical_domain"] != right["physical_domain"]:
        raise ValueError("unpaired-rate-domain")
    current = 0.
    rows = []
    for old, new in zip(a, b):
        lo, hi = old["lo"], old["hi"]
        x, y = old["endpoint_ns"], new["endpoint_ns"]
        if (not all(_time(v) for v in (lo, hi, x, y)) or not min(x, y)
                or not lo == current == new["lo"] or not lo < hi == new["hi"]):
            raise ValueError("incomplete-rate-domain")
        current = hi
        rows.append(dict(lo=lo, hi=hi, reference_lower_ns=x, candidate_upper_ns=y,
                         delta_lower_ns=fsum((x, -y)), ratio_lower=x / y))
    if (current != left["physical_domain"]["wave_packet_ns"]
            or min(row["reference_lower_ns"] for row in rows) != left["endpoint_ns"]
            or max(row["candidate_upper_ns"] for row in rows) != right["endpoint_ns"]):
        raise ValueError("unbound-rate-domain")
    return rows


def compare(left, right):
    """Compare a reference path lower endpoint to a feasible candidate calendar.

    Both are conditional on the unchanged profile. A whole-result quote
    permits serialized replay even without native inter-packet wait groups.
    Unpriced candidate latency stays open and supplies a break-even only.
    """
    if left.get("residual") and right.get("residual"):
        from ...scheduling.ordinary_service import paired_serial_cut
        paired = paired_serial_cut(left.get("ordinary_local_scope"), right.get("ordinary_local_scope"))
        if (paired and all(side["residual"].get("trace_binding", {}).get("trace_sha256")
                           == side["ordinary_local_scope"]["trace_sha256"] for side in (left, right))):
            residual = compare(left["residual"], right["residual"])
            return dict(residual, common_service=paired, direction_only=True)
    if left.get("reason") or right.get("reason"):
        return _fallback(left.get("reason") or right["reason"],
                         reference=left, candidate=right,
                         reference_reason=left.get("reason"), candidate_reason=right.get("reason"),
                         reference_unsupported=left.get("unsupported"), candidate_unsupported=right.get("unsupported"),
                         reference_detail=left.get("detail"), candidate_detail=right.get("detail"))
    if left["physical_domain"] != right["physical_domain"] or left["direction_sites"] != right["direction_sites"]:
        return _fallback("unmatched-memory-operation-domain")
    if left["external_price_sha256"] != right["external_price_sha256"]:
        return _fallback("unmatched-ordinary-external-price")
    delta = fsum((left["endpoint_ns"], -right["endpoint_ns"]))
    if open_count := sum(right.get("open_batch_tasks", {}).values()):
        steps = right.get("max_open_budget_steps") or open_count
        # Each extra budget delays only the paths passing through its task.
        # The threshold applies to issue plus return together, above the
        # separately reserved segment/link demand.
        return _fallback("unpriced-candidate-buffer-return", reference=left, candidate=right,
                         covered_limits=[], conditional_model_only=True, hardware_time_claimed=False,
                         break_even=dict(known_service_allowance_ns=delta, open_tasks=open_count,
                                         max_budget_steps_on_path=steps,
                                         sufficient_budget_per_open_task_ns=max(0., delta) / steps,
                                         requires_strictly_smaller_bound=True))
    try:
        rows = paired_windows(left, right)
    except (KeyError, TypeError, ArithmeticError, ValueError):
        return _fallback("invalid-paired-service-windows")
    independent = delta
    delta = min(r["delta_lower_ns"] for r in rows)
    positive = all(r["delta_lower_ns"] > 0 and not _near(r["reference_lower_ns"], r["candidate_upper_ns"])
                   for r in rows)
    return dict(schema=SCHEMA, eligible=positive, rate_windows=rows,
                independent_lower_ns=independent, non_regressing=delta >= 0,
                reason=None if positive else "nonpositive-changed-service-bound",
                reference=left, candidate=right, delta_lower_ns=delta,
                work_delta={key: left[key] - right[key] for key in (
                    "wave_packets", "wave_batches", "projected_segments", "device_link_busy_ns")},
                covered_limits=right.get("covered_limits", []),
                conditional_model_only=True, hardware_time_claimed=False)

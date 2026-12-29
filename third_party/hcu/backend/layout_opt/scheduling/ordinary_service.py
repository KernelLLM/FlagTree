"""Trace-owned ordinary service work and exact cancellation of a serial cut."""

from collections import Counter, defaultdict
import json
from math import fsum, isfinite
import re

from ..analysis.control_pairing import _ALIAS, _alias_value, _normal_logical_text
from ..core.identity import digest
from ..core.pricing import ServicePrice
from ..core.profiles import STAGE, deployment_limits


SEMANTIC = "semantic-local-pricing-unvalidated"
REDUCTION = "local-reduction-component-pricing-unvalidated"
SCALAR = "plain-bf16-scalar-load-composition-unvalidated"
LIMITS = {SEMANTIC, REDUCTION, SCALAR}
_WAVE = re.compile(r"cta\d+:w\d+:(\d+):([^:]+)(?::.*)?\Z")
_REDUCE = re.compile(r"cta\d+:reduce(\d+):w\d+:(?:packet\d+:.*|component_complete)\Z")


def _fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _finite(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _inventory(raw, tasks):
    """Identify the emitted dynamic work from its typed native producer."""
    limits = deployment_limits(raw) & LIMITS
    if not limits:
        return limits, {}, {}
    by_op, reductions, scalar = defaultdict(list), defaultdict(list), []
    for node in tasks:
        label = node["label"]
        if wave := _WAVE.fullmatch(label):
            operation, name = wave.groups()
            by_op[int(operation)].append(node)
            if name == "tt.load" and any(s["resource"].endswith(":memory_issue") for s in node["services"]):
                scalar.append(node)
        elif reduction := _REDUCE.fullmatch(label):
            reductions[int(reduction[1])].append(node)

    found = {}
    if SEMANTIC in limits:
        layer = raw.get("semantic_local_pricing") or {}
        quotes = layer.get("quotes") or ()
        selected = {}
        if (layer.get("deployment_eligible") is False and layer.get("target_candidate_timings_used") is False
                and len({q["operation"] for q in quotes}) == len(quotes)):
            for q in quotes:
                name = q["key"].split("|", 1)[0]
                rows = by_op[q["operation"]]
                if not rows or any(_WAVE.fullmatch(r["label"])[2] != name for r in rows):
                    selected.clear()
                    break
                # Preserve typed lowering and all calibration keys. Warp
                # count is independently checked against the physical work.
                if q.get("waves_per_cta") != raw["num_warps"]:
                    selected.clear()
                    break
                terms = {key: value for key, value in q.items() if key not in ("operation", "waves_per_cta")}
                selected.update((r["id"], (SEMANTIC, terms)) for r in rows)
        if selected:
            found[SEMANTIC] = selected
    if REDUCTION in limits:
        selected = {}
        for row in raw.get("reduction_implementations", ()):
            if row.get("strategy") != "hcu-wave-typed-reduction-components-v1":
                continue
            price = row.get("local_reduction_pricing") or {}
            nodes = reductions[row["operation"]]
            if (not nodes or price.get("deployment_eligible") is not False
                    or price.get("target_candidate_timings_used") is not False
                    or any(n["id"] in selected for n in nodes)
                    or not any(":packet" in n["label"] for n in nodes)):
                selected.clear()
                break
            terms = {k: v for k, v in row.items() if k != "operation"}
            selected.update((n["id"], (REDUCTION, terms)) for n in nodes)
        if selected:
            found[REDUCTION] = selected
    if SCALAR in limits:
        layer = raw.get("scalar_memory") or {}
        counts = (layer.get("active_wave_requests") or {})
        if ({key for key, amount in counts.items() if key.startswith("load") and amount} == {"load_bf16"}
                and scalar and counts["load_bf16"] == len(scalar) and layer.get("source")
                and counts.get("load_bf16_masked", 0) == 0):
            found[SCALAR] = {n["id"]: (SCALAR, {"source": layer["source"], "signature": "load_bf16"})
                             for n in scalar}
    work = {}
    for records in found.values():
        if work.keys() & records.keys():
            raise ValueError("overlapping-local-service-obligations")
        work.update(records)
    return limits, found, work


def _serial_cut(tasks, work):
    """Every earlier task finishes before the block and every later task waits."""
    if not work:
        return None
    first, last = min(work), max(work)
    if len(work) != last - first + 1:
        return None
    hard, issue = [], []
    for i, node in enumerate(tasks):
        deps = node["dependencies"]
        releases = node.get("issue_dependencies", ())
        if node["id"] != i or any(type(j) is not int or not 0 <= j < i for j in (*deps, *releases)):
            return None
        hard.append(deps)
        issue.append(releases)
    ancestors = set(hard[first])
    for i in range(first - 1, -1, -1):
        if i in ancestors:
            ancestors.update(hard[i])
    if len(ancestors) != first:
        return None
    # An intervening task cannot finish the block before its last task.
    ancestors = set(hard[last])
    for i in range(last - 1, first - 1, -1):
        if i in ancestors:
            ancestors.update(hard[i])
    if any(i not in ancestors for i in range(first, last)):
        return None
    descendants = {last}
    for i in range(last + 1, len(tasks)):
        if descendants.intersection(hard[i]):
            descendants.add(i)
    if len(descendants) != len(tasks) - last:
        return None
    # For the residual calendar, all original cross-boundary dependencies
    # can therefore keep the complete-before boundary of the removed block.
    local = []
    for i in range(first, last + 1):
        node = tasks[i]
        label = node["label"]
        service = [(r["resource"], r["duration_ns"]) for r in node["services"]]
        if (node["holds"] or label.endswith((":admit", ":complete"))
                or any(not _finite(amount) for _, amount in service)
                or not _finite(node.get("latency_ns")) or not _finite(node.get("issue_release_delay_ns", 0.))
                or len({key for key, _ in service}) != len(service)):
            return None
        local.append(dict(terms=work[i], label=label, services=service, latency_ns=node["latency_ns"],
                          issue_release_delay_ns=node.get("issue_release_delay_ns", 0.),
                          dependencies=[j - first for j in hard[i] if j >= first],
                          issue_dependencies=[j - first for j in issue[i] if j >= first]))
    return dict(first_task=first, last_task=last, entry=first, exit=last,
                prefix_tasks=first, suffix_tasks=len(tasks) - last - 1, tasks=local)


def local_scope(raw, binding):
    """Report unresolved prices without treating scalar estimates as bounds."""
    tasks = raw["service_graph"]["tasks"]
    limits, by_family, work = _inventory(raw, tasks)
    if not limits:
        return None
    counts = Counter(family for family, _ in work.values())
    cut = _serial_cut(tasks, work) if limits == by_family.keys() else None
    resource_channels = {r["id"]: r["channels"] for r in raw["service_graph"]["resources"]}
    if cut is not None:
        resources = {name for node in cut["tasks"] for name, _ in node["services"]}
        cut["resource_channels"] = {name: resource_channels[name] for name in sorted(resources)}
        cut["scope_sha256"] = _fingerprint((cut["tasks"], cut["resource_channels"]))
        del cut["tasks"]
    nominal_work = Counter()
    for i in work:
        for r in tasks[i]["services"]:
            nominal_work[r["resource"]] += r["duration_ns"]
    return dict(schema="ordinary-local-trace-scope-v1", trace_sha256=binding["trace_sha256"],
                input_sha256=binding["input_sha256"], abi_sha256=binding["abi_sha256"],
                context_sha256=binding["context_sha256"], profile_sha256=binding["profile_sha256"],
                grid_ctas=raw["grid_ctas"], num_warps=raw["num_warps"], limits=sorted(limits),
                unbound_limits=sorted(limits - by_family.keys()), task_counts=dict(counts),
                work_sha256=_fingerprint([(tasks[i], work[i]) for i in sorted(work)]),
                nominal_completion_work_ns=fsum(tasks[i]["latency_ns"] for i in work),
                nominal_resource_work_ns=dict(nominal_work), serial_cut=cut,
                lower_ns=0., upper_ns=None, deployment_eligible=False)


def bound_local_prices(raw, scope, quotes):
    """Bind independent completion and issue intervals to every covered task."""
    if (not scope or scope["unbound_limits"] or not quotes
            or quotes.get("trace_sha256") != scope["trace_sha256"]):
        return None
    tasks = raw["service_graph"]["tasks"]
    _, _, work = _inventory(raw, tasks)
    prices = quotes.get("tasks") or {}
    if (prices.keys() != work.keys()
            or _fingerprint([(tasks[i], work[i]) for i in sorted(work)]) != scope["work_sha256"]):
        return None
    intervals = {}
    for task, quote in prices.items():
        node = tasks[task]
        price = quote.get("price")
        if (not isinstance(price, ServicePrice) or price.evidence != "bounded"
                or quote.get("label") != node["label"] or node["holds"]):
            return None
        resources = {d.resource: d.interval_bounds_ns for d in price.demands}
        demand = {d["resource"] for d in node["services"]}
        if len(resources) != len(price.demands) or resources.keys() != demand or None in resources.values():
            return None
        completion = price.latency_bounds_ns
        # Readiness always follows a task's start and precedes its completion.
        # Without an independently timed release give no early-release credit.
        duration = [max(completion[i], *(bounds[i] for bounds in resources.values())) if resources else completion[i]
                    for i in (0, 1)]
        intervals[task] = dict(duration_ns=duration, completion_ns=completion,
                               issue_release_ns=[0., duration[1]], resource_intervals_ns=resources,
                               source=price.source)
    # Serial order stays feasible when local tasks share a channel. This
    # bound prices the covered service in isolation; it cannot discharge a
    # different region, the whole calendar, or its global memory traffic.
    return dict(schema="ordinary-local-service-intervals-v1", trace_sha256=scope["trace_sha256"],
                covered_limits=scope["limits"], tasks=intervals,
                isolated_serial_upper_ns=fsum(row["duration_ns"][1] for row in intervals.values()),
                whole_calendar_covered=False, conditional_model_only=True)


def bind_normal_visits(scope, raw, module, native, context):
    """Bind visit identities to actual Normal operations and physical types."""
    if not scope.get("serial_cut") or SCALAR in scope["limits"]:
        # A common plain load also needs matched incoming cache state.
        return
    normal = module.str_nodebug()
    graph = json.loads(native.analyze_early_layout(module, context, STAGE, 1))
    if (graph.get("available") is not True or graph.get("passes_executed") != 0
            or graph.get("input_sha256") != digest(normal) or digest(normal) != scope["input_sha256"]
            or graph.get("execution_context_sha256") != digest(context)
            or digest(context) != scope["context_sha256"] or module.str_nodebug() != normal):
        raise ValueError("unbound-local-normal-operation-graph")
    nodes = {n["id"]: n for n in graph["nodes"]}
    values = {v["id"]: v["type"] for v in graph["values"]}
    if len(nodes) != len(graph["nodes"]) or len(values) != len(graph["values"]):
        raise ValueError("duplicate-normal-operation-or-value")
    if any(n["operation"].startswith(("scf.", "cf.")) for n in nodes.values()):
        # The task labels have no dynamic iteration index. Avoid aligning
        # visits from two different paths using a shared static operation ID.
        return
    normalized = digest(_normal_logical_text(normal, shared_views=True))
    aliases = {decl[1]: decl[2] for line in normal.splitlines() if (decl := _ALIAS.fullmatch(line))}
    cut = scope["serial_cut"]
    tasks = raw["service_graph"]["tasks"]
    matched = []
    for node in tasks[cut["first_task"]:cut["last_task"] + 1]:
        label = node["label"]
        if ordinary := _WAVE.fullmatch(label):
            ident, name = ordinary.groups()
        elif reduction := _REDUCE.fullmatch(label):
            ident, name = reduction[1], "tt.reduce"
        else:
            raise ValueError("unbound-local-task-operation")
        op = nodes[int(ident)]
        if op["operation"] != name:
            raise ValueError("mismatched-local-task-operation")
        physical_types = [[_alias_value(values[ident], aliases) for ident in op[field]]
                          for field in ("inputs", "outputs")]
        if any(not t or t.startswith("tensor<") and "#ttg." not in t for fields in physical_types for t in fields):
            raise ValueError("missing-local-operand-physical-type")
        matched.append([normalized, label, op["inputs"], op["outputs"], physical_types])
    scope["normal_visits_sha256"] = _fingerprint(matched)


def paired_serial_cut(reference, candidate, logical_visits=None):
    """Cancel only an isolated, identical cut with independently matched visits.

    The logical witness maps each complete ordered cut to the same operation,
    visit, operands and ownership identity in the frozen program.
    """
    if not reference or not candidate:
        return None
    lcut, rcut = reference.get("serial_cut"), candidate.get("serial_cut")
    if (not lcut or not rcut or reference.get("unbound_limits") or candidate.get("unbound_limits")
            or any(reference.get(key) != candidate.get(key) for key in (
                "schema", "context_sha256", "profile_sha256", "grid_ctas", "num_warps", "limits", "task_counts"))
            or lcut["scope_sha256"] != rcut["scope_sha256"]):
        return None
    if logical_visits is None:
        before, after = (arm.get("normal_visits_sha256") for arm in (reference, candidate))
    else:
        left, right = (logical_visits.get(arm["trace_sha256"]) for arm in (reference, candidate))
        if not left or left != right or len(left) != sum(reference["task_counts"].values()) or not all(left):
            return None
        before = after = _fingerprint(left)
    if not before or before != after:
        return None
    return dict(schema="paired-ordinary-serial-cut-v1", covered_limits=reference["limits"],
                shared_delta_ns=[0., 0.], shared_absolute_upper_ns=None,
                logical_visits_sha256=before,
                reference=dict(trace_sha256=reference["trace_sha256"], serial_cut=lcut),
                candidate=dict(trace_sha256=candidate["trace_sha256"], serial_cut=rcut),
                conditional_model_only=True)

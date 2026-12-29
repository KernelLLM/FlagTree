"""Reconcile a materialized calendar with its frozen scalar receipt."""

from copy import deepcopy
import json
import math

from ..core.identity import digest
from ..core.profiles import absolute_score, deployment_limits
from ..core.receipts import service_receipt


def _exchange_templates(raw):
    """Check the native single-round template expansion on the full graph."""
    graph = raw["service_graph"]
    tasks = graph["tasks"]
    assignments = raw["cta_assignments"]
    grid = raw["grid_ctas"]
    if (grid <= 1 or len(assignments) != grid or raw.get("repeated_grid")
            or raw.get("exact_cta_graph_reuse") or len(tasks) != raw["service_task_count"]):
        return False
    channels = {r["id"]: r["channels"] for r in graph["resources"]}
    if len(channels) != len(graph["resources"]):
        return False
    template = None
    begin = 0
    for cta, assignment in enumerate(assignments):
        end = assignment["end_task"]
        if (dict(cta=cta, cu=cta, resident_slot=0, begin_task=begin, end_task=end) != assignment
                or type(end) is not int or not begin <= end < len(tasks)):
            return False

        def resource(name):
            prefix = f"cu{cta}:"
            if name.startswith(prefix):
                return name[len(prefix):], channels[name]
            if name not in ("global_device", "replicated_read_cache"):
                raise ValueError("nonlocal-cta-template-resource")
            return name, channels[name]

        current = []
        for i in range(begin, end + 1):
            node = tasks[i]
            prefix = f"cta{cta}:"
            label = node["label"]
            if node["id"] != i or (label.startswith("cta") and not label.startswith(prefix)):
                return False
            hard = node["dependencies"]
            issue = node.get("issue_dependencies", ())
            if any(type(j) is not int or not begin <= j < i for j in (*hard, *issue)):
                return False
            current.append(dict(
                node, id=i - begin, label=label.removeprefix(prefix),
                dependencies=[j - begin for j in hard], issue_dependencies=[j - begin for j in issue],
                holds=[resource(name) for name in node["holds"]],
                services=[dict(request, resource=resource(request["resource"])) for request in node["services"]],
            ))
        if template is None:
            template = current
        elif current != template:
            return False
        begin = end + 1
    return begin == len(tasks)


def _exchange_template_receipt(raw, receipt, prior, catalog, wave_size):
    """Undo exactly the scalar native path's omitted exchange-count replication."""
    if (type(wave_size) is not int or wave_size <= 0 or not prior.get("exchange")
            or not receipt.get("exchange") or not _exchange_templates(raw)):
        return None
    single = deepcopy(raw["layout_exchange_capacity_accounting"])
    grid = raw["grid_ctas"]
    total_phases = 0
    for row in single["geometries"]:
        phases, amount, legacy = (row[k] for k in (
            "wave_phases", "projected_issued_lane_bytes", "legacy_charge_bytes_equivalent"))
        if (any(type(n) is not int or n <= 0 or n % grid for n in (phases, amount, legacy))
                or amount != phases * wave_size * row["lane_bytes"] * row["groups_per_wave"]
                or legacy != amount * row["bank_rounds"]):
            return None
        total_phases += phases
        row.update(wave_phases=phases // grid, projected_issued_lane_bytes=amount // grid,
                   legacy_charge_bytes_equivalent=legacy // grid)
    if total_phases != sum(node["label"].endswith((":lds_read", ":lds_write"))
                           for node in raw["service_graph"]["tasks"]
                           if ":convert" in node["label"]):
        return None
    normalized = service_receipt(dict(raw, layout_exchange_capacity_accounting=single), catalog,
                                 input_sha=receipt["input_sha256"], context_sha=receipt["context_sha256"],
                                 profile_sha=receipt["profile_sha256"])
    if normalized != prior:
        return None
    return dict(kind="exact-single-round-cta-template-expansion", cta_copies=grid,
                scalar_exchange_sha256=prior["exchange"]["proof_sha256"],
                full_exchange_sha256=receipt["exchange"]["proof_sha256"])


def reconcile(raw, scenario, row, catalog, *, profile_sha, context_sha, grid, wave_size, version):
    """Bind both forms to one materialized schedule and check the scalar freeze."""
    if raw.get("score_available") is not True:
        raise ValueError(raw.get("failure") or "native-trace-score-unavailable")
    fingerprint = row["physical_input_sha256"]
    prior = dict(scenario["service_receipt"], profile_sha256=profile_sha)
    fields = (("input_sha256", fingerprint), ("num_warps", row["num_warps"]),
              ("grid_ctas", grid), ("service_task_count", scenario["service_tasks"]),
              ("semantic_coverage", scenario["coverage"]))
    mismatch = [name for name, expected in fields if raw.get(name) != expected]
    times = (("critical_path_lower_bound_ns", scenario["critical_path_ns"]),
             ("resource_demand_lower_bound_ns", scenario["resource_demand_ns"]),
             ("predicted_kernel_time_ns", scenario["predicted_ns"]))
    mismatch.extend(name for name, expected in times if not math.isclose(raw[name], expected, rel_tol=1e-9))
    absolute_score(raw, profile_sha, context_sha, version)
    if deployment_limits(raw) != deployment_limits(scenario):
        mismatch.append("deployment_limits")
    receipt = service_receipt(raw, catalog, profile_sha=profile_sha, context_sha=context_sha, input_sha=fingerprint)
    receipt_mismatch = sorted(name for name in receipt.keys() | prior.keys() if receipt.get(name) != prior.get(name))
    expansion = None
    if not mismatch and receipt_mismatch == ["exchange"]:
        expansion = _exchange_template_receipt(raw, receipt, prior, catalog, wave_size)
        if expansion is not None:
            receipt_mismatch = []
    mismatch.extend("receipt." + name for name in receipt_mismatch)
    if mismatch:
        raise ValueError("changed-trace-coverage:" + ",".join(mismatch))
    graph, schedule, assignments = (raw[k] for k in ("service_graph", "schedule", "cta_assignments"))
    tasks = graph.get("tasks") or ()
    scheduled = schedule.get("tasks") or ()
    if (not tasks or len(tasks) != raw["service_task_count"] or len(scheduled) != len(tasks)
            or schedule.get("available") is not True or len(assignments) != grid
            or {e["id"] for e in scheduled} != set(range(len(tasks)))
            or any(t["id"] != i for i, t in enumerate(tasks))
            or any(e["label"] != tasks[e["id"]]["label"] for e in scheduled)):
        raise ValueError("missing-complete-task-trace")
    trace_sha = digest(json.dumps((receipt, graph, schedule, assignments), sort_keys=True, separators=(",", ":"),
                                  allow_nan=False))
    return dict(input_sha256=fingerprint, abi_sha256=row["normal_ttgir_sha256"],
                context_sha256=context_sha, profile_sha256=profile_sha, task_budget=scenario["task_budget"],
                trace_sha256=trace_sha, service_receipt=receipt, exchange_expansion=expansion)

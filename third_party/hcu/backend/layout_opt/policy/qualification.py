"""Typed admission obligations for a fixed pair of Normal layouts.

A schedule, its critical path and its service demand are correlated. They
answer different questions about the same comparison, never three votes.
"""
from math import isclose, prod

from ..core.cost import DIRECTION_ADMISSION, RESOURCE_ADMISSION_SOURCE, valid_cost
from ..core.identity import candidate_key
from ..core.path_comparison import bound_scenario_paths
from ..core.profiles import deployment_limits
from ..models.memory import paired_service
from ..scheduling.service_coverage import STATIC_MASK
from ..scheduling import request_queue
from .eligibility import MULTIPLE_RESIDENT_ROUNDS
from . import completion_delta

EVENT = "unified-event-calendar"
WIDTH = "ordinary-width-supply-v1"
LOCAL = "wave-reduction-locality-v2"
MARGIN = "candidate-advantage-below-minimum"
SUPPORTED = "service-supported-calendar"
DOMINANCE = "paired-local-dominance"
PACKETS = "multi-packet-backend-wait-groups-unmeasured"


def role(item, tier):
    """Describe the unit of the claim, irrespective of its producer's positive flag."""
    if tier == "constraint":
        return "constraint"
    if item["source"] == WIDTH:
        return "pressure"
    if item["source"] == RESOURCE_ADMISSION_SOURCE:
        return "work"
    if item["source"] == LOCAL:
        return "paired-paths"
    if item["source"] == "frozen-source-normal-service-v1":
        return "signed-difference"
    if tier in ("calendar", "conditional-calendar"):
        return "schedule"
    if tier in ("conditional-service", "bounded-service"):
        return "service"
    return "diagnostic"


def marginal(item):
    gain = item.get("conservative_speedup")
    return (item.get("source") == EVENT and item.get("comparable") is True
            and item.get("admitted") is False and item.get("rejection") == MARGIN
            and valid_cost(gain) and DIRECTION_ADMISSION.qualifies_speedup(gain))


def collect_domains(report, quote):
    """Recheck all producer guards masked by a margin miss on the same scored rows."""
    base = report["unified_baseline"]
    if not base or report.get("unified_minimum_speedup") == DIRECTION_ADMISSION.minimum_speedup:
        return
    rows = {candidate_key(row): row for row in report["unified_rows"]}
    checks = []
    for item in report["unified_event_evidence"]:
        if not marginal(item):
            continue
        row = rows[candidate_key(item)]
        # Reuse schedules and the exact same application checks. No new
        # search, new layout, global threshold change or second deployment.
        checked = quote(base, row, DIRECTION_ADMISSION)
        if checked is not None:
            checks.append(checked)
    if checks:
        report["event_domain_checks"] = checks


def _count(n):
    return type(n) is int and n >= 0


def _packet_work(left, right):
    """Check number of requests and payload, without translating groups into time."""
    a, b = left.get("counts"), right.get("counts")
    new = set(right.get("warnings") or ()) - set(left.get("warnings") or ())
    if new - {PACKETS}:
        return "uncovered-buffer-assumption", False
    if a is None and b is None and not new:
        return None, False
    fields = ("primary_bytes", "replica_bytes", "wave_packets", "wave_batches")
    if not a or not b or not all(_count(v.get(k)) for k in fields for v in (a, b)):
        return "unpaired-buffer-work", False
    if any(b[k] > a[k] for k in fields):
        return "larger-buffer-work", False
    if new:
        # Even one wait per packet on the candidate must fit within one
        # per batch on the reference. This bounds counts only, not stalls.
        if (not 0 < b["wave_packets"] <= a["wave_batches"]
                or not 0 < b["wave_batches"] <= b["wave_packets"]
                or b["replica_bytes"] >= a["replica_bytes"]):
            return "uncovered-packet-grouping", False
    return None, bool(new)


def _receipt(point, row, *, endpoint=False):
    proof = point.get("service_receipt") or {}
    placement = point.get("partition_placement") or {}
    tasks = point.get("service_tasks")
    if (not placement or point.get("failure") or "calendar_demand_pruned" in point or (placement.get("gap") and not endpoint)
            or placement.get("hard_veto") or proof.get("schema") != "layout-service-receipt-v1"
            or proof.get("status") != "scheduled" or proof.get("time_unit") != "ns"
            or not proof.get("context_sha256") or not proof.get("input_sha256")
            or proof["input_sha256"] != row.get("physical_input_sha256")
            or proof.get("profile_sha256") != point.get("profile_sha256")
            or (proof.get("memory") or {}).get("partial") is not False
            or not _count(tasks) or not tasks or proof.get("scheduled_tasks") != tasks):
        return None
    return proof


def _workload(point):
    receipt = point.get("service_receipt") or {}
    groups = (receipt.get("memory") or {}).get("wave_batches") or {}
    return (paired_service.WORKLOAD in ((receipt.get("buffer_domain") or {}).get("warnings") or ())
            or any(str(method).startswith("workload-") for method in groups))


def changed_service(old, new):
    """Aggregate method counts do not identify individual wave geometry."""
    if _workload(old) or _workload(new):
        return True
    if (deployment_limits(new) - deployment_limits(old)) & {STATIC_MASK, paired_service.LINEAR, PACKETS}:
        return True
    left, right = (p.get("service_receipt") or {} for p in (old, new))
    memory = [p.get("memory") or {} for p in (left, right)]
    if any(m.get("proof_sha256") or m.get("wave_batches") for m in memory) and memory[0] != memory[1]:
        return True
    counts = [(p.get("buffer_domain") or {}).get("counts") or {} for p in (left, right)]
    for field in ("primary_bytes", "replica_bytes", "wave_packets", "wave_batches"):
        a, b = (d.get(field) for d in counts)
        if _count(a) and _count(b) and b > a:
            return True
    a, b = old.get("service_tasks"), new.get("service_tasks")
    return _count(a) and _count(b) and b > a


def service_binding(point, row):
    receipt = point.get("service_receipt") or {}
    return dict(input_sha256=row.get("physical_input_sha256"), abi_sha256=row.get("normal_ttgir_sha256"),
                limits=sorted(_service_limits(point, receipt)),
                grid_ctas=(point.get("partition_placement") or {}).get("grid_ctas"),
                exchange_sha256=(receipt.get("exchange") or {}).get("proof_sha256"),
                region_sha256=(receipt.get("regions") or {}).get("proof_sha256"),
                context_sha256=receipt.get("context_sha256"), profile_sha256=point.get("profile_sha256"),
                memory_sha256=(receipt.get("memory") or {}).get("proof_sha256"),
                packet_sha256=(receipt.get("buffer_domain") or {}).get("proof_sha256"),
                tasks=point.get("service_tasks"), duration_ns=point.get("predicted_ns"),
                critical_path_ns=point.get("critical_path_ns"), demand_ns=point.get("resource_demand_ns"))


def _service_limits(point, receipt):
    return (deployment_limits(point) | set(receipt.get("deployment_limits") or ())
            | set((receipt.get("buffer_domain") or {}).get("warnings") or ()))


def collect_changed_services(report, compare):
    base = report["unified_baseline"]
    if not base:
        return
    rows = {candidate_key(row): row for row in report["unified_rows"]}
    rechecks = {candidate_key(item): item for item in report.get("event_domain_checks", ())}
    checks = []
    for item in report["unified_event_evidence"]:
        approved = item if item.get("admitted") else rechecks.get(candidate_key(item)) or {}
        if (item.get("source") != EVENT or approved.get("admitted") is not True
                or approved.get("post_layout_binding") or approved.get("window_comparison")
                or approved.get("completion_quote")
                or (approved.get("partition_placement_comparison") or {}).get("diagnostic_only") is False):
            continue
        row = rows[candidate_key(item)]
        paired = []
        for old, new in zip(base["scenarios"], row["scenarios"]):
            if not changed_service(old, new):
                continue
            left, right = _receipt(old, base), _receipt(new, row)
            if not left or not right:
                continue
            if not (_workload(old) or _workload(new) or marginal(item)
                    or _service_limits(old, left) or _service_limits(new, right)
                    or left.get("assumed_parameters") or right.get("assumed_parameters")):
                continue
            paired.append(dict(reference=service_binding(old, base), candidate=service_binding(new, row),
                               proof=compare(base, row, old, new)))
        if paired:
            checks.append(dict(num_warps=row["num_warps"], trial=row["trial"], profiles=paired))
    if checks:
        report["event_changed_service_checks"] = checks


def _paired_change(report, old, new, base, row, *, weak=False):
    a, b = (service_binding(point, arm) for point, arm in ((old, base), (new, row)))
    matches = [check["proof"] for item in report.get("event_changed_service_checks", ())
               if candidate_key(item) == candidate_key(row)
               for check in item["profiles"] if check["reference"] == a and check["candidate"] == b]
    if len(matches) != 1:
        return None, None
    proof, = matches
    if (proof.get("schema") != paired_service.SCHEMA or not (weak or proof.get("eligible") is True)
            or proof.get("conditional_model_only") is not True or proof.get("hardware_time_claimed") is not False):
        return None, proof
    if weak and proof.get("reason") not in (None, "nonpositive-changed-service-bound"):
        return None, proof
    before, after = proof.get("reference") or {}, proof.get("candidate") or {}
    if bool(before.get("trace_binding")) != bool(after.get("trace_binding")):
        return None, proof
    for point, arm, binding in ((old, before, a), (new, after, b)):
        trace = arm.get("trace_binding")
        if trace is None and (arm.get("batch_boxes") or arm.get("residency", {}).get("predecessors")):
            return None, proof
        if trace is not None:
            evaluated = (point.get("schedule_reuse") or {}).get("evaluated_profile_sha256", binding["profile_sha256"])
            if (not trace.get("trace_sha256") or trace.get("profile_sha256") != evaluated
                    or any(trace.get(k) != binding[k] for k in ("input_sha256", "context_sha256", "abi_sha256"))
                    or trace.get("task_budget") != point.get("task_budget")):
                return None, proof
    if (before.get("reason") or after.get("reason") or after.get("open_batch_tasks")
            or before.get("direction_sites") != after.get("direction_sites")
            or before.get("external_price_sha256") != after.get("external_price_sha256")):
        return None, proof
    try:
        windows = paired_service.paired_windows(before, after)
    except (KeyError, TypeError, ArithmeticError, ValueError):
        return None, proof
    if windows != proof.get("rate_windows") or not all(valid_cost(r["ratio_lower"]) for r in windows):
        return None, proof
    lower = min(r["delta_lower_ns"] for r in windows)
    if (lower != proof.get("delta_lower_ns") or lower < 0 or (lower == 0 and not weak)
            or any(r["delta_lower_ns"] and isclose(r["reference_lower_ns"], r["candidate_upper_ns"], rel_tol=1e-9)
                   for r in windows)):
        return None, proof
    return min(r["ratio_lower"] for r in windows), proof


def _covers(proof, required, binding):
    """A conditional interval can discharge only the work it actually covers."""
    if not required:
        return True
    if not proof or required - {STATIC_MASK, paired_service.LINEAR, PACKETS, paired_service.WORKLOAD}:
        return False
    endpoint = proof.get("candidate") or {}
    if endpoint.get("open_batch_tasks"):
        return False
    for source in (proof, endpoint):
        names = source.get("covered_limits")
        if (not isinstance(names, (list, tuple)) or not all(isinstance(x, str) for x in names)
                or not required.issubset(names)):
            return False
    if paired_service.WORKLOAD in required:
        if not endpoint.get("batch_boxes") or not endpoint.get("trace_binding"):
            return False
    if STATIC_MASK in required:
        hit = endpoint.get("static_packet_binding") or {}
        if (not hit.get("source") or not hit.get("input_sha256") or not hit.get("context_sha256")
                or hit["input_sha256"] != binding.get("input_sha256")
                or hit["context_sha256"] != binding.get("context_sha256")
                or not _count(hit.get("table_hits")) or not _count(endpoint.get("wave_batches"))
                or not 0 < hit["table_hits"] <= endpoint["wave_batches"]):
            return False
    return True


def _service_objection(ref_path, path, ref_demand, demand, ref_tasks, tasks, risky, marginal):
    """Compare validated, positive service endpoints under one relative precision.

    Summing the same service over different groups changes the last digits.
    A numerical tie cannot certify a shorter path or demonstrate demand growth.
    Integer work counts and independently checked receipt identities stay exact.
    """
    if not (risky or marginal):
        return None

    def higher(a, b):
        return a > b and not isclose(a, b, rel_tol=1e-9)

    growing = higher(demand, ref_demand)
    if risky and growing and tasks > ref_tasks:
        return "uncovered-path-service-tradeoff"
    if not higher(ref_path, path):
        return "no-critical-path-relief"
    if (higher(max(path, demand), max(ref_path, ref_demand))
            or (growing and not higher(path, demand))):
        return "exposed-service-bottleneck"
    if tasks >= ref_tasks:
        return "no-scheduled-work-relief"
    return None


def corroborate(report, base, row, item, checked, *, weak=False):
    """Recheck changed service under the same launch, irrespective of gain size.

    A resource may grow only inside the existing noncritical slack. A new
    deployment limit or a changed service domain invalidates that comparison.
    The returned ratios are separate diagnostics and are never multiplied.
    """
    result = dict(rule=SUPPORTED, floor=DIRECTION_ADMISSION.minimum_speedup, eligible=False)
    def stop(reason):
        return result | dict(reason=reason)

    if (item.get("source") != EVENT or not checked or candidate_key(checked) != candidate_key(item)
            or checked.get("source") != EVENT or checked.get("admitted") is not True
            or checked.get("rejection") or checked.get("blocked") or checked.get("comparable") is not True
            or item.get("post_layout_binding") or checked.get("post_layout_binding")
            or (report.get("frozen_logical_lineage") or {}).get("layout_only") is not True):
        return stop((checked or {}).get("rejection") or "missing-domain-check")
    if (not item.get("scenario_speedups") or any(checked.get(name) != item.get(name)
            for name in ("materialized_input_sha256", "conservative_speedup", "scenario_speedups",
                         "window_comparison", "completion_quote", "partition_placement_comparison", "ordinary_event_binding"))):
        return stop("changed-scenario-price")
    reference = dict(normal_sha256=base.get("physical_input_sha256"),
                     normal_with_abi_sha256=base.get("normal_ttgir_sha256"))
    binding = item.get("ordinary_event_binding") or {}
    if (binding.get("reference") != reference or row.get("ordinary_event_binding") != binding
            or not all(reference.values()) or binding.get("normal_sha256") != row.get("physical_input_sha256")
            or binding.get("normal_with_abi_sha256") != row.get("normal_ttgir_sha256")):
        return stop("unmatched-event-domain")
    expected = report.get("unified_profiles")
    a, b = base.get("scenarios") or (), row.get("scenarios") or ()
    if (not expected or len(set(expected)) != len(expected) or not all(expected)
            or not set(expected).issubset(item["scenario_speedups"])
            or any([p.get("profile_sha256") for p in side] != list(expected) for side in (a, b))):
        return stop("incomplete-profile-coverage")
    contexts, paths, loads, tasks, groups = set(), [], [], [], 0
    changed_ratios = []
    origin = report["frozen_logical_lineage"]
    if origin.get("fixed_program_sha256", report["fixed_program_sha256"]) != report["fixed_program_sha256"]:
        return stop("unmatched-program")
    endpoint = bool(item.get("window_comparison") or (item.get("partition_placement_comparison") and
                    item["partition_placement_comparison"].get("diagnostic_only") is False))
    completion = item.get("completion_quote") or {}
    if completion:
        times = (completion.get("reference_ns"), completion.get("candidate_ns"))
        if (not completion.get("model") or not all(map(valid_cost, times)) or
                not valid_cost(item["scenario_speedups"][expected[0]]) or
                not isclose(times[0] / times[1], item["scenario_speedups"][expected[0]], rel_tol=1e-12)):
            return stop("changed-completion-price")
    guarded = False
    for old, new in zip(a, b):
        if not endpoint and not item.get("completion_quote"):
            ref, alt = old.get("predicted_ns"), new.get("predicted_ns")
            ratio = item["scenario_speedups"].get(old.get("profile_sha256"))
            if (not all(map(valid_cost, (ref, alt, ratio))) or
                    not isclose(ref / alt, ratio, rel_tol=1e-12)):
                return stop("changed-scenario-price")
        left, right = _receipt(old, base, endpoint=endpoint), _receipt(new, row, endpoint=endpoint)
        if not left or not right:
            return stop("incomplete-service-receipt")
        contexts.update((left["context_sha256"], right["context_sha256"]))
        grid = old["partition_placement"].get("grid_ctas")
        if (len(contexts) != 1 or not _count(grid) or grid == 0
                or origin.get("context_sha256", left["context_sha256"]) != left["context_sha256"]
                or grid != new["partition_placement"].get("grid_ctas")):
            return stop("unmatched-execution-context")
        added = deployment_limits(new) - deployment_limits(old)
        if added - {paired_service.LINEAR, STATIC_MASK, PACKETS}:
            return stop("new-deployment-limit")
        if MULTIPLE_RESIDENT_ROUNDS in deployment_limits(old) | deployment_limits(new):
            window = checked.get("window_comparison") or {}
            if window.get("context_sha256") != left["context_sha256"] or window.get("grid_ctas") != grid:
                return stop("unproved-resident-windows")
        # Unvalidated coefficients can be shared by the two arms. A new
        # pricing regime, more packets or added exchanges need independent
        # coverage; counting identical profiles would not provide it.
        limits = _service_limits(old, left) | _service_limits(new, right)
        requires_box = _workload(old) or _workload(new)
        risky = bool(requires_box or limits or left.get("assumed_parameters") or right.get("assumed_parameters"))
        guarded |= risky
        exchanges = [p.get("exchange") or {} for p in (left, right)]
        if any("exchange" in str(reason) for reason in limits):
            counts = [p.get("geometries") for p in exchanges]
            if not all(map(_count, counts)):
                return stop("uncovered-exchange-capacity")
            if counts[1] and not exchanges[1].get("capacity_bound"):
                # Equal geometry counts alone cannot cancel bank or ownership changes.
                if (counts[1] != counts[0] or not exchanges[0].get("proof_sha256") or
                        exchanges[0]["proof_sha256"] != exchanges[1].get("proof_sha256")):
                    return stop("uncovered-exchange-capacity")
        issue, grouped = _packet_work(left.get("buffer_domain") or {}, right.get("buffer_domain") or {})
        work_issue = issue if risky or marginal(item) else None
        price_issue = None
        if paired_service.LINEAR in limits:
            earlier, later = (p["memory"].get("wave_batches") or {} for p in (left, right))
            if not earlier or not later or not all(map(_count, (*earlier.values(), *later.values()))):
                price_issue = "unbound-memory-service"
            elif (not left["memory"].get("proof_sha256") or
                  left["memory"]["proof_sha256"] != right["memory"].get("proof_sha256") or earlier != later):
                price_issue = "uncovered-memory-price-change"
        r, c = old.get("critical_path_ns"), new.get("critical_path_ns")
        d, e = old.get("resource_demand_ns"), new.get("resource_demand_ns")
        if not all(map(valid_cost, (r, c, d, e))):
            return stop(work_issue or price_issue or "missing-service-endpoint")
        service_issue = _service_objection(
            r, c, d, e, left["scheduled_tasks"], right["scheduled_tasks"], risky, marginal(item))
        # The new proof can discharge obligations that stopped the old
        # comparison. A covered calendar does not acquire a new veto.
        needed = set(added)
        if _workload(new):
            needed.add(paired_service.WORKLOAD)
        if work_issue == "uncovered-buffer-assumption" and _workload(new):
            warnings = (set((right.get("buffer_domain") or {}).get("warnings") or ())
                        - set((left.get("buffer_domain") or {}).get("warnings") or ()))
            if not warnings - {paired_service.WORKLOAD, PACKETS}:
                if PACKETS in warnings:
                    needed.add(PACKETS)
                work_issue = "changed-workload-geometry"
        if work_issue == "uncovered-packet-grouping":
            needed.add(PACKETS)
        obligation = ("new-deployment-limit" if added else None) or work_issue or price_issue or service_issue
        proof_ratio, proof = None, None
        if requires_box and not endpoint and not completion:
            obligation = obligation or "changed-workload-geometry"
        if (obligation or weak) and changed_service(old, new) and not endpoint and not completion:
            proof_ratio, proof = _paired_change(report, old, new, base, row, weak=weak)
        if weak and not proof_ratio:
            return stop("incomplete-paired-event-coverage")
        if proof is not None:
            result.setdefault("changed_service", []).append(dict(profile_sha256=old["profile_sha256"], proof=proof))
        # Compare all modeled schedules, with matched issue and bottleneck
        # endpoints. Never use a nominal prediction to clear an independent
        # paired loss, a new unbounded domain, or a physical launch veto.
        rates = (report.get("completion_rates") or {}).get(old["profile_sha256"])
        if (rates and not weak and not endpoint and not completion and not proof_ratio
                and not needed and not requires_box
                and work_issue in (None, "larger-buffer-work", "uncovered-packet-grouping")
                and not price_issue and not (proof or {}).get("rate_windows")):
            queues = request_queue.pair(report, old, new)
            scoped = completion_delta.calendar(old, new, rates, queues=queues)
            if scoped:
                result.setdefault("completion", []).append(dict(profile=old["profile_sha256"],
                                                                diagnostic=obligation, **scoped))
                if not scoped["non_regressing"]:
                    return stop("non-dominating-candidate")
                obligation = None
        if needed and (not proof_ratio or not _covers(proof, needed, service_binding(new, row))):
            return stop(obligation)
        if work_issue and work_issue not in {"larger-buffer-work", "uncovered-packet-grouping", "changed-workload-geometry"}:
            return stop(work_issue)
        if obligation and not proof_ratio:
            return stop(obligation)
        if proof_ratio:
            if proof.get("common_service"):
                result["direction_only"] = True
            else:
                changed_ratios.append(proof_ratio)
            if needed:
                result.setdefault("discharged_limits", []).append(
                    dict(profile_sha256=old["profile_sha256"], reasons=sorted(needed)))
        groups += int(grouped)
        paths.append(r / c)
        loads.append(max(r, d) / max(c, e))
        tasks.append(left["scheduled_tasks"] / right["scheduled_tasks"])
    supported = dict(eligible=True, reason=None, guarded=guarded, adjusted=endpoint or bool(completion),
                     profiles=len(paths), minimum_path_ratio=min(paths),
                     minimum_envelope_ratio=min(loads), minimum_task_ratio=min(tasks),
                     guarded_packet_profiles=groups)
    if changed_ratios:
        supported.update(guarded=True, minimum_changed_service_ratio=min(changed_ratios))
    return result | supported


def event_weak_dominance(report, base, row, item):
    """Recheck every profile, including those not vetoed by the strict review."""
    if (not item.get("admitted") or item.get("blocked") or item.get("rejection")
            or item.get("window_comparison") or item.get("completion_quote")):
        return None
    support = corroborate(report, base, row, item, item, weak=True)
    if not support["eligible"]:
        return None
    bounds = {}
    for point in support.get("changed_service", ()):
        proof = point["proof"]
        upper = proof["reference"].get("serialized_upper_ns")
        if not valid_cost(upper):
            return None
        for i, r in enumerate(proof["rate_windows"]):
            bounds[f'{point["profile_sha256"]}/{i}'] = [r["delta_lower_ns"], upper]
    return bounds or None


def local_dominance(report, base, row, item, check):
    """A same-width structural tie break. No ratio for the entire kernel is claimed."""
    audit = report.get("wave_locality") or {}
    key = candidate_key(row)
    if (item["source"] != LOCAL or not check.comparable or check.direction != "faster"
            or row["num_warps"] != base["num_warps"] or audit.get("tie") is not False
            or tuple(audit.get("reference") or ()) != candidate_key(base)
            or tuple(audit.get("winner") or ()) != key
            or (report.get("frozen_logical_lineage") or {}).get("layout_only") is not True
            or report.get("backend_attempts") or (report.get("wave_risk") or {}).get("removed")
            or (report.get("wave_risk") or {}).get("errors") or item.get("post_layout_binding")):
        return False
    records = [p for p in audit.get("checks", ()) if tuple(p.get("key") or ()) == key and p.get("accepted")]
    if len(records) != 1:
        return False
    proof = records[0]
    before, after = proof.get("before") or (), proof.get("after") or ()
    return (bool(proof.get("improved_regions")) and proof.get("extra_moves") == 0
            and _count(proof.get("saved_moves")) and proof["saved_moves"] > 0
            and _count(proof.get("removed")) and proof["removed"] > 0
            and len(before) == len(after) == 2
            and all(_count(a) and _count(b) and a >= b for a, b in zip(before, after)))


def local_weak_dominance(report, base, row, item, check):
    """Recheck a same-width structural saving across the complete paired domain."""
    audit = report.get("wave_locality") or {}
    lineage = report.get("frozen_logical_lineage") or {}
    program = report.get("fixed_program") or {}
    risk = report.get("wave_risk") or {}
    previous = audit.get("previous") or {}
    key = candidate_key(row)
    if (item.get("source") != LOCAL or not check or not check.comparable or check.blocked
            or check.direction != "non-regressing" or item.get("comparable") is not True
            or item.get("admitted") is not True or item.get("blocked") or item.get("rejection")
            or item.get("post_layout_binding") or item.get("resource_rejections")
            or candidate_key(item) != key or base["num_warps"] != row["num_warps"]
            or candidate_key(base) == key or audit.get("policy") != LOCAL or audit.get("tie") is not False
            or audit.get("unavailable") or tuple(audit.get("reference") or ()) != candidate_key(base)
            or tuple(audit.get("winner") or ()) != key
            or lineage.get("layout_only") is not True or not report.get("fixed_program_sha256")
            or lineage.get("fixed_program_sha256") != report["fixed_program_sha256"]
            or item.get("fixed_program_sha256", report["fixed_program_sha256"]) != report["fixed_program_sha256"]
            or not lineage.get("context_sha256") or lineage["context_sha256"] != program.get("execution_context_sha256")
            or item.get("context_sha256", lineage["context_sha256"]) != lineage["context_sha256"]
            or report.get("backend_attempts") or risk.get("removed") or risk.get("errors")):
        return None

    ref, arm = [dict(normal_sha256=side.get("physical_input_sha256"),
                     normal_with_abi_sha256=side.get("normal_ttgir_sha256")) for side in (base, row)]
    if (not all(ref.values()) or not all(arm.values()) or ref == arm
            or ref != audit.get("baseline") or arm != audit.get("candidate") or arm != item.get("locality_binding")
            or item.get("baseline_normal_sha256") != ref["normal_sha256"]
            or item.get("normal_projection_sha256") != arm["normal_sha256"]
            or item.get("width_reference_abi") != ref["normal_with_abi_sha256"]
            or item.get("width_candidate_abi") != arm["normal_with_abi_sha256"]
            or not base.get("materialized_input_sha256") or not row.get("materialized_input_sha256")
            or item.get("materialized_input_sha256") != row["materialized_input_sha256"]
            or previous.get("materialized_input_sha256") != row["materialized_input_sha256"]
            or (previous.get("num_warps"), previous.get("trial")) != key
            or previous.get("rejection") != "missing-reference-cost" or previous.get("resource_rejections")
            or previous.get("blocked") is not False or previous.get("admitted") is not False
            or previous.get("comparable") is not False):
        return None

    records = [p for p in audit.get("checks", ()) if tuple(p.get("key") or ()) == key]
    if len(records) != 1 or records[0].get("accepted") is not True or records[0].get("reason"):
        return None
    proof, = records
    # The producer's accepted structural check binds identical control,
    # memory and regional work domains and rules out added cross-region moves.
    before, after = proof.get("before"), proof.get("after")
    regions = proof.get("improved_regions")
    if (not isinstance(regions, (list, tuple)) or not regions
            or not all(isinstance(region, str) and region for region in regions)
            or not _count(proof.get("extra_moves")) or proof["extra_moves"] != 0
            or not _count(proof.get("saved_moves")) or proof["saved_moves"] == 0
            or not _count(proof.get("removed")) or proof["removed"] == 0
            or not all(isinstance(side, (list, tuple)) and len(side) == 2 for side in (before, after))
            or not all(_count(a) and _count(b) and a >= b > 0 for a, b in zip(before, after))):
        return None

    paired = proof.get("paired") or {}
    grid = program.get("grid")
    if (not isinstance(paired, dict) or not isinstance(grid, (list, tuple)) or not grid
            or not all(_count(n) and n for n in grid)
            or paired.get("grid") != prod(grid)):
        return None
    bounds = bound_scenario_paths(paired, dict(reference=ref, candidate=arm), check, admission=DIRECTION_ADMISSION)
    if not bounds or not any(low > 0 for low, _ in bounds.values()):
        return None
    return dict(bounds=bounds, grid_ctas=paired["grid"], improving_ctas=check.improving_ctas,
                removed=proof["removed"], saved_moves=proof["saved_moves"],
                extra_moves=proof["extra_moves"], improved_regions=regions)


def reconcile(info, item, peers):
    """Conjoin same-basis assurances. A conflicting kernel price causes abstention.

    Only externally bound, same-pair kernel comparisons reach this function.
    No partial service projection can veto the entire candidate here.
    """
    if not peers or not info["qualified"] or item.get("post_layout_binding"):
        return
    prices = item.get("scenario_speedups") or {}
    conflicts, agreeing = set(), set()
    floor = info["minimum_speedup"]
    for peer in peers:
        values = peer.get("scenario_speedups") or {}
        if (peer.get("source") == item["source"] or not peer.get("comparable")
                or not peer.get("calibration_sha256") or peer.get("rejection") not in (None, "below-adoption-margin")
                or not values or not all(valid_cost(x) for x in values.values())):
            continue
        matched = (item.get("basis") and item.get("basis") == peer.get("basis")
                   and item.get("scope") and item.get("scope") == peer.get("scope")
                   and set(prices) == set(values))
        if (matched and min(values.values()) <= 1) or (max(values.values()) <= 1 and min(values.values()) < 1):
            conflicts.add(peer["source"])
        elif (matched and valid_cost(floor)
              and valid_cost(peer.get("conservative_speedup"))):
            agreeing.add(peer["source"])
            floor = min(floor, peer["conservative_speedup"], *values.values())
    if agreeing:
        info.update(minimum_speedup=floor, common_basis_checks=sorted(agreeing))
        if not DIRECTION_ADMISSION.qualifies_speedup(floor):
            info.update(qualified=False, reason="joint-price-below-margin")
    if conflicts:
        info.update(qualified=False, reason="contradictory-bound-kernel-price", conflicts=sorted(conflicts))

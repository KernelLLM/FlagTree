"""Pair-local recovery of resident-window comparisons for the v2 calendar.

No per-row applicability is changed. A conditional comparison is not an
absolute time or a pruning bound for another candidate.
"""

from collections import Counter
from math import isclose, prod

from ..core.cost import DEFAULT_ADMISSION, SECONDARY_ADMISSION, WaveCost, resource_capacity_losses, valid_cost
from ..core.identity import event_input_identity
from ..core.profiles import UNIFIED_V2, deployment_limits
from ..models.partition_placement import UNRESOLVED
from .eligibility import MULTIPLE_RESIDENT_ROUNDS

_MIXED = "buffer-mixed-resident-cta-windows"
_EXCHANGE = "layout-exchange-cu-capacity-sensitivity-unvalidated"


def _bound(row, point, context, grid):
    receipt = point.get("service_receipt") or {}
    scope = point.get("partition_placement") or {}
    memory = receipt.get("memory") or {}
    return (not row.get("failure") and not row.get("ordinary_event_identity_conflict")
            and not point.get("failure") and "calendar_demand_pruned" not in point
            and receipt.get("status") == "scheduled" and receipt.get("context_sha256") == context
            and row.get("input_sha256") and row.get("materialized_input_sha256")
            and receipt.get("input_sha256") == event_input_identity(row)
            and valid_cost(receipt.get("scheduled_tasks"))
            and memory.get("mode") == "workload-v1" and not memory.get("wave_batches")
            and scope.get("hard_veto") is False
            and receipt.get("profile_sha256") == point.get("profile_sha256")
            and set(receipt.get("deployment_limits", ())) == deployment_limits(point)
            and memory.get("partial") is False and memory.get("proof_sha256")
            and scope.get("waves_per_cta") == row["num_warps"]
            and scope.get("grid_ctas") == grid and scope.get("partitions") == 4
            and scope.get("compute_units") == 80
            and all(valid_cost(point.get(k)) for k in (
                "predicted_ns", "critical_path_ns", "resource_demand_ns", "valu_partition_demand_ns")))


def _common_payload(left, right):
    a, b = (s.get("buffer_domain") or {} for s in (left, right))
    if not a and not b:
        return True
    x, y = (d.get("counts") or {} for d in (a, b))
    return (a.get("operations") == b.get("operations") and not a.get("warnings") and not b.get("warnings")
            and valid_cost(x.get("primary_bytes")) and x["primary_bytes"] == y.get("primary_bytes")
            and all(x.get(k) == y.get(k) == 0 for k in ("replica_bytes", "known_repeated_reference_bytes")))


def window_comparison(baseline, candidate, evaluator, *, diagnostics=None, admission=DEFAULT_ADMISSION):
    """Return (reference, alternative, audit) or keep the original missing quote."""
    if getattr(evaluator, "policy", None) != UNIFIED_V2:
        return None
    if (not getattr(evaluator, "has_partition_issue_bounds", False)
            or evaluator.partitions != 4 or evaluator.compute_units != 80 or not evaluator.grid):
        return None
    pair = _compare(baseline, candidate, evaluator.context_sha, prod(evaluator.grid),
                    [p[1] for p in evaluator.profiles], admission=admission)
    # A lower issue floor does not price launch, memory overlap or completion.
    # Preserve the ordinary missing quote and the existing resource review.
    if pair and pair[2]["scope"] == "balanced-valu-service":
        if diagnostics is not None:
            diagnostics["partition_service_review"] = dict(pair[2], diagnostic_only=True)
        return None
    return pair


def _compare(baseline, candidate, context, launch_ctas, expected_profiles, *, admission=DEFAULT_ADMISSION):
    left, right = baseline["scenarios"], candidate["scenarios"]
    if len(left) != 6 or len(right) != 6 or baseline.get("trial") != 0:
        return None
    limits = deployment_limits(left[0])
    gap = (left[0].get("partition_placement") or {}).get("gap")
    if MULTIPLE_RESIDENT_ROUNDS in limits and not gap:
        mode = "matched-resident-rounds"
    elif limits == {_MIXED} and gap == UNRESOLVED:
        mode = "placement-independent-path"
    else:
        return None
    w, v = baseline["num_warps"], candidate["num_warps"]
    if v not in (4, 8, 16) or (mode == "matched-resident-rounds" and (w not in (8, 16) or v >= w)):
        return None
    grid = (left[0].get("partition_placement") or {}).get("grid_ctas")
    profiles = [x.get("profile_sha256") for x in left]
    if (not context or type(grid) is not int or grid <= 80 or not all(profiles)
            or launch_ctas != grid or len(set(profiles)) != 6 or profiles != expected_profiles):
        return None
    old, new, modes = [], [], []
    for profile, x, y in zip(profiles, left, right, strict=True):
        if (y.get("profile_sha256") != profile or not _bound(baseline, x, context, grid)
                or not _bound(candidate, y, context, grid) or y["partition_placement"].get("gap")
                or x["partition_placement"].get("gap") != gap):
            return None
        l, r = x["service_receipt"], y["service_receipt"]
        a, b = l.get("exchange") or {}, r.get("exchange") or {}
        if (not a.get("proof_sha256") or not b.get("proof_sha256")
                or a.get("scenario") != b.get("scenario") or not _common_payload(l, r)
                or l["memory"]["proof_sha256"] != r["memory"]["proof_sha256"]):
            return None
        modes.append(a.get("scenario"))
        if mode == "matched-resident-rounds":
            # Only compare complete CTA placements with a common window limitation.
            # An uncalibrated exchange can disappear, never be introduced.
            if (deployment_limits(x) not in ({MULTIPLE_RESIDENT_ROUNDS}, {MULTIPLE_RESIDENT_ROUNDS, _EXCHANGE})
                    or deployment_limits(y) != {MULTIPLE_RESIDENT_ROUNDS}
                    or a.get("geometries") is None or b.get("geometries") != 0
                    or y["critical_path_ns"] >= x["critical_path_ns"]
                    or any(y[k] > x[k] and not isclose(y[k], x[k], rel_tol=1e-9)
                           for k in ("resource_demand_ns", "valu_partition_demand_ns"))):
                return None
            before = x["predicted_ns"]
        else:
            # Narrow CTA placement is unknown. Never use the assumed partition
            # assignment as evidence: charge only the reference dependency path.
            if (w not in (1, 2) or deployment_limits(x) != {_MIXED} or deployment_limits(y) != {_MIXED}
                    or not l.get("buffer_domain") or candidate["trial"] != 0
                    or a.get("geometries") != 0 or b.get("geometries") != 0):
                return None
            before = min(x["critical_path_ns"], x["predicted_ns"])
        old.append((profile, before))
        new.append((profile, y["predicted_ns"]))
    if Counter(modes) != {"legacy": 3, "wave-only": 3}:
        return None
    weakest = min(x / y for (_, x), (_, y) in zip(old, new))
    if mode == "placement-independent-path" and not admission.qualifies_speedup(weakest):
        # Only a single wave per reference CTA eliminates intra-CTA skew.
        # Compare equal units, never a service bound against a full calendar.
        if (w, v) != (1, 4):
            return None
        old, new = [], []
        for profile, x, y in zip(profiles, left, right, strict=True):
            if (x["critical_path_ns"] <= y["critical_path_ns"]
                    or not admission.qualifies_speedup(x["predicted_ns"] / y["predicted_ns"])):
                return None
            for point, costs in ((x, old), (y, new)):
                scope = point["partition_placement"]
                quote = scope.get("balanced_valu") or {}
                value = quote.get("service_ns")
                if (not valid_cost(value) or quote.get("waves") != grid * scope["waves_per_cta"]
                        or quote.get("partitions") != scope["compute_units"] * scope["partitions"]
                        or not isclose(value, point["valu_partition_demand_ns"], rel_tol=1e-9)
                        or not isclose(value, point["resource_demand_ns"], rel_tol=1e-9)
                        or value < point["critical_path_ns"] or value > point["predicted_ns"]):
                    return None
                costs.append((profile, value))
        mode = "balanced-valu-service"
        weakest = min(x / y for (_, x), (_, y) in zip(old, new))
    # Do not turn inconclusive diagnostics into new vetoes. Only a narrower
    # T0 can request the existing secondary pass.
    floor = admission if admission.minimum_speedup == 1 else SECONDARY_ADMISSION
    if not floor.qualifies_speedup(weakest):
        return None
    if admission.minimum_speedup != 1 and not DEFAULT_ADMISSION.qualifies_speedup(weakest) and (v >= w or candidate["trial"] != 0):
        return None
    return (WaveCost(mode, tuple(old)), WaveCost(mode, tuple(new)),
            dict(scope=mode, scenario_count=len(old), weakest=weakest, whole_kernel_time=False,
                 context_sha256=context, grid_ctas=grid))


def window_service_advantage(report, choice, baseline, candidate, observation):
    """Recheck the exact pair for reserve-service when the exchange disappears.

    Use the reference VALU demand alone against all new service bounds.
    The exchange estimate and the nominal calendar cannot supply the gain.
    """
    audit = choice.get("window_comparison") or {}
    if (report.get("layout_opt_policy") != UNIFIED_V2 or audit.get("scope") != "matched-resident-rounds"
            or resource_capacity_losses(observation.get("reasons") or ())
            or choice.get("comparison_kind") != "conditional-calendar"
            or choice.get("whole_kernel_time") is not False
            or not candidate.get("materialized_input_sha256")
            or candidate["materialized_input_sha256"] != choice.get("materialized_input_sha256")):
        return None
    pair = _compare(baseline, candidate, audit.get("context_sha256"), audit.get("grid_ctas"),
                    report.get("unified_profiles"))
    if not pair or pair[2] != audit:
        return None
    gains = []
    for x, y in zip(baseline["scenarios"], candidate["scenarios"], strict=True):
        a, b = (p["service_receipt"]["exchange"] for p in (x, y))
        if (deployment_limits(x) != {MULTIPLE_RESIDENT_ROUNDS, _EXCHANGE}
                or not valid_cost(a.get("geometries")) or a.get("capacity_bound") is not False
                or b.get("capacity_bound") is not False):
            return None
        gains.append(min(x["valu_partition_demand_ns"], x["resource_demand_ns"]) /
                     max(y["critical_path_ns"], y["resource_demand_ns"], y["valu_partition_demand_ns"]))
    return min(gains)

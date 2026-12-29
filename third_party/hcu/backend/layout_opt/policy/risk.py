"""Optional post-ranking guards for the unified Wave queue. No target timings."""
from math import isclose, isfinite

from ..core.profiles import deployment_limits as _deployment_limits
from ..core.identity import candidate_key
from ..scheduling.evaluator import score_resource_fallback
from ..core.cost import MINIMUM_SPEEDUP
from .window_evidence import window_service_advantage
from .completion_review import completion_conflicts
from .paired_service import review_service
from ..core.observations import read_model as _read_model

MODES = ("off", "reserve", "reversal", "both", "strict", "reserve-strict", "reserve-service")
RESERVE = "lost-normal-ready-wave-reserve-under-register-overflow"
REVERSAL = "event-resource-reversal"
EVENT = "unified-event-calendar"
BUFFER_OVERLAP = "buffer-read-write-admission-overlap-unvalidated"
OVERLAP_CONFLICT = "secondary-unverified-overlap-without-resource-gain"


def _positive(x):
    return isinstance(x, (int, float)) and isfinite(x) and x > 0


def reversal(choice, view, strict=False, *, eligibility=MINIMUM_SPEEDUP):
    """Require matched demand prices and an adverse change in every recorded scenario."""
    if (choice["source"] != EVENT or not choice.get("comparable") or not choice.get("admitted")
            or not _positive(choice.get("conservative_speedup")) or choice["conservative_speedup"] < eligibility
            or not view.get("comparable") or not view.get("supply_comparable")
            or not {"per-CTA-demand-increases", "shared-scenarios-regression"}.issubset(view.get("reasons", ()))):
        return False
    ratios = view.get("scenarios") or {}
    if not {"nominal", "eight-trip"}.issubset(ratios):
        return False
    limit = 1.0 if strict else 1.0 / MINIMUM_SPEEDUP
    return all(_positive(x) and x < limit for x in (*ratios.values(), view.get("envelope_speedup")))


def _paired_bounds(reference, alternative, *, require_overlap=False):
    """Only compare complete, unpruned prices for the same sequence of profiles."""
    before, after = reference.get("scenarios"), alternative.get("scenarios")
    if (reference.get("failure") or alternative.get("failure") or not before or not after
            or len(before) != len(after)):
        return None
    bounds = []
    for ref, alt in zip(before, after):
        profile = ref.get("profile_sha256")
        if (not profile or alt.get("profile_sha256") != profile or ref.get("failure") or alt.get("failure")
                or "calendar_demand_pruned" in ref or "calendar_demand_pruned" in alt):
            return None
        if require_overlap:
            if BUFFER_OVERLAP not in _deployment_limits(ref) or BUFFER_OVERLAP not in _deployment_limits(alt):
                return None
        elif _deployment_limits(ref) != _deployment_limits(alt):
            return None
        path, demand = ref.get("critical_path_ns"), ref.get("resource_demand_ns")
        new_path, new_demand = alt.get("critical_path_ns"), alt.get("resource_demand_ns")
        if not all(_positive(x) and not isinstance(x, bool) for x in (path, demand, new_path, new_demand)):
            return None
        bounds.append((path, demand, new_path, new_demand))
    return bounds


def service_advantage(reference, alternative):
    """Require a shorter critical path and a lower service bound in every paired profile."""
    bounds = _paired_bounds(reference, alternative)
    if not bounds:
        return None
    gains = []
    for path, demand, new_path, new_demand in bounds:
        if new_path >= path or (new_demand > demand and not isclose(new_demand, demand, rel_tol=1e-9)):
            return None
        gain = max(path, demand) / max(new_path, new_demand)
        if not _positive(gain):
            return None
        gains.append(gain)
    return min(gains)


def _matched_baseline(report):
    """Bind comparisons to the exact frozen ordinary reference."""
    pool = report["unified_cost"]
    base = report.get("unified_baseline") or {}
    identity = pool.get("reference_identity") or {}
    if (tuple(pool.get("reference") or ()) != (base.get("num_warps"), base.get("trial"))
            or any(not identity.get(k) or base.get(k) != identity[k]
                   for k in ("input_sha256", "materialized_input_sha256"))):
        return None
    return base


def _service_checks(report, queue, resources, *, eligibility=MINIMUM_SPEEDUP):
    base = _matched_baseline(report)
    if not base:
        return {}
    rows = {candidate_key(row): row for row in report.get("unified_rows", ())}
    checks = {}
    for choice in queue:
        key = candidate_key(choice)
        if not reversal(choice, resources.get(key, {}), strict=True, eligibility=eligibility):
            continue
        row = rows.get(key, {})
        digest = choice.get("materialized_input_sha256")
        gain = None
        if digest and row.get("materialized_input_sha256") == digest:
            gain = service_advantage(base, row)
            if gain is None and choice.get("window_comparison"):
                gain = window_service_advantage(report, choice, base, row, resources[key])
        checks[key] = gain
    return checks


def _no_resource_gain(view):
    if (not view.get("comparable") or not view.get("supply_comparable")
            or "no-distinct-resource-reduction" not in (view.get("reasons") or ())):
        return False
    ratios = view.get("scenarios") or {}
    if not {"nominal", "eight-trip"}.issubset(ratios):
        return False
    return all(_positive(x) and not isinstance(x, bool) and x <= 1.0 + 1e-9
               for x in (*ratios.values(), view.get("envelope_speedup")))


def _secondary_overlap_conflicts(report, queue, resources):
    """An unvalidated overlap gain alone cannot support a slower dependency chain on retry."""
    from .qualification import SUPPORTED
    retry = report.get("wave_secondary") or {}
    eligible = {tuple(key) for key in retry.get("eligible", ())}
    eligible.update(candidate_key(c) for c in queue if c.get("admission_rule") == SUPPORTED)
    if not eligible:
        return set()
    base = _matched_baseline(report)
    if not base or (base.get("num_warps"), base.get("trial")) != (report["initial_num_warps"], 0):
        return set()

    rows = {candidate_key(row): row for row in report["unified_rows"]}
    conflicts = set()
    for choice in queue:
        key = candidate_key(choice)
        if (key not in eligible or key[1] != 0 or key[0] >= base["num_warps"]
                or choice["source"] != EVENT or not _no_resource_gain(resources.get(key, {}))):
            continue
        row = rows.get(key, {})
        digest = choice.get("materialized_input_sha256")
        if not digest or row.get("materialized_input_sha256") != digest:
            continue
        bounds = _paired_bounds(base, row, require_overlap=True)
        if bounds and all(new_path > path and not isclose(new_path, path, rel_tol=1e-9)
                          and (new_demand >= demand or isclose(new_demand, demand, rel_tol=1e-9))
                          for path, demand, new_path, new_demand in bounds):
            conflicts.add(key)
    return conflicts


def filter_queue(admitted, normal, resources, mode, *, service=None, eligibility=MINIMUM_SPEEDUP,
                 overlap_conflicts=(), completion=None):
    """Stable filter. Never promote an uncovered or previously rejected proposal."""
    if mode not in MODES:
        raise ValueError("invalid Wave risk policy")
    check_reserve = mode in ("both", "reserve", "reserve-strict", "reserve-service")
    check_reversal = mode in ("both", "reversal", "strict", "reserve-strict", "reserve-service")
    strict = mode in ("strict", "reserve-strict", "reserve-service")
    kept, removed = [], []
    for choice in admitted:
        key = candidate_key(choice)
        reason = None
        if check_reserve and normal.get(key, {}).get("physical_guard") == RESERVE:
            reason = RESERVE
        elif check_reversal and reversal(choice, resources.get(key, {}), strict, eligibility=eligibility):
            gain = (service or {}).get(key)
            if mode != "reserve-service" or not _positive(gain) or gain <= 1 or (eligibility != 1 and gain < MINIMUM_SPEEDUP):
                reason = REVERSAL
        if reason is None and mode == "reserve-service" and key in overlap_conflicts:
            reason = OVERLAP_CONFLICT
        if reason is None and mode == "reserve-service" and completion:
            reason = completion.get(key)
        if reason:
            removed.append(dict(num_warps=key[0], trial=key[1], reason=reason))
        else:
            kept.append(choice)
    return kept, removed


def review(report, mode, options, grid, native, fixed_sha, load, source):
    """Use live ordinary evidence, and price only missing event winners with a common reference."""
    queue = report["unified_cost"]["admitted"]
    normal, resources = {}, {}
    audit = dict(policy=mode, minimum_speedup=MINIMUM_SPEEDUP, resource_checks=[], errors=[])
    if queue:
        normal = {candidate_key(item): item for item in
                  (report.get("default_source_cost") or {}).get("candidates", ())}
    keys = {candidate_key(c) for c in queue if c["source"] == EVENT}
    if (keys and mode in ("reversal", "both", "strict", "reserve-strict", "reserve-service")
            and options.layout_analytic_resource_fallback_profile):
        try:
            rows = {candidate_key(row): row for row in report["unified_rows"]}
            raw = score_resource_fallback(
                report, options, grid, native, fixed_sha, lambda r: load(r, False), lambda r: load(r, True),
                candidate_keys=keys, source=source(), lineage=report.get("frozen_logical_lineage"))
            observed = _read_model("resource_fallback", raw, rows, "review")
            resources = {key: observed[key] for key in keys if key in observed}
        except (ValueError, TypeError, KeyError, RuntimeError, ArithmeticError, OSError) as exc:
            # Supplemental prices are optional. Missing evidence cannot become a veto.
            audit["errors"].append(str(exc))
        audit["resource_checks"] = [dict(num_warps=w, trial=t, observation=resources.get((w, t)))
                                    for w, t in sorted(keys)]
    # Every qualified event is reviewed, including small directional gains.
    # A local service proxy cannot clear an independent reversal by itself.
    eligibility = report.get("unified_minimum_speedup", MINIMUM_SPEEDUP)
    from .qualification import SUPPORTED
    from ..core.cost import SECONDARY_ADMISSION
    from .decision import active
    if active(report):
        eligibility = audit["reversal_floor"] = audit["minimum_speedup"] = 1.0
    elif any(c.get("admission_rule") == SUPPORTED for c in queue):
        # Let the normal reversal and overlap checks inspect this band too.
        # The service exception itself still requires the primary margin.
        eligibility = SECONDARY_ADMISSION.minimum_speedup
        audit["reversal_floor"] = eligibility
    service = {}
    conflicts = ()
    completion = {}
    if mode == "reserve-service":
        paired, service_veto = review_service(report, _matched_baseline(report), queue)
        if paired:
            audit["paired_service"] = paired
        if queue:
            completion = completion_conflicts(report, _matched_baseline(report), queue, resources)
            for key, reason in service_veto.items():
                completion.setdefault(key, reason)
        conflicts = _secondary_overlap_conflicts(report, queue, resources)
        service = _service_checks(report, queue, resources, eligibility=eligibility)
        audit["service_checks"] = [dict(num_warps=w, trial=t, minimum_bound_speedup=gain)
                                   for (w, t), gain in service.items()]
    kept, removed = filter_queue(queue, normal, resources, mode, service=service, eligibility=eligibility,
                                 overlap_conflicts=conflicts, completion=completion)
    audit.update(removed=removed, retained=[candidate_key(c) for c in kept])
    return kept, audit

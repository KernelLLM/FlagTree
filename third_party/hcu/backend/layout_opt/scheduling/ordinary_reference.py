"""Reprice a changed compiler-default suffix against verified ordinary peers."""
import json

from ..core.cost import DEFAULT_ADMISSION, WaveAdmission
from ..core.identity import candidate_key, digest, ordinary_event_identity, same_scored_layout
from ..policy.admission import freeze_unified_costs
from .evaluator import UnifiedEvaluator, event_evidence, freeze_pool

MISSING = "ordinary-reference-comparison-unavailable"
IDENTITY = "ordinary-reference-identity-conflict"


def _verify(run, row, descriptor):
    parent = run.load_cost_input(row, False)
    if (not parent.verify() or digest(parent.str_nodebug()) != row["materialized_input_sha256"]
            or parent.get_int_attr("ttg.num-warps") != row["num_warps"]):
        raise ValueError("frozen parent changed")
    projected = run.load_cost_input(row, True)
    if digest(projected.str_nodebug()) != row["input_sha256"] or not projected.verify():
        raise ValueError("frozen projection changed")
    verified = run.load_verified_event(row)
    if verified is None or descriptor is None:
        raise RuntimeError("ordinary suffix unavailable")
    normal, abi = verified
    if (not normal.verify() or normal.get_int_attr("ttg.num-warps") != row["num_warps"]
            or ordinary_event_identity(normal, abi) != descriptor):
        raise ValueError("ordinary suffix or descriptor ABI changed")
    return projected, normal


def _refusal(decision):
    return decision and (decision["blocked"] or (decision["comparable"] and not decision["admitted"]))


def _close(ordinary, reason):
    return dict(ordinary, admitted=False, blocked=True, rejection=reason)


def reprice_ordinary_reference_pool(run, previous, native):
    report = run.report
    # Repair only the event deployment path that would otherwise face the
    # unchanged default-projection check. A verified non-event admission has
    # its own distinct binding and must keep its existing deployment route.
    if not previous["admitted"] or any(d["source"] != "unified-event-calendar" for d in previous["admitted"]):
        return previous
    old_base = report["unified_baseline"]
    if old_base is None or run.frozen_normal is None or run.frozen_normal_identity is None:
        return previous
    try:
        reference = run.describe_verified_event(old_base)
        if reference is None or reference["normal_sha256"] == old_base["input_sha256"]:
            return previous
        projected, default_normal = _verify(run, old_base, reference)
        if same_scored_layout(native, projected, default_normal):
            return previous
    except (KeyError, ValueError, RuntimeError, OSError) as error:
        # Existing deployment still verifies the default projection.
        report["ordinary_reference_unavailable"] = str(error)
        return previous

    # A prior fully filtered queue is terminal. Preserve the old review on
    # every previous admitted arm, even if another actual quote is favorable.
    old_risk = None
    removed = {}
    mode = getattr(run.options, "layout_analytic_wave_risk", "off")
    if mode != "off":
        from ..policy.risk import review
        retained, old_risk = review(report, mode, run.options, run.grid, native, run.fixed_sha,
                                    run.load_cost_input, lambda: run.parse_module(run.ttir_file))
        if not retained:
            return previous
        removed = {candidate_key(d): d["reason"] for d in old_risk["removed"]}

    evaluator = UnifiedEvaluator(native, run.options, run.grid)
    policy = WaveAdmission(report.get("unified_minimum_speedup", DEFAULT_ADMISSION.minimum_speedup))
    old_events = {candidate_key(item): item for item in report["unified_event_evidence"]}
    old_decisions = {candidate_key(item): item for item in previous["decisions"]}
    normals, diagnostics, rows = {}, {}, []
    for old in report["unified_rows"]:
        key = candidate_key(old)
        row = dict(old)
        row.pop("ordinary_event_identity_conflict", None)
        row.pop("ordinary_event_binding", None)
        try:
            if old.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
                raise ValueError(old["failure"])
            descriptor = reference if old is old_base else run.describe_verified_event(old)
            normal = default_normal if old is old_base else _verify(run, old, descriptor)[1]
            binding = dict(**descriptor, reference=reference,
                           materialized_input_sha256=old["materialized_input_sha256"],
                           early_input_sha256=old["input_sha256"])
            scenarios = evaluator.evaluate(lambda: normal, binding["normal_sha256"])
            row.update(ordinary_event_binding=binding, scenarios=scenarios, failure=scenarios[0]["failure"])
            normals[key] = normal
        except (KeyError, ValueError, RuntimeError, OSError) as error:
            reason = IDENTITY if isinstance(error, (KeyError, ValueError)) else MISSING
            row.update(scenarios=[dict(profile_sha256=sha, predicted_ns=None, failure=reason)
                                  for _, sha, _ in evaluator.profiles], failure=reason)
            if old.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
                row["failure"] = old["failure"]
            diagnostics[key] = dict(error=str(error), reason=reason)
        rows.append(row)

    base = next(row for row in rows if candidate_key(row) == candidate_key(old_base))
    checks, counterfactual = [], []
    for row in rows:
        key = candidate_key(row)
        if key not in old_events:
            continue
        try:
            ordinary = event_evidence(base, row, evaluator, lambda r: normals[candidate_key(r)], admission=policy)
        except (KeyError, ValueError, RuntimeError, OSError) as error:
            row["ordinary_event_identity_conflict"] = IDENTITY
            ordinary = event_evidence(base, row, evaluator, admission=policy)
            diagnostics[key] = dict(error=str(error), reason=IDENTITY)
        decision = ordinary
        # Complete prior decisions must never be reopened through missing or
        # substituted evidence.
        refused = next((d for d in (old_decisions.get(key), old_events.get(key)) if _refusal(d)), None)
        if refused:
            decision = _close(ordinary, refused["rejection"] or "prior-complete-refusal")
        elif key in removed:
            decision = _close(ordinary, removed[key])
        elif not ordinary["comparable"] and not ordinary["blocked"]:
            decision = _close(ordinary, diagnostics.get(key, {}).get("reason", MISSING))
        checks.append(decision)
        counterfactual.append(dict(key=key, prior_decision=old_decisions.get(key),
                                   prior_event=old_events[key], ordinary=ordinary,
                                   prior_complete_refusal=refused,
                                   final_event=decision, verification=diagnostics.get(key)))

    # Existing deployment additionally reviews the actual ordinary queue.
    replaced = freeze_pool(rows, run.options.num_warps, evaluator, known_evidence=checks, policy=policy)
    pool = freeze_unified_costs(replaced)
    # Keep the parent and early projection for the independent resource checks.
    pool["reference_identity"].update(reference)
    pool["admitted_sha256"] = digest(json.dumps([pool["reference_identity"], pool["admitted"]],
                                                 sort_keys=True, allow_nan=False))
    report["ordinary_reference_reprice"] = dict(active=True, reference=reference,
        previous_reference=previous["reference_identity"], previous_admitted_sha256=previous["admitted_sha256"],
        previous_ranking_sha256=report["frozen_ranking_sha256"], previous_rows=report["unified_rows"],
        previous_pool=previous, prior_risk=old_risk, candidates=counterfactual,
        registered_evidence_is_previous_scope=True, target_timings_used=False)
    report.update(replaced, unified_cost=pool)
    return pool


def check_reference_binding(report, choice, baseline, reference, abi):
    """Check the freshly bound reference before any backend attempt."""
    info = report["ordinary_reference_reprice"]
    identity = info["reference"]
    binding = choice["ordinary_event_binding"]
    base_binding = baseline["ordinary_event_binding"]
    scope = report["unified_cost"]["reference_identity"]
    if (not info["active"] or identity != binding["reference"]
            or any(base_binding.get(k) != v or scope.get(k) != v for k, v in identity.items())
            or identity != ordinary_event_identity(reference, abi)):
        raise ValueError("repriced event graph has a different ordinary reference")

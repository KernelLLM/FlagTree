"""One fixed-reference policy for calibrated, event, local and structural evidence.

Producers retain their domain checks. Their positive flags describe proposals,
never a deployment permit. A verified launch/identity failure is terminal.
"""
import json
from math import isclose, isfinite

from ..core.cost import (DIRECTION_ADMISSION, RESOURCE_ADMISSION_SOURCE, resource_capacity_losses,
                         resource_price_missing, valid_cost)
from ..core.decision_evidence import (DecisionEvidence, EvidenceResult, PairBinding, ScenarioBounds, evaluate)
from ..core.identity import candidate_key, digest
from ..core.profiles import UNIFIED_V2, deployment_limits

from . import joint_evidence, qualification, completion_delta
from ..core.dominance import classify, unique_winner
from .qualification import DOMINANCE, EVENT, LOCAL, SUPPORTED, WIDTH

VERSION = "normal-pair-authority-v4"
VISITS = "frozen-source-normal-service-v1"
SIGNED = "strict-signed-visit-difference"
WEAK = "verified-weak-dominance"
HARD = "hardware-launch-capacity"
_TIERS = ("calendar", "bounded-service", "conditional-calendar", "paired-work", "conditional-service",
          "diagnostic", "constraint")


def begin(report):
    if report.get("layout_opt_policy") == UNIFIED_V2 and report.get("unified_baseline"):
        report["decision_authority"] = dict(policy=VERSION, minimum_speedup=DIRECTION_ADMISSION.minimum_speedup,
                                            producer_minimum=report.get("unified_minimum_speedup"),
                                            strict_direction=True, weak_fallback=WEAK,
                                            stages=[], reviews=[], backend_time_used=False)
        # A nominal event win is not a coverage proof. Ask existing
        # specialists only for pairs with uncovered changes, before pruning.
        base = report["unified_baseline"]
        rows = {candidate_key(r): r for r in report.get("unified_rows", ())}
        for item in report.get("unified_event_evidence", ()):
            if item.get("admitted") and item.get("source") == EVENT:
                row = rows.get(candidate_key(item))
                if row and not qualification.corroborate(report, base, row, item, item)["eligible"]:
                    item["needs_service_review"] = True


def active(report):
    return (report.get("layout_opt_policy") == UNIFIED_V2
            and (report.get("decision_authority") or {}).get("policy") == VERSION)


def _hash(value):
    return digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def partial(item):
    """An unresolved resource estimate cannot close independent price collection."""
    gates = item.get("resource_rejections") or ()
    return (item["source"] == RESOURCE_ADMISSION_SOURCE and not item.get("admitted")
            and not item.get("whole_kernel_time") and not resource_capacity_losses(gates)
            and (resource_price_missing(gates) or not item.get("comparable")))


def scope(item):
    if item["source"] == HARD:
        return "constraint"
    if item["source"] == EVENT:
        app = item.get("event_applicability") or {}
        limited = any(p.get("gap") or p.get("limits") for side in ("reference", "candidate")
                      for p in app.get(side, ()))
        return "conditional-calendar" if limited or not app else "calendar"
    if item.get("whole_kernel_time") is True:
        return "bounded-service"
    if item["source"] in ("wave-reduction-locality-v2", "frozen-source-normal-service-v1"):
        return "conditional-service"
    if item["source"] == RESOURCE_ADMISSION_SOURCE:
        return "paired-work"
    if item.get("comparison_kind") == "conditional-resource" or item.get("symbolic_visit_prices") or (
            item.get("matrix_axis_order") or item.get("whole_kernel_time") is False):
        return "conditional-service"
    return "bounded-service" if item.get("scenario_speedups") else "diagnostic"


def collect_choice(chain):
    """Choose the applicable scope, independently of model registration order.

    A complete event quote closes the pair. The caller restricts which
    independently bound alternatives may replace a pruned calendar.
    """
    if not chain:
        raise ValueError("empty pricing chain")
    constrained = [d for d in chain if d["source"] == HARD]
    if constrained:
        return constrained[0]
    for d in chain:
        if d["source"] == EVENT and (d["comparable"] or d["blocked"]):
            if d is not chain[0] and chain[0].get("admitted") and not d["comparable"]:
                continue  # verified replacement of a calendar cutoff
            return d
    priced = [d for d in chain if (d["comparable"] or d["blocked"]) and not partial(d)]
    if not priced:
        return next((d for d in chain if partial(d)), chain[-1])
    # Negative evidence of the same scope must not be hidden by a high quote.
    return min(priced, key=lambda d: (_TIERS.index(scope(d)), bool(d.get("admitted")), d["source"]))


def _binding(report, base, row, item):
    """Both arms are tied to the fixed program and descriptor-bearing Normal."""
    def signature(x):
        fields = [x.get(k) for k in ("materialized_input_sha256", "physical_input_sha256", "normal_ttgir_sha256")]
        return _hash([candidate_key(x), *fields]) if all(fields) else ""
    context = report.get("fixed_program_sha256")
    lineage = report.get("frozen_logical_lineage") or {}
    if (lineage.get("fixed_program_sha256", context) != context or lineage.get("layout_only", True) is not True
            or item.get("fixed_program_sha256", context) != context
            or item.get("context_sha256", lineage.get("context_sha256")) != lineage.get("context_sha256")
            or (row.get("normal_ttgir_sha256") == base.get("normal_ttgir_sha256") and not item.get("post_layout_binding"))):
        return None
    suffix = item.get("post_layout_binding") or {}
    key = signature(row)
    if suffix:
        if not suffix.get("normal_sha256") or not suffix.get("normal_with_abi_sha256"):
            return None
        if key:
            key = _hash([key, suffix])
    b = PairBinding(context, signature(base), key)
    if not b.valid() or candidate_key(row) != candidate_key(item):
        return None
    for name, expected in (
        ("materialized_input_sha256", row["materialized_input_sha256"]),
        ("physical_input_sha256", row["physical_input_sha256"]),
        ("baseline_projection_sha256", base["physical_input_sha256"]),
        ("candidate_projection_sha256", row["physical_input_sha256"]),
        ("baseline_normal_sha256", base["physical_input_sha256"]),
        ("width_reference_abi", base["normal_ttgir_sha256"]),
        ("width_candidate_abi", row["normal_ttgir_sha256"]),
        ("normal_projection_sha256", row["physical_input_sha256"]),
    ):
        if (name == "materialized_input_sha256" or name in item) and item.get(name) != expected:
            return None
    if item.get("normal_pair") and any(
            item["normal_pair"].get(side) != bound["normal_ttgir_sha256"]
            for side, bound in (("reference", base), ("candidate", row))):
        return None
    for name in ("ordinary_event_binding", "locality_binding"):
        check = item.get(name) or {}
        if check and (check.get("normal_sha256") != row["physical_input_sha256"] or
                      check.get("normal_with_abi_sha256") != row["normal_ttgir_sha256"]):
            return None
    ordinary = item.get("ordinary_event_binding")
    if ordinary and (row.get("ordinary_event_binding") != ordinary or
                     ordinary.get("reference") != dict(normal_sha256=base["physical_input_sha256"],
                                                        normal_with_abi_sha256=base["normal_ttgir_sha256"])):
        return None
    return b


def _calendar(base, row, binding, admission):
    left, right = base.get("scenarios") or (), row.get("scenarios") or ()
    if not left or len(left) != len(right):
        return None, ()
    bounds, limits = [], set()
    for a, b in zip(left, right):
        name = a.get("profile_sha256")
        if not name or name != b.get("profile_sha256"):
            return None, ()
        for point in (a, b):
            if point.get("failure") or "calendar_demand_pruned" in point or not valid_cost(point.get("predicted_ns")):
                return None, ()
            limits.update(deployment_limits(point))
            if gap := (point.get("partition_placement") or {}).get("gap"):
                limits.add(gap)
            receipt = point.get("service_receipt") or {}
            limits.update((receipt.get("buffer_domain") or {}).get("warnings") or ())
        bounds.append(ScenarioBounds(name, (a["predicted_ns"],) * 2, (b["predicted_ns"],) * 2))
    evidence = DecisionEvidence(EVENT, "calendar", binding, coverage=("scheduled-program",),
                                scenarios=tuple(bounds))
    return evaluate(evidence, binding, admission=admission,
                    expected_scenarios=[p["profile_sha256"] for p in left]), sorted(limits)


def _work(record, base, row, binding):
    """A trend or occupancy number alone cannot nominate a structural winner."""
    proof = record.get("paired_work") or {}
    if (record.get("rejected") or record.get("cost_comparable") is not True
            or proof.get("reference_sha256") != base["physical_input_sha256"]
            or proof.get("candidate_sha256") != row["physical_input_sha256"]
            or record.get("physical_input_sha256") != row["physical_input_sha256"]
            or not proof.get("reductions")):
        return EvidenceResult(reason="missing-bound-work-reduction")
    a, b = (record.get(s) or () for s in ("reference_scenarios_ns", "candidate_scenarios_ns"))
    if not a or len(a) != len(b) or any(x[0] != y[0] for x, y in zip(a, b)):
        return EvidenceResult(reason="unmatched-work-scenarios")
    points = tuple(ScenarioBounds(x[0], (x[1],) * 2, (y[1],) * 2) for x, y in zip(a, b))
    evidence = DecisionEvidence(RESOURCE_ADMISSION_SOURCE, "paired-work", binding,
                                coverage=tuple(proof["reductions"]), scenarios=points)
    return evaluate(evidence, binding, admission=DIRECTION_ADMISSION, expected_scenarios=[x[0] for x in a])


def _narrow_service(report, item, proof, *, weak=False):
    """Bind every narrowing price to this launch and replay its batch coverage."""
    from math import prod
    from ..models.control.grid_completion import _batches
    from ..models.control.width_service import POLICY

    fixed = report.get("fixed_program") or {}
    grid = fixed.get("grid") or ()
    if (not isinstance(proof, dict) or not grid or any(type(n) is not int or n <= 0 for n in grid)
            or proof.get("policy") != POLICY or proof.get("qualifies") is not (False if weak else True)
            or not proof.get("logical_sha256") or not proof.get("context_sha256")
            or proof["context_sha256"] != fixed.get("execution_context_sha256")
            or any(not item.get(b) or proof.get(a) != item[b] for a, b in (
                ("reference_abi_sha256", "width_reference_abi"), ("candidate_abi_sha256", "width_candidate_abi"),
                ("reference_normal_sha256", "baseline_normal_sha256"),
                ("candidate_normal_sha256", "normal_projection_sha256")))):
        return False
    n, cus = prod(grid), proof.get("compute_units")
    if n != proof.get("grid_ctas") or type(cus) is not int or cus < 1:
        return False
    try:
        points = proof["scenarios"]
        if weak and (proof.get("dominance") != "weak" or classify(s["delta"] for s in points) != "weak"):
            return False
        actual = iter(points)
        floor = float("inf")
        for packing in ("packed", "unpacked"):
            a, b = (proof[k][packing] for k in ("reference_resident", "candidate_resident"))
            if type(a) is not int or type(b) is not int or not 1 <= a <= b:
                return False
            for quota in range(1, min(b, (n + cus - 1) // cus) + 1):
                expected = [_batches(n, cus, min(quota, limit)) for limit in (a, b)]
                for mode in ("overlap", "ordered"):
                    row = next(actual)
                    if (row["mode"] != mode or row["packing"] != packing or row["quota"] != quota
                            or row["batches"] != expected):
                        return False
                    for field in ("reference", "candidate", "delta"):
                        lo, hi = row[field]
                        if not all(type(x) in (int, float) and isfinite(x) for x in (lo, hi)) or not 0 <= lo <= hi:
                            return False
                    low, high = row["delta"]
                    if ((not weak and low <= 0) or low != row["margin_ns"] or not valid_cost(row["candidate"][1])
                            or high > row["reference"][1] - row["candidate"][0] + 1.e-8 * row["reference"][1]):
                        return False
                    ratio = 1. + low / row["candidate"][1]
                    if not valid_cost(ratio) or (not weak and ratio <= 1.) or ratio != row["minimum_speedup"]:
                        return False
                    floor = min(floor, ratio)
        end = object()
        return next(actual, end) is end and floor == proof["minimum_speedup"] == item["pressure_ratio"]
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, StopIteration):
        return False


def _width_proof(report, item, *, weak=False):
    width = report.get("width_cost") or {}
    ref = width.get("reference") or {}
    # Pressure, instruction count and parallel issue headroom alone do not
    # establish exposed latency. Require the paired service endpoints.
    if not weak and item.get("pipeline_service_sha256"):
        from ..scheduling.rotating_service import verify
        return verify(width, item, report.get("unified_baseline") or {})
    paired = width.get("nonmatrix_review") or {}
    checks = [x for x in paired.get("checks", ()) if x.get("num_warps") == item["num_warps"]
              and (x.get("weak_offer") == item if weak else x.get("accepted"))]
    if (len(checks) != 1 or item["trial"] != 0 or (not weak and checks[0].get("gain") != item.get("pressure_ratio"))
            or not (paired.get("reference") or paired.get("bounded_reference")) or not checks[0].get("candidate")):
        return False
    for proof in width.get("candidates", ()):
        if candidate_key(proof) != candidate_key(item):
            continue
        arm = proof.get("inventory") or {}
        if item["num_warps"] < (report.get("unified_baseline") or {}).get("num_warps", 0):
            if not _narrow_service(report, item, checks[0].get("paired_service"), weak=weak):
                return False
        elif weak:
            from .coupled_width import verify
            if not proof.get("reprice_supply") or not verify(report, checks[0], ref, arm):
                return False
        scoped = (proof.get("reprice_supply")
                  and (checks[0].get("completion") or {}).get("non_regressing")
                  and checks[0].get("independent_request_gain") is not None)
        return ((weak or (proof.get("admitted") and proof.get("pressure_ratio") == item.get("pressure_ratio")))
                and item.get("materialized_input_sha256") == proof.get("materialized_input_sha256")
                and ref.get("normal_with_abi_sha256") == item.get("width_reference_abi")
                and arm.get("normal_with_abi_sha256") == item.get("width_candidate_abi")
                and ref.get("normal_sha256") == item.get("baseline_normal_sha256")
                and arm.get("normal_sha256") == item.get("normal_projection_sha256")
                and (scoped or (arm.get("resident", 0) >= ref.get("resident", 1)
                                and arm.get("shared", 1) <= ref.get("shared", 0))))
    return False


def _visits(report, item, binding):
    audit = report.get("wave_locality") or {}
    key = candidate_key(item)
    if (tuple(audit.get("winner") or ()) != key or not item.get("locality_binding")
            or audit.get("candidate") != item.get("locality_binding")
            or not item.get("baseline_normal_sha256") or not item.get("width_reference_abi")
            or (audit.get("baseline") or {}).get("normal_sha256") != item["baseline_normal_sha256"]
            or (audit.get("baseline") or {}).get("normal_with_abi_sha256") != item["width_reference_abi"]):
        return EvidenceResult(reason="unmatched-locality-proof")
    proof = next((p.get("paired") for p in audit.get("checks", ())
                  if tuple(p["key"]) == key and p.get("accepted")), None)
    from ..core.path_comparison import compare_paths
    return compare_paths(proof or {}, dict(reference=audit.get("baseline"), candidate=audit.get("candidate")),
                         admission=DIRECTION_ADMISSION)


def _signed_visits(report, base, row, item):
    """Retain signed bounds under shared loop counts without inventing a denominator."""
    candidates = (report.get("default_source_cost") or {}).get("candidates", ())
    matches = [p for p in candidates if candidate_key(p) == candidate_key(row)]
    if len(matches) != 1:
        return EvidenceResult(reason="missing-or-ambiguous-visit-proof")
    entry = matches[0]
    scenarios = entry.get("scenarios") or {}
    if (not entry.get("shared_logical_visits") or not scenarios
            or not entry.get("control_sha256") or entry["control_sha256"] != item.get("control_sha256")
            or entry.get("normal_sha256") != row["physical_input_sha256"]
            or entry.get("reference_normal_sha256") != base["physical_input_sha256"]):
        return EvidenceResult(reason="unmatched-visit-proof")
    lo, hi = [], []
    for point in scenarios.values():
        a, b = point.get("minimum_delta_ns"), point.get("maximum_delta_ns")
        if point.get("negative_unbounded"):
            a = float("-inf")
        elif type(a) not in (float, int) or not isfinite(a):
            return EvidenceResult(reason="missing-visit-lower-bound")
        if point.get("positive_unbounded"):
            b = float("inf")
        elif type(b) not in (float, int) or not isfinite(b):
            return EvidenceResult(reason="missing-visit-upper-bound")
        if a > b:
            return EvidenceResult(reason="inverted-visit-bounds")
        lo.append(a)
        hi.append(b)
    a, b = min(lo), max(hi)
    bound = entry.get("visit_binding") or {}
    lineage = report.get("frozen_logical_lineage") or {}
    complete = (entry.get("admitted") is True and not entry.get("physical_guard") and not entry.get("first_block")
                and not (entry.get("uncovered_spill_pressure_comparison") or {}).get("unbounded_extra_cost")
                and lineage.get("layout_only") is True and bool(lineage.get("context_sha256"))
                and bound.get("context") == lineage["context_sha256"]
                and bound.get("program") == report.get("fixed_program_sha256")
                and bound.get("control") == entry["control_sha256"]
                and bound.get("reference") == base["normal_ttgir_sha256"]
                and bound.get("candidate") == row["normal_ttgir_sha256"]
                and bound.get("scenarios") == sorted(scenarios) == sorted(entry.get("region_deltas_ns") or {}))
    skips = [p.get("change_may_be_skipped") for p in scenarios.values()]
    can_skip = True if any(x is True for x in skips) else False if all(x is False for x in skips) else None
    if can_skip and a > 0:
        return EvidenceResult(reason="inconsistent-visit-activity", change_may_be_skipped=True)
    if complete and a > 0:
        return EvidenceResult(comparable=True, qualifies=True, direction="faster", margin_ns=a,
                              delta_ns=(a, b if isfinite(b) else None), change_may_be_skipped=can_skip)
    return EvidenceResult(reason="unproved-visit-coverage" if not complete else "unproved-strict-direction", direction=(
        "faster" if a > 0 else "slower" if b < 0 else "tie" if a == b == 0 else
        "non-regressing" if a == 0 else "uncertain"),
        delta_ns=(a if isfinite(a) else None, b if isfinite(b) else None), change_may_be_skipped=can_skip)


def _relative(item, binding, tier, ceiling, admission):
    # The scalar certificate may have been tightened by a local comparison
    # or an independent envelope. Never raise it to the unguarded ratio.
    prices = item.get("scenario_speedups") or item.get("conditional_ratios") or {}
    lower = item.get("conservative_speedup", item.get("minimum_ratio", item.get("pressure_ratio")))
    if lower is None and ceiling is not None:
        lower = ceiling
    if not valid_cost(lower):
        return EvidenceResult(reason="missing-certified-margin")
    if not prices:
        prices = {"paired-lower-bound": lower}
    if not all(valid_cost(v) for v in prices.values()):
        return EvidenceResult(reason="invalid-scenario-speedup")
    if ceiling is not None:
        lower = min(lower, ceiling)
    basis = item.get("basis") or item["source"]
    quoted = DecisionEvidence(item["source"], tier, binding, coverage=(tier,),
                              relative=tuple((n, min(v, lower)) for n, v in sorted(prices.items())),
                              basis=basis, relative_basis=basis)
    return evaluate(quoted, binding, expected_scenarios=sorted(prices), admission=admission)


def _verified_refinement(report, item):
    edge = item["refinement"]
    parent = tuple(edge.get("parent") or ())
    key = candidate_key(item)
    if (parent != (key[0], 0) or key[1] == 0 or not valid_cost(edge.get("service_minimum"))
            or not DIRECTION_ADMISSION.qualifies_speedup(edge["service_minimum"])):
        return False
    source = item["source"]
    if source not in ("normal-local-reduction-v1", "normal-software-matrix-cast-v1"):
        return False
    audit = report.get("local_reduction" if source == "normal-local-reduction-v1" else "matrix_conversion") or {}
    binding = audit.get("binding") or {}
    checks = [c for c in audit.get("checks", [audit]) if tuple(c.get("key") or ()) == key]
    return (audit.get("policy") == source and tuple(audit.get("head") or ()) == parent
            and tuple(audit.get("winner") or ()) == key and len(checks) == 1
            and checks[0].get("minimum") == edge["service_minimum"]
            and binding.get("normal_sha256") == item.get("normal_projection_sha256")
            and binding.get("normal_with_abi_sha256") == item.get("width_candidate_abi")
            and parent in {tuple(k) for k in (report.get("wave_risk") or {}).get("retained", ())})


def _weak_service(report, base, row, item, check):
    """Recompute the paired lower bounds in their original units and domain.

    A conditional witness refines a subset of visits. It never replaces
    the unconditional bound or supplies a whole-program speedup.
    """
    source = item["source"]
    scope_key = None
    witness = None
    resources = None
    if source == EVENT:
        bounds = qualification.event_weak_dominance(report, base, row, item)
        if not bounds:
            return None
        scope_key = [base["normal_ttgir_sha256"], report["fixed_program_sha256"]]
    elif source == WIDTH:
        if item.get("rejection") or not _width_proof(report, item, weak=True):
            return None
        width = report["width_cost"]
        proof = next(c["paired_service"] for c in width["nonmatrix_review"]["checks"]
                     if c.get("weak_offer") == item)
        bounds = {f'{s["packing"]}/{s["quota"]}/{s["mode"]}': s["delta"] for s in proof["scenarios"]}
        scope_key = [proof["logical_sha256"], proof["context_sha256"]]
        inventory = next(p["inventory"] for p in width["candidates"] if candidate_key(p) == candidate_key(row))
        resources = {"shared": inventory["shared"]}
    elif source == LOCAL:
        if item.get("rejection") not in (None, "unproved-local-dominance"):
            return None
        proof = qualification.local_weak_dominance(report, base, row, item, check)
        if not proof:
            return None
        bounds = proof["bounds"]
        scope_key = [base["normal_ttgir_sha256"], proof["grid_ctas"]]
    elif source == VISITS:
        if (item.get("rejection") not in (None, "unproved-strict-direction")
                or check.reason != "unproved-strict-direction" or check.direction != "non-regressing"):
            return None
        entry = next(p for p in report["default_source_cost"]["candidates"] if candidate_key(p) == candidate_key(row))
        bounds = {name: (p["minimum_delta_ns"], p["maximum_delta_ns"]) for name, p in entry["scenarios"].items()}
        scope_key = entry["control_sha256"]
        if not any(low > 0 for low, _ in bounds.values()):
            from ..models.control.active_path_cost import verify_active_path_proof
            active_path = entry.get("active_path_proof")
            if not active_path or not verify_active_path_proof(
                    active_path, entry["visit_binding"], entry["region_deltas_ns"]):
                return None
            witness = active_path["per_cta"]
            if (active_path["control_sha256"] != scope_key or witness.keys() != bounds.keys()
                    or any(not valid_cost(value) or value > bounds[name][1] for name, value in witness.items())):
                return None
            scope_key = [scope_key, _hash(active_path)]
    else:
        return None
    corroborated = None
    if source == VISITS:
        from ..scheduling.consumer_wait import service_witness
        corroborated = service_witness(bounds, witness)
        if not corroborated:
            return None
    intervals = list(bounds.values())
    if witness:
        intervals.extend((value, value) for value in witness.values())
    if classify(intervals) != "weak":
        return None
    return dict(domain=_hash([source, scope_key, sorted(bounds)]), bounds=bounds, resources=resources,
                strict_scenarios=sum(x > 0 for x, y in bounds.values()), scenarios=len(bounds),
                active_lower_ns=min(witness.values()) if witness else None,
                nominal_first_use_pair=corroborated)


def _review(report, base, row, item, resource, *, admission=DIRECTION_ADMISSION, weak=False, supplemental=False):
    tier = scope(item)
    source = item["source"]
    binding = _binding(report, base, row, item)
    info = dict(num_warps=row["num_warps"], trial=row["trial"], source=source, tier=tier,
                claim=qualification.role(item, tier))
    if not binding:
        return info | dict(reason="unmatched-normal-binding", qualified=False, hard=False)
    info["pair"] = _hash([binding.context, binding.reference, binding.candidate])
    physical = (row.get("ordinary_event_identity_conflict") or
                (row.get("failure") if row.get("failure") == "candidate changed logical shapes, types, attributes or SSA" else None)
                or ((item.get("rejection") or "hardware-launch-capacity") if source == HARD else None))
    if physical:
        constraint = DecisionEvidence(source, "constraint", binding, physical_rejection=physical)
        result = evaluate(constraint, binding)
        return info | dict(tier="constraint", reason=result.reason, qualified=False, hard=result.blocked)
    if supplemental:
        from .supplement import RULE
        prices = item["conditional_ratios"]
        result = _relative(item, binding, "conditional-service", None, admission)
        return info | dict(tier="conditional-service", rule=RULE, hard=False, qualified=result.qualifies,
                           direction=result.direction, reason=result.reason, minimum_speedup=None,
                           basis=_hash([source, sorted(prices)]), local_ratio=min(prices.values()))
    check = None
    if source == EVENT:
        check, limits = _calendar(base, row, binding, admission)
        info["limits"] = limits
        info["tier"] = tier = "conditional-calendar" if limits or check is None else "calendar"
        if item.get("admitted"):
            support = qualification.corroborate(report, base, row, item, item)
            info["support"] = support
            if support.get("guarded"):
                info["tier"] = tier = "conditional-calendar"
            # The producer already included placement bounds, inter-window
            # contention or completion. Raw CTA prices cannot replace these.
            if support.get("eligible") and support["adjusted"]:
                info["endpoint_basis"] = "producer-bound"
                check = None
    elif source == LOCAL:
        check = _visits(report, item, binding)
    elif source == "frozen-source-normal-service-v1":
        check = _signed_visits(report, base, row, item)
    elif source == RESOURCE_ADMISSION_SOURCE and item.get("admitted"):
        check = _work(resource, base, row, binding)
    if check is not None:
        info.update(delta_ns=check.delta_ns, margin_ns=check.margin_ns, direction=check.direction)
        if check.improving_ctas is not None:
            info.update(improving_ctas=check.improving_ctas, change_may_be_skipped=check.improving_ctas[0] == 0)
        if check.change_may_be_skipped is not None:
            info["change_may_be_skipped"] = check.change_may_be_skipped
    if (weak and source in (WIDTH, LOCAL, VISITS, EVENT) and not item.get("blocked") and item.get("comparable")
            and not item.get("post_layout_binding") and not item.get("refinement")
            and not item.get("guard_projection_sha256")
            and not resource_capacity_losses(resource.get("rejected") or ())
            and not resource_capacity_losses(item.get("resource_rejections") or ())):
        try:
            proof = _weak_service(report, base, row, item, check)
        except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, StopIteration):
            proof = None
        if proof:
            high = max(y for x, y in proof["bounds"].values())
            return info | dict(basis=proof["domain"], weak_proof=proof, rule=WEAK, reason=None,
                               claim="paired-service" if source == WIDTH else info["claim"],
                               tier="conditional-service", hard=False, qualified=True, minimum_speedup=None,
                               direction="non-regressing", delta_ns=(0., high), margin_ns=0.)
    reason = item.get("rejection")
    if not reason and source == EVENT and not info.get("support", {}).get("eligible"):
        reason = info.get("support", {}).get("reason", "unproved-event-domain")
    if not reason and tier == "diagnostic":
        reason = "diagnostic-only"
    if not reason and source == RESOURCE_ADMISSION_SOURCE and item.get("resource_rejections"):
        reason = "unresolved-resource-checks"
    if not reason and (item.get("blocked") or not item.get("comparable")):
        reason = "no-covered-price"
    if not reason and source == WIDTH and not _width_proof(report, item):
        reason = "pressure-without-paired-service"
    if not reason and source == WIDTH and item.get("pipeline_service_sha256"):
        info["claim"] = "paired-service"
    if not reason and item.get("guard_projection_sha256"):
        reason = "local-guard-without-completion-proof"
    if not reason and source == EVENT and check is None and not info.get("endpoint_basis"):
        reason = "missing-bound-calendar"
    dominance = source == LOCAL and qualification.local_dominance(report, base, row, item, check)
    signed = source == VISITS and check.qualifies
    if not reason and source == LOCAL and not dominance:
        reason = "unproved-local-dominance"
    if not reason and check is not None and not check.qualifies and not dominance:
        reason = check.reason or "unproved-service-margin"
    if not reason and not item.get("admitted"):
        reason = "producer-domain-incomplete"
    if item.get("refinement") and not reason:
        if not _verified_refinement(report, item):
            return info | dict(qualified=False, hard=False, reason="unbound-refinement")
        return info | dict(qualified=True, hard=False, rule="paired-refinement", direction="faster",
                           basis=_hash([source, item["refinement"]["parent"]]), reason=None, minimum_speedup=None)
    if (dominance or signed) and not reason:
        info.update(rule=DOMINANCE if dominance else SIGNED, paired_floor=check.minimum_speedup)
        # A guaranteed local saving is not a whole-kernel ratio.
        return info | dict(basis=_hash([source, item.get("control_sha256"), "shared-control-paths"]),
                           reason=None, hard=False, qualified=True, minimum_speedup=None)
    if not reason and source == EVENT and info.get("support", {}).get("direction_only"):
        return info | dict(basis=_hash([source, binding.context, "residual"]), reason=None, hard=False,
                           qualified=True, minimum_speedup=None, direction="faster", tier="conditional-service")
    lower = check.minimum_speedup if check else None
    if changed := info.get("support", {}).get("minimum_changed_service_ratio"):
        lower = min(lower, changed) if lower is not None else changed
    ratio = _relative(item, binding, tier, lower, admission)
    if not reason and not ratio.qualifies:
        reason = ratio.reason
    # Distinct scopes are never sorted by mixing incompatible numerical gains.
    domain = item.get("matrix_axis_order") or {}
    labels = tuple(sorted(item.get("scenario_speedups") or item.get("conditional_ratios") or ()))
    basis = _hash([source, item.get("basis"), domain.get("basis_sha256"), labels, bool(item.get("symbolic_visit_prices"))])
    return info | dict(basis=basis, reason=reason, hard=False, qualified=not reason and ratio.qualifies,
                       minimum_speedup=ratio.minimum_speedup, direction=info.get("direction", ratio.direction))



def verified_normal_member(report, quote):
    """Look up the frozen Normal member for a validated producer quote.

    Quotes may carry a projection or a materialization identity rather than
    the full reader record. Match every supplied identity before handing the
    canonical row to the physical reader, which checks its own cached entry.
    """
    if not active(report):
        return quote
    key = candidate_key(quote)
    members = [r for r in report["unified_rows"] if candidate_key(r) == key]
    if len(members) != 1 or not _binding(report, report["unified_baseline"], members[0], quote):
        raise ValueError("ambiguous or stale Normal service quote")
    if "normal_ttgir_sha256" in quote and quote["normal_ttgir_sha256"] != members[0]["normal_ttgir_sha256"]:
        raise ValueError("conflicting Normal ABI identity")
    return members[0]


def _exchange_direction(report, base, row, event):
    """A soft exchange limit can request an independent Normal service comparison.

    A larger number of waves can lower issue latency while increasing total
    work. Demand and path are constraints here, not additional price votes.
    The calendar alone never discharges its missing exchange capacity.
    """
    if (event.get("source") != EVENT or event.get("admitted") is not True
            or event.get("needs_service_review") is not True or event.get("comparable") is not True
            or event.get("blocked") or event.get("rejection") or event.get("completion_quote")
            or event.get("window_comparison") or event.get("post_layout_binding")
            or not event.get("ordinary_event_binding") or not _binding(report, base, row, event)
            or row["num_warps"] <= base["num_warps"]):
        return False
    profiles = report.get("unified_profiles") or ()
    prices = event.get("scenario_speedups") or {}
    left, right = base.get("scenarios") or (), row.get("scenarios") or ()
    if (not profiles or len(set(profiles)) != len(profiles) or set(prices) != set(profiles)
            or any([p.get("profile_sha256") for p in side] != list(profiles) for side in (left, right))):
        return False
    for before, after in zip(left, right, strict=True):
        a = qualification._receipt(before, base)
        b = qualification._receipt(after, row)
        if not a or not b or a["context_sha256"] != b["context_sha256"]:
            return False
        x, y = ((p.get("exchange") or {}).get("geometries") for p in (a, b))
        if type(x) is not int or type(y) is not int or not 0 < y <= x:
            return False
        for name in ("critical_path_ns", "resource_demand_ns", "valu_partition_demand_ns", "predicted_ns"):
            old, new = before.get(name), after.get(name)
            if not valid_cost(old) or not valid_cost(new) or not DIRECTION_ADMISSION.qualifies_speedup(old / new):
                return False
        quoted = prices[before["profile_sha256"]]
        if not valid_cost(quoted) or not isclose(quoted, before["predicted_ns"] / after["predicted_ns"],
                                              rel_tol=1e-12):
            return False
    return True


def request_exchange_service(report, previous):
    """Reopen the service question only. Hardware and previous risk vetoes stand."""
    risk = report.get("wave_risk") or {}
    if (not active(report) or previous.get("source") != EVENT or previous.get("admitted")
            or previous.get("rejection") != "uncovered-exchange-capacity" or previous.get("blocked")
            or report.get("backend_attempts") or risk.get("errors") or risk.get("removed")
            or report.get("wave_secondary")):
        return False
    key = candidate_key(previous)
    reviews = [p for p in report["decision_authority"].get("reviews", ()) if candidate_key(p) == key]
    if (len(reviews) != 1 or reviews[0].get("reason") != previous["rejection"]
            or reviews[0].get("direction") != "faster" or reviews[0].get("hard") is not False
            or reviews[0].get("conflicts") or reviews[0].get("qualified")):
        return False
    rows = [p for p in report["unified_rows"] if candidate_key(p) == key]
    events = [p for p in report["unified_event_evidence"] if candidate_key(p) == key]
    base = report["unified_baseline"]
    return (len(rows) == len(events) == 1 and _binding(report, base, rows[0], previous) is not None
            and _exchange_direction(report, base, rows[0], events[0]))


def _exchange_service(report, base, row, event, diagnosis, quote, check, resource):
    """Combine two directions on the same pair. Never multiply the two gains."""
    if (diagnosis.get("reason") != "uncovered-exchange-capacity" or diagnosis.get("direction") != "faster"
            or not check.get("qualified") or check.get("pair") != diagnosis.get("pair")
            or resource_capacity_losses(resource.get("rejected") or ())
            or not _exchange_direction(report, base, row, event)):
        return False
    if check.get("rule") == "paired-refinement":
        # The admission pass separately requires the exact parent to survive.
        if quote.get("source") != "normal-local-reduction-v1" or not _verified_refinement(report, quote):
            return False
        parent = tuple(quote["refinement"]["parent"])
        rows = [x for x in report["unified_rows"] if candidate_key(x) == parent]
        if len(rows) != 1:
            return False
        earlier = rows[0].get("scenarios") or ()
        return (len(earlier) == len(row["scenarios"]) and
                all(x.get("profile_sha256") == y["profile_sha256"]
                    and valid_cost(x.get("predicted_ns")) and y["predicted_ns"] <= x["predicted_ns"]
                    for x, y in zip(earlier, row["scenarios"])))
    if quote["source"] != WIDTH or not _width_proof(report, quote):
        return False
    proof = report["width_cost"]["nonmatrix_review"]
    tests = [p for p in proof["checks"] if p.get("num_warps") == row["num_warps"] and p.get("accepted")]
    if len(tests) != 1 or not (proof.get("bounded_reference") or {}).get("request_bounds"):
        return False
    from .nonmatrix_width import compare
    # Re-evaluate the issue and request endpoints from the proof, without
    # credit for a separate paired-request estimate or any nominal timing.
    entry = tests[0]
    if not entry["candidate"].get("request_bounds"):
        return False
    try:
        service = compare(proof["bounded_reference"], entry["candidate"], entry["issue_ratio"])
        return (service == entry.get("independent_request_gain")
                and DIRECTION_ADMISSION.qualifies_speedup(service))
    except (ValueError, TypeError, ArithmeticError, IndexError, KeyError):
        return False


def _consensus(report, base, row, head, resource, alternatives, peers, *, weak=False, supplemental=False):
    """Conjoin evidence attached to this exact pair. Never sum overlapping quotes."""
    key = candidate_key(row)
    sources = [head]
    removed = (report.get("wave_risk") or {}).get("removed", ())
    removed_keys = {candidate_key(p) if isinstance(p, dict) else tuple(p) for p in removed}
    sealed = (head.get("post_layout_binding") or head.get("source") == HARD
              or report.get("backend_attempts") or key in removed_keys)
    if not sealed:
        for alt in (*alternatives, *peers):
            if (candidate_key(alt) != key or alt.get("post_layout_binding")
                    or alt.get("source") == head["source"] or not _binding(report, base, row, alt)):
                continue
            if alt not in sources:
                sources.append(alt)

    # A conditional event may have a nominal price and yet lack a covered
    # direction. Preserve the independently verified shared-control proof.
    if (not sealed and any(x.get("needs_service_review") for x in sources)
            and not resource_capacity_losses(resource.get("rejected") or ())
            and not any(x.get("source") == VISITS for x in sources)):
        for proof in (report.get("default_source_cost") or {}).get("candidates", ()):
            if candidate_key(proof) == key and proof.get("admitted"):
                sources.append(dict(num_warps=key[0], trial=key[1], source=VISITS,
                                    materialized_input_sha256=row["materialized_input_sha256"],
                                    first_visible_wave_budget=row.get("first_visible_wave_budget", key[1]),
                                    normal_projection_sha256=proof.get("normal_sha256"),
                                    baseline_normal_sha256=proof.get("reference_normal_sha256"),
                                    control_sha256=proof.get("control_sha256"),
                                    comparable=True, admitted=True, blocked=False, rejection=None))
    # A structurally unpriced proposal is not an alternative completion
    # time. Only compare complete prices, or disjoint signed work which
    # passed its own coverage and capacity checks.
    results = []
    for proposal in sources:
        info = _review(report, base, row, proposal, resource, weak=weak,
                       supplemental=supplemental and proposal is head)
        if info["hard"]:
            return proposal, info
        if info["qualified"]:
            qualification.reconcile(info, proposal, peers)
        results.append((proposal, info))
    event = next(((p, i) for p, i in results if p["source"] == EVENT), None)
    conflicts = set()
    for quote, check in results:
        if not check.get("pair") or not quote.get("comparable"):
            continue
        full = bool(quote.get("calibration_sha256") and quote.get("normal_pair"))
        if quote.get("whole_kernel_time") is True:
            full = (quote is head or bool(quote.get("context_sha256") and quote.get("normal_pair"))
                    or bool(quote.get("basis") and quote.get("basis") == head.get("basis")
                            and quote.get("scope") == head.get("scope")
                            and set(quote.get("scenario_speedups") or ()) == set(head.get("scenario_speedups") or ())))
        complete_calendar = (quote["source"] == EVENT and check["tier"] == "calendar" and
                             check.get("direction") in ("slower", "tie", "uncertain"))
        values = quote.get("scenario_speedups") or {}
        if ((full or complete_calendar) and values and all(map(valid_cost, values.values()))
                and min(values.values()) <= 1
                and quote.get("rejection") in (None, "below-adoption-margin", qualification.MARGIN)):
            conflicts.add(quote["source"])
    for quote, check in results:
        if not check["qualified"]:
            continue
        if conflicts:
            check.update(qualified=False, conflicts=sorted(conflicts), reason="contradictory-bound-kernel-price")
        elif event and quote["source"] != EVENT:
            ev, diagnosis = event
            # Never promote a local proxy over a blocked, complete or
            # unverified calendar. A missing price is not a negative vote.
            if (ev.get("blocked") or ev.get("comparable")) and not diagnosis.get("qualified"):
                covered = (ev.get("needs_service_review") and
                           (quote.get("whole_kernel_time") is True or
                            quote.get("calibration_sha256") and quote.get("normal_pair") or
                            check.get("rule") == SIGNED and diagnosis.get("reason") in (
                                "no-critical-path-relief", "no-scheduled-work-relief", "missing-service-endpoint")))
                if not covered and _exchange_service(report, base, row, ev, diagnosis, quote, check, resource):
                    covered = True
                    check["joint_exchange_comparison"] = dict(
                        calendar=diagnosis["reason"], independent=quote["source"], pair=check["pair"],
                        scenario_speedups=dict(ev["scenario_speedups"]))
                if not covered:
                    check.update(qualified=False, reason="uncovered-calendar-conflict")
    joint_evidence.combine(report, base, row, resource, results)
    eligible = [(p, i) for p, i in results if i["qualified"]]
    if eligible:
        selected, info = min(eligible, key=lambda t: (t[1].get("rule") == WEAK,
                                                     _TIERS.index(t[1]["tier"]), t[1]["basis"], t[0]["source"]))
    else:
        selected, info = results[0]
    if len(results) > 1:
        info["evidence"] = sorted((dict(source=i["source"], role=i["claim"], tier=i["tier"],
                                       direction=i.get("direction", "uncertain"), reason=i.get("reason"),
                                       qualified=i["qualified"]) for p, i in results),
                                  key=lambda i: (i["source"], i["tier"], str(i["reason"])))
    if selected is not head:
        selected = selected | dict(evidence_sources=sorted({p["source"] for p in sources}))
    return selected, info


def finish(report, pool):
    """Consider deferred non-regression proofs only after the last strict proposal.

    An actual risk removal or backend failure is not an empty strict pool.
    Never retry through a weaker policy after either of those outcomes.
    """
    risk = report.get("wave_risk") or {}
    if (not active(report) or pool.get("admitted") or not pool.get("reference")
            or report.get("backend_attempts") or risk.get("removed") or risk.get("errors")
            or report.get("wave_secondary") or report["decision_authority"].get("permits")):
        return pool
    audit = report["decision_authority"]
    if any(r.get("qualified") for r in audit["reviews"]):
        return pool
    eligible = {candidate_key(r) for r in audit["reviews"]
                if r.get("pair") and not r.get("hard") and not r.get("conflicts")}
    current = {candidate_key(x): x for x in pool["decisions"]}
    offers = {}
    for saved in audit.get("deferred", ()):
        key = candidate_key(saved)
        prior = current.get(key)
        if (key in eligible and prior and not prior.get("blocked") and prior.get("source") == saved["source"]
                and prior.get("rejection") in ("unproved-strict-direction", "unproved-local-dominance")
                and dict(prior, admitted=True, rejection=None) == saved):
            offers[key] = saved
    checks = ((report.get("width_cost") or {}).get("nonmatrix_review") or {}).get("checks", ())
    for c in checks:
        offer = c.get("weak_offer")
        if not offer or offer.get("source") != WIDTH:
            continue
        key = candidate_key(offer)
        prior = current.get(key)
        # A dynamic supply diagnostic is not a complete negative price.
        # Require the original unblocked, missing-price event, the original
        # diagnostic, and a new paired-service proof on this same member.
        missing = (prior and not prior.get("blocked") and not prior.get("comparable")
                   and prior.get("source") == EVENT and prior.get("rejection") == "missing-reference-cost")
        if (prior and prior == c.get("prior") and not prior.get("admitted")
                and (prior.get("source"), prior.get("rejection")) in {
                    ("projected-dynamic-work", "dynamic service reduces issue or resident supply"),
                    (RESOURCE_ADMISSION_SOURCE, "per-CTA-demand-increases"),
                    (RESOURCE_ADMISSION_SOURCE, "shared-scenarios-regression")}
                and not prior.get("whole_kernel_time") and not prior.get("service_scope")
                and not prior.get("service_state")):
            ev = [e for e in report["unified_event_evidence"] if candidate_key(e) == key]
            missing = (len(ev) == 1 and ev[0].get("source") == EVENT and not ev[0].get("blocked")
                       and not ev[0].get("comparable") and ev[0].get("rejection") == "missing-reference-cost"
                       and ev[0].get("materialized_input_sha256") == prior.get("materialized_input_sha256"))
        if (key in eligible and missing
                and prior.get("materialized_input_sha256") == offer.get("materialized_input_sha256")):
            offers[key] = offer
    # A conditional event offer must be the exact original admitted quote,
    # or the producer's own direction-only recheck on the frozen scores.
    events = {candidate_key(q): q for q in report.get("unified_event_evidence", ())}
    checked = {candidate_key(q): q for q in report.get("event_domain_checks", ())}
    for entry in report.get("event_changed_service_checks", ()):
        key = candidate_key(entry)
        prior, event = current.get(key), events.get(key)
        if (key not in eligible or key in offers or not prior or not event
                or (prior.get("blocked") and not qualification.marginal(prior))
                or prior.get("source") != EVENT or event.get("source") != EVENT
                or prior.get("materialized_input_sha256") != event.get("materialized_input_sha256")
                or not any(p["proof"].get("delta_lower_ns") == 0 for p in entry["profiles"])):
            continue
        if event.get("admitted") and dict(prior, admitted=True, rejection=None) == event:
            offers[key] = event
        elif qualification.marginal(event) and key in checked and prior == event:
            if qualification.corroborate(report, report["unified_baseline"],
                                         next(r for r in report["unified_rows"] if candidate_key(r) == key),
                                         event, checked[key], weak=True)["eligible"]:
                offers[key] = checked[key]
    if not offers:
        return pool
    return resolve(report, pool, weak_offers=offers)


def resolve(report, pool, *, weak_offers=None, supplements=None):
    """Resolve one quote per frozen identity and rank only within a common basis."""
    if not active(report) or not pool.get("reference"):
        return pool
    from .admission import _order_register_ties
    base = report["unified_baseline"]
    ref = pool.get("reference_identity") or {}
    if (candidate_key(base) != tuple(pool["reference"]) or not ref.get("materialized_input_sha256")
            or any(ref.get(k) != base.get(k) for k in ("materialized_input_sha256", "input_sha256"))
            or ref.get("normal_sha256") != base.get("physical_input_sha256")
            or ref.get("normal_with_abi_sha256") != base.get("normal_ttgir_sha256")):
        raise ValueError("decision reference identity mismatch")
    by_key = {candidate_key(r): r for r in report["unified_rows"]}
    records = ((report.get("resource_fallback") or {}).get("evidence") or {}).get("candidate_admission", ())
    resources = {candidate_key(r): r for r in records}
    checks = {candidate_key(e): e for e in report.get("event_domain_checks", ())}
    calibrated = (report.get("registered_evidence") or {}).get("calibrated_comparisons") or {}
    peers = {}
    for quotes in calibrated.values():
        for peer in quotes:
            key = candidate_key(peer)
            if (key in by_key and peer.get("calibration_sha256") and peer.get("normal_pair") and peer.get("normal_projection_sha256")
                    and peer.get("baseline_normal_sha256") and _binding(report, base, by_key[key], peer)):
                peers.setdefault(key, []).append(peer)
    quotes = {}
    for quote in pool.get("pair_evidence", ()):
        quotes.setdefault(candidate_key(quote), []).append(quote)
    assessed, seen = [], set()
    audit = report["decision_authority"]
    last = {candidate_key(v): v for v in audit.get("reviews", ())} if weak_offers or supplements else {}
    for item in pool["decisions"]:
        key = candidate_key(item)
        if key in seen or key not in by_key or key == candidate_key(base):
            raise ValueError("duplicate or foreign decision")
        seen.add(key)
        row, resource = by_key[key], resources.get(key, {})
        if supplements:
            info = dict(last[key])
            if key in supplements:
                offer, review = _consensus(report, base, row, supplements[key], resource, quotes.get(key, ()),
                                           peers.get(key, ()), supplemental=True)
                if review["qualified"] and offer is supplements[key]:
                    item, info = offer, review
                else:
                    info["supplement_rejection"] = review.get("reason") or "conflicting-scope"
            assessed.append((item, info))
            continue
        if weak_offers:
            # Reuse the same consensus and conflict rules, never treat an
            # old diagnostic direction as an admission certificate.
            info = dict(last[key])
            if key in weak_offers:
                chain = list(quotes.get(key, ()))
                if item["source"] == EVENT:
                    chain.append(item)
                offer, review = _consensus(report, base, row, weak_offers[key], resource,
                                           chain, peers.get(key, ()), weak=True)
                if review.get("rule") == WEAK and review["qualified"]:
                    info = review
                    item = dict(offer, admitted=True, blocked=False, rejection=None, direction_only=True,
                                admission_rule=WEAK, dominance_sha256=_hash(review["weak_proof"]))
                else:
                    info["weak_rejection"] = review.get("reason") or "unproved-weak-dominance"
            assessed.append((item, info))
            continue
        if item.get("admission_rule") == SUPPORTED:
            item = dict(item, admitted=False, blocked=True, rejection=qualification.MARGIN)
            item.pop("admission_rule")
        item, info = _consensus(report, base, row, item, resource, quotes.get(key, ()), peers.get(key, ()))
        if (qualification.marginal(item) and info.get("pair") and not info["hard"]
                and not report.get("backend_attempts") and not (report.get("wave_risk") or {}).get("removed")):
            checked = checks.get(key)
            support = qualification.corroborate(report, base, row, item, checked)
            if support["eligible"] and _binding(report, base, row, checked):
                trial = dict(item, admitted=True, blocked=False, rejection=None, admission_rule=SUPPORTED)
                candidate, review = _consensus(report, base, row, trial, resource, quotes.get(key, ()),
                                               peers.get(key, ()))
                if review["qualified"] and candidate is trial:
                    info, item = review | dict(rule=SUPPORTED), trial
                else:
                    support.update(eligible=False, reason=review["reason"] or "alternative-proof-required")
                    if review.get("conflicts"):
                        info["conflicts"] = review["conflicts"]
            elif support["eligible"]:
                support.update(eligible=False, reason="unmatched-normal-binding")
            info["support"] = support
            qualification.reconcile(info, item, peers.get(key))
        if info["qualified"] and info.get("minimum_speedup") is None:
            item = dict(item, direction_only=True)
        assessed.append((item, info))
    if weak_offers:
        proofs = {candidate_key(p): i["weak_proof"] for p, i in assessed if i["qualified"]}
        winner = unique_winner(proofs)
        audit["weak_review"] = dict(proposed=sorted(weak_offers), proved=sorted(proofs), winner=winner)
        for item, info in assessed:
            if info["qualified"] and candidate_key(item) != winner:
                info.update(qualified=False, reason="no-unique-weak-winner" if winner is None else "dominated-by-peer")
    reviews, items, groups = [], [], {}
    parents = {candidate_key(p): p for p, i in assessed if i["qualified"] and p["source"] == WIDTH}
    for item, info in assessed:
        if info.get("rule") == "paired-refinement" and info["qualified"]:
            edge = item["refinement"]
            parent = parents.get(tuple(edge["parent"]))
            if (not parent or parent.get("normal_projection_sha256") != edge.get("parent_normal")
                    or parent.get("width_candidate_abi") != edge.get("parent_abi")):
                info.update(qualified=False, reason="unqualified-refinement-parent")
        info["outcome"] = ("conditional-direction" if info["qualified"] and info.get("local_ratio") else
                           "proved-weak-dominance" if info["qualified"] and info.get("rule") == WEAK else
                           "proved-faster" if info["qualified"] else "infeasible" if info["hard"] else
                           "counterevidence" if info.get("conflicts") else
                           "no-strict-gain" if info.get("direction") in ("tie", "slower", "non-regressing")
                           else "insufficient-evidence")
        info["dominance"] = ("conditional" if info["qualified"] and info.get("local_ratio") else
                             "weak" if info["qualified"] and info.get("rule") == WEAK else
                             "strict" if info["qualified"] else
                             "equivalent" if info.get("direction") == "tie" and not info.get("conflicts")
                             and info.get("delta_ns") == (0., 0.) else "uncertain")
        points = info.get("support", {}).get("completion", ())
        if points and len(points) == len(report.get("unified_profiles", ())):
            info["score_ns"] = max(p["worst_ns"] for p in points)
            if info["qualified"] and info["score_ns"] == 0:
                info.update(dominance="weak", outcome="proved-weak-dominance",
                            scheduled_speedup=info.get("minimum_speedup"), minimum_speedup=None)
        info["verdict"] = completion_delta.verdict(info)
        reviews.append(info)
        if info["qualified"]:
            info.setdefault("rule", "primary")
            groups.setdefault((info["rule"] != "primary", _TIERS.index(info["tier"]), info["basis"]), []).append((item, info))
        elif item.get("admitted") or info["hard"]:
            if (not weak_offers and item.get("admitted") and not info["hard"]
                    and info.get("direction") == "non-regressing" and not info.get("conflicts")
                    and item["source"] in (LOCAL, VISITS) and not item.get("rejection")
                    and info["reason"] in ("unproved-strict-direction", "unproved-local-dominance")):
                audit.setdefault("deferred", []).append(dict(item))
            item = item | dict(admitted=False, blocked=info["hard"], rejection=info["reason"])
            item.pop("admission_rule", None)
        items.append(item)

    def stable(pair):
        row = pair[0]
        return row.get("first_visible_wave_budget", row["trial"]), row["trial"], row["num_warps"], row["materialized_input_sha256"]
    def priority(group):
        return group[:2], min(stable(p) for p in groups[group]), group[2]
    order = []
    for group in sorted(groups, key=priority):
        ordinary = joint_evidence.ordinary_order(base, by_key, groups[group])
        scored = [i.get("support", {}).get("completion") for _, i in groups[group]]
        paired = all("score_ns" in i for _, i in groups[group]) and all(
            [p["profile"] for p in points] == list(report["unified_profiles"]) for points in scored)
        def order_key(pair):
            row, info = pair
            if paired:
                scores = info["support"]["completion"]
                return info["score_ns"], scores[0]["nominal_ns"], stable(pair)
            axis = row.get("matrix_axis_order") or {}
            return (axis.get("worst_time_ratio", 0), -ordinary.get(candidate_key(row), 1.0),
                    -(info["minimum_speedup"] or info.get("local_ratio") or 1.0), stable(pair))
        ordered = [p[0] for p in sorted(groups[group], key=order_key)]
        order.extend(_order_register_ties(ordered))
    for child in [p for p in order if p.get("refinement")]:
        order.remove(child)
        order.insert(order.index(parents[tuple(child["refinement"]["parent"])]), child)
    result = pool | dict(decisions=items, admitted=order, admitted_sha256=digest(
        json.dumps([ref, order], sort_keys=True, allow_nan=False)))
    if supplements and order:
        audit["strict_direction"] = False
        audit["conditional_pairs"] = [candidate_key(p) for p in order]
        result["uncovered"] = [k for k in pool.get("uncovered", ()) if tuple(k) not in audit["conditional_pairs"]]
    if weak_offers and order:
        audit["strict_direction"] = False
        result["uncovered"] = [k for k in pool.get("uncovered", ()) if tuple(k) != winner]
    audit["stages"].append(dict(input_sha256=pool["admitted_sha256"], output_sha256=result["admitted_sha256"],
                                proposed=[candidate_key(i) for i in pool["admitted"]],
                                declined=[i for i in reviews if not i["qualified"] and any(
                                    candidate_key(i) == candidate_key(j) for j in pool["admitted"])],
                                approved=[candidate_key(i) for i in order]))
    audit["reviews"] = reviews
    report["unified_cost"] = result
    return result


def seal(report, queue):
    """Risk can remove a quote. A verified tie break can only reorder peers."""
    if not active(report):
        return queue
    from .dispatch import WaveProposal
    audit = report["decision_authority"]
    approved = {candidate_key(p): p for p in report["unified_cost"]["admitted"]}
    risk = report.get("wave_risk") or {}
    allowed = {tuple(k) for k in risk.get("retained", approved)}
    permits = {}
    for entry in queue:
        proposal = entry if isinstance(entry, WaveProposal) else WaveProposal.priced(entry)
        key, item = proposal.key, proposal.cost
        original = approved.get(key)
        if not original or not item or key not in allowed or key in permits:
            raise ValueError("unapproved deployment queue")
        if item != original:
            tie = report.get("wave_locality") or {}
            binding = tie.get("candidate") or {}
            if (tuple(tie.get("winner") or ()) != key or not binding
                    or item != dict(original, locality_binding=binding,
                                    normal_projection_sha256=binding.get("normal_sha256"))):
                raise ValueError("changed quote after risk review")
        suffix = proposal.post_layout.binding if proposal.post_layout is not None else None
        if (suffix != item.get("post_layout_binding") or proposal.policy != item["source"]
                or proposal.normal_sha != item.get("normal_projection_sha256")):
            raise ValueError("changed deployment identity")
        permits[key] = _hash(item)
    audit["permits"] = [dict(num_warps=w, trial=t, sha256=value) for (w, t), value in permits.items()]
    audit["removed"] = [key for key in approved if key not in permits]
    audit["queue_sha256"] = _hash(audit["permits"])
    return queue


def require_permit(report, proposal):
    if not active(report):
        return
    audit = report["decision_authority"]
    permits = audit.get("permits", ())
    item = proposal.cost or {}
    suffix = proposal.post_layout.binding if proposal.post_layout is not None else None
    if (audit.get("queue_sha256") != _hash(permits) or not permits
            or proposal.policy != item.get("source") or proposal.normal_sha != item.get("normal_projection_sha256")
            or proposal.prepared is not None or suffix != item.get("post_layout_binding")
            or not any(candidate_key(p) == proposal.key and p["sha256"] == _hash(item) for p in permits)):
        raise ValueError("attempt outside the sealed deployment queue")

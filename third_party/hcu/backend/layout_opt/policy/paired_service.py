"""Pair-specific direction diagnostics and post-admission service scope.

A sign can survive cancellation of unknown common work even when a relative
margin does not. The diagnostic cannot enqueue a candidate. A structural
resource win also needs evidence independent of assumptions that changed.
"""
from ..core.cost import DEFAULT_ADMISSION, RESOURCE_ADMISSION_SOURCE, valid_cost
from ..core.identity import candidate_key
from ..core.profiles import UNIFIED_V2, deployment_limits
from ..models.partition_placement import UNRESOLVED

EVENT = "unified-event-calendar"
PLACEMENT = "partition-only-gain-with-unpriced-concurrency"
ADDRESS = "exchange-only-gain-with-unresolved-address-service"


def direction(reference, candidate, *, common_unknown=False):
    """Return signed, paired differences. Ratios require the full denominator."""
    if not reference or not candidate or reference.keys() != candidate.keys():
        return None
    differences, margins = {}, {}
    for profile, old in reference.items():
        new = candidate[profile]
        if not profile or not valid_cost(old) or not valid_cost(new):
            return None
        differences[profile] = old - new
        if not common_unknown:
            ratio = old / new
            if not valid_cost(ratio):
                return None
            margins[profile] = ratio
    low, high = min(differences.values()), max(differences.values())
    weakest = min(margins.values()) if margins else None
    return dict(delta_ns=[low, high], direction="faster" if low > 0 else "slower" if high < 0 else
                "tie" if low == high == 0 else "uncertain", minimum_speedup=weakest,
                margin_proven=weakest is not None and DEFAULT_ADMISSION.qualifies_speedup(weakest))


def _profiles(base, row):
    left, right = base.get("scenarios"), row.get("scenarios")
    if not left or not right or len(left) != len(right):
        return ()
    pairs = tuple(zip(left, right))
    if any(not a.get("profile_sha256") or a["profile_sha256"] != b.get("profile_sha256")
           for a, b in pairs):
        return ()
    return pairs


def _calendar(pairs):
    if not pairs:
        return None
    times = {}, {}
    limits = set()
    for a, b in pairs:
        for side, point in zip(times, (a, b)):
            profile = point["profile_sha256"]
            if profile in side or point.get("failure") or "calendar_demand_pruned" in point:
                return None
            side[profile] = point.get("predicted_ns")
            limits.update(deployment_limits(point))
            if gap := (point.get("partition_placement") or {}).get("gap"):
                limits.add(gap)
            receipt = point.get("service_receipt") or {}
            limits.update((receipt.get("buffer_domain") or {}).get("warnings") or ())
    comparison = direction(*times)
    if comparison is None:
        return None
    return dict(**comparison, remaining_limits=sorted(limits))


def _resource_scope(base, row, record, pairs):
    """A proxy cannot certify a win on the very resource it cannot place.

    Use the Normal observations of this candidate, never those of the
    previous best. A proved exchange replacement has its own checks.
    """
    proof = record.get("paired_work") or {}
    if (not pairs or not proof.get("reference_sha256") or not proof.get("candidate_sha256")
            or proof["reference_sha256"] != base.get("physical_input_sha256")
            or proof["candidate_sha256"] != row.get("physical_input_sha256")
            or proof["candidate_sha256"] != record.get("physical_input_sha256")
            or record.get("cost_comparable") is not True or record.get("rejected")):
        return None
    reduced = set(proof.get("reductions") or ())
    info = dict(work_reductions=sorted(reduced))
    if (not reduced or row["num_warps"] >= base["num_warps"] or record.get("register_exchange")
            or (record.get("collective_exchange") or {}).get("rejection", True) is None):
        return info
    # A changed CTA width changes the unobserved concurrency geometry.
    # When partition service is the sole witness, a missing endpoint and
    # unverified partition placement leave no independent saving.
    if reduced == {"partition_service_ns"}:
        for a, b in pairs:
            if ((b.get("partition_placement") or {}).get("gap") == UNRESOLVED
                    and any(str(p.get("failure") or "").startswith("missing buffer concurrency endpoint")
                            for p in (a, b))):
                return info | dict(veto=PLACEMENT)
    # Identical diagnostic strings are not an address-equivalence proof.
    # Without an independent synchronization or global traffic reduction,
    # fewer exchange bytes do not cover the changed distribution of loads.
    if (reduced <= {"partition_service_ns", "on_chip_exchange_bytes", "lds_bytes"}
            and all(str(p.get("failure") or "").startswith("unresolved memory access:")
                    and "address/stride/program-id/loop-index" in p["failure"]
                    for pair in pairs for p in pair)
            and not (record.get("service_review") or {}).get("state") == "local-work-covered"):
        return info | dict(veto=ADDRESS)
    return info


def review_service(report, base, queue):
    """Observe every quoted pair but only veto bound structural nominations."""
    if report.get("layout_opt_policy") != UNIFIED_V2 or not base:
        return [], {}
    rows = {candidate_key(r): r for r in report.get("unified_rows", ())}
    details = (report.get("resource_fallback") or {}).get("evidence") or {}
    resources = {candidate_key(v): v for v in details.get("candidate_admission", ())}
    winners = {candidate_key(r): r for r in queue}
    audit, vetoes = [], {}
    for item in report["unified_cost"].get("decisions", ()):
        key = candidate_key(item)
        row = rows.get(key)
        if not row or not row.get("materialized_input_sha256") or (
                item.get("materialized_input_sha256") != row["materialized_input_sha256"]):
            continue
        proposal = winners.get(key)
        pairs = _profiles(base, row)
        calendar = _calendar(pairs)
        source = item.get("source")
        # The calendar of an original layout is not a quote for a
        # post-layout transform, even if the two share a candidate key.
        if item.get("post_layout_binding"):
            calendar = None
        entry = dict(num_warps=key[0], trial=key[1], source=source, nominated=proposal is not None,
                     evidence="structural" if source == RESOURCE_ADMISSION_SOURCE else
                     "calendar" if source == EVENT and calendar and not calendar["remaining_limits"] else
                     "conditional" if item.get("comparable") else "unknown",
                     direction_only=False)
        if calendar is not None:
            entry["calendar"] = calendar
            entry["direction_only"] = bool(
                source == EVENT and item.get("comparable") and not item.get("admitted")
                and item.get("rejection") == "candidate-advantage-below-minimum"
                and not calendar["remaining_limits"] and calendar["direction"] == "faster"
                and not calendar["margin_proven"])
        if source == RESOURCE_ADMISSION_SOURCE:
            observation = _resource_scope(base, row, resources.get(key, {}), pairs)
            if observation:
                entry.update(observation)
                if (observation.get("veto") and proposal and proposal.get("source") == source
                        and proposal.get("materialized_input_sha256") == row["materialized_input_sha256"]):
                    vetoes[key] = observation["veto"]
        audit.append(entry)
    return audit, vetoes

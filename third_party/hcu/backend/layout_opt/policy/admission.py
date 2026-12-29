"""Candidate-local precedence, refinement exceptions and stable deployment tiers."""

import json
import math

from ..models.matrix.axis_cost import POLICY as MATRIX_AXIS_POLICY
from ..core.cost import (
    MINIMUM_SPEEDUP, RESOURCE_ADMISSION_SOURCE, RESOURCE_NOMINAL_MARGIN, WaveAdmission,
    can_refine_resource_shared_exchange, can_refine_unpriced_resource_work, resource_capacity_losses,
    resource_price_missing, valid_cost,
)
from ..core.evidence import bind_visible_budget as _bind_visible_budget, resource_evidence
from ..core.identity import candidate_key, digest
from ..core.profiles import deployment_limits as _deployment_limits


UNIFIED_COST_POLICY = "fixed-default-wave-cost-path-shadow-v25"


def same_resource_bound_cutoff(baseline, candidate, event):
    """The calendar stopped on the same coarse resource bound as the default."""
    if event.get("rejection") != "candidate-advantage-below-minimum" or event.get("comparable"):
        return False
    before, after = baseline["scenarios"], candidate["scenarios"]
    if not before or len(before) != len(after):
        return False
    for reference, alternative in zip(before, after, strict=True):
        ref = reference.get("resource_demand_ns")
        cutoff = alternative.get("calendar_demand_pruned")
        if (reference["profile_sha256"] != alternative["profile_sha256"]
                or not valid_cost(reference.get("predicted_ns")) or alternative.get("predicted_ns") is not None
                or not valid_cost(ref) or not valid_cost(cutoff)
                or _deployment_limits(reference) or _deployment_limits(alternative)
                or not math.isclose(ref, cutoff, rel_tol=1e-9, abs_tol=0.0)):
            return False
    return True


def cost_order(evidence):
    """Break an exact deployment tie by verified budget, then generation order."""
    warps, trial = candidate_key(evidence)
    first_budget = evidence.get("first_visible_wave_budget")
    if type(first_budget) is not int or first_budget < trial:
        first_budget = trial
    return -evidence["conservative_speedup"], first_budget, trial, warps, evidence["materialized_input_sha256"]


def deployment_order(evidence):
    """Keep conditional axis transport in its own ordered fallback tier."""
    legacy = cost_order(evidence)
    axis = evidence.get("matrix_axis_order") if evidence["source"] == MATRIX_AXIS_POLICY else None
    if axis is None:
        # A certified active-domain floor cannot rank a fixed whole-kernel time.
        return (2 if evidence.get("symbolic_visit_prices") else 0), *legacy
    # The axis producer binds one default, work proof and set of scenarios
    # per pool. Its conditional transport price cannot rank another source.
    return 1, axis["worst_time_ratio"], *legacy


def may_refine_shared_exchange(decision, reference_width):
    """A partial resource price cannot compare a proved change of LDS mode."""
    if (decision["num_warps"] != reference_width
            or decision["source"] != RESOURCE_ADMISSION_SOURCE
            or not decision["blocked"]):
        return False
    return can_refine_resource_shared_exchange(decision.get("resource_rejections", ()))


def may_refine_loop_exchange(decision):
    """The structural total by itself does not count localized loop exchanges."""
    return (decision["source"] == RESOURCE_ADMISSION_SOURCE and decision["blocked"]
            and decision.get("resource_rejections") == [RESOURCE_NOMINAL_MARGIN])


def may_refine_matrix_replica_transport(decision):
    """Only a non-priced structural model can be refined by the matrix proof."""
    return can_refine_unpriced_resource_work(decision, require_nonregressing_envelope=True)


def _order_register_ties(order):
    """Within a tied width only, move a verified register route ahead of its priced peer."""
    positions = {candidate_key(item): index for index, item in enumerate(order)}
    for index, item in enumerate(order):
        proof = item.get("register_exchange")
        if not proof:
            continue
        slot = positions.get((item["num_warps"], proof["peer_trial"]))
        if slot is None or slot >= index:
            continue
        peer = order[slot]
        if (peer.get("register_exchange") or peer["source"] != RESOURCE_ADMISSION_SOURCE
                or peer["scenario_speedups"] != item["scenario_speedups"]):
            continue
        order[slot], order[index] = item, peer
    return order


def freeze_unified_costs(event_report, resource_report=None, additional_evidence=(), *, matrix_evidence=(),
                         collective_evidence=(), replica_transport_evidence=(), axis_evidence=(), sector_evidence=()):
    """Assign one source per candidate against the unchanged compiler default.

    A known price or physical rejection closes the arm. Only missing evidence
    can advance to the next model. Multi-scenario matrix-axis prices form a
    separate fallback tier because they cover conditional transport only.
    """
    baseline = event_report["unified_baseline"]
    rows = event_report["unified_rows"]
    if baseline is None:
        return dict(policy=UNIFIED_COST_POLICY, reference=None, reference_identity=None, decisions=[],
                    admitted=[], uncovered=[], admitted_sha256=digest("[]"))
    events = {candidate_key(item): item for item in event_report["unified_event_evidence"]}
    resources = {}
    if resource_report:
        detail = resource_report.get("evidence", {})
        proposals = {candidate_key(item): item for item in resource_report["admitted"]}
        scored = {candidate_key(row): row for row in rows}
        admission = WaveAdmission(event_report.get("unified_minimum_speedup", MINIMUM_SPEEDUP))
        for item in detail.get("candidate_admission", ()):
            review = item.get("service_review") or {}
            if review.get("discharged") and (
                    review.get("reference_sha256") != baseline.get("physical_input_sha256")
                    or review.get("candidate_sha256") != scored[candidate_key(item)].get("physical_input_sha256")):
                raise ValueError("service proof bound to a different Normal pair")
        resources = {candidate_key(item): resource_evidence(
            scored[candidate_key(item)], item, proposals.get(candidate_key(item), {}), admission)
            for item in detail.get("candidate_admission", ())}
    matrix = {candidate_key(item): item for item in matrix_evidence}
    collective = {candidate_key(item): item for item in collective_evidence}
    replica_transport = {candidate_key(item): item for item in replica_transport_evidence}
    axes = {candidate_key(item): item for item in axis_evidence}
    sectors = {candidate_key(item): item for item in sector_evidence}
    supplemental = [{candidate_key(item): item for item in source} for source in additional_evidence]
    from . import decision as authority
    central = authority.active(event_report)
    decisions, alternatives = [], []
    for row in sorted(rows, key=candidate_key):
        key = candidate_key(row)
        if key not in events:
            continue
        chain = [source[key] for source in (events, resources, *supplemental) if key in source]
        alternative = matrix.get(key)
        if alternative is not None:
            resource = resources.get(key)
            # Only an independently qualified matrix envelope may refine an old
            # proxy conflict. Keep proven issue/occupancy losses and all fully
            # priced resource decisions. A missing matrix quote changes nothing.
            reasons = resource.get("resource_rejections", ()) if resource else ()
            can_refine = (alternative["admitted"] and alternative.get("resource_work_nonincreasing") is True
                          and (not resource or resource_price_missing(reasons)) and not resource_capacity_losses(reasons))
            if can_refine:
                chain.insert(1, alternative)
        exchange = collective.get(key)
        if exchange and exchange["admitted"] and key in resources:
            resource = resources[key]
            # Preserve a complete event price and a qualified matrix envelope.
            # Refine only the partial same-width resource rejection.
            can_refine = (may_refine_loop_exchange(resource) if exchange["source"] == "projected-loop-collective-exchange-v1"
                          else may_refine_shared_exchange(resource, baseline["num_warps"]))
            if can_refine:
                chain.insert(chain.index(resource), exchange)
        replica = replica_transport.get(key)
        if replica and replica["admitted"] and key in resources:
            resource = resources[key]
            if may_refine_matrix_replica_transport(resource):
                chain.insert(chain.index(resource), replica)
        axis = axes.get(key)
        if axis and axis["admitted"] and key in resources:
            # The same-width normal comparison covers a structural proxy
            # that cannot price the actual LDS transport and collective.
            resource = resources[key]
            if may_refine_matrix_replica_transport(resource):
                chain.insert(chain.index(resource), axis)
        if axis and axis["admitted"] and key not in resources and not any(
                item["comparable"] or item["blocked"] for item in chain):
            chain.insert(1, axis)
        sector = sectors.get(key)
        if sector and sector["admitted"] and same_resource_bound_cutoff(baseline, row, events[key]):
            chain.insert(0, sector)
        if row.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
            chain = [events[key] | dict(blocked=True, admitted=False, rejection=row["failure"])]
        if "physical_input_sha256" in row and row.get("ordinary_event_identity_conflict"):
            chain = [events[key] | dict(blocked=True, admitted=False, comparable=False,
                                        rejection=row["ordinary_event_identity_conflict"])]
        resource = resources.get(key, {})
        state = resource.get("service_state")
        scope = resource.get("service_scope")
        if state == "matrix-comparison-required":
            # Only the full Normal path and the shared-visit matrix price
            # account for both the issue work and its dependency chain.
            chain = [item for item in chain if item is events[key] or item is resource
                     or item.get("source") == "scoped-estimate-shared-visits" or item.get("blocked")]
        elif scope and scope != "matrix" and state != "local-work-covered":
            # A local proxy cannot replace an unresolved scan/gather path.
            chain = [item for item in chain if item is events[key] or item is resource
                     or item.get("whole_kernel_time") is True or item.get("blocked")]
        winner = (authority.collect_choice(chain) if central else
                  next((item for item in chain if item["comparable"] or item["blocked"]), None))
        decision = (winner or chain[-1]) | {"evidence_sources": [item["source"] for item in chain]}
        if central:
            # Preserve each eligible quote, including counterevidence. A
            # producer cannot suppress a stronger proof by registering first.
            if len(chain) > 1 or decision.get("needs_service_review"):
                alternatives.extend(_bind_visible_budget(dict(p), row) for p in chain)
            decision["considered"] = [dict(source=p["source"], tier=authority.scope(p), proposed=p["admitted"],
                                           comparable=p["comparable"], rejection=p.get("rejection")) for p in chain]
        if state and (not winner or central and authority.partial(decision)):
            decision.update(service_scope=scope, service_state=state)
        decisions.append(_bind_visible_budget(decision, row))
    reference_identity = {key: baseline[key] for key in ("input_sha256", "materialized_input_sha256")}
    if baseline.get("physical_input_sha256"):
        reference_identity.update(normal_sha256=baseline["physical_input_sha256"],
                                  normal_with_abi_sha256=baseline["normal_ttgir_sha256"])
    admitted = [item for item in decisions if item["admitted"]]
    scopes = {item["matrix_axis_order"]["basis_sha256"] for item in admitted
              if item["source"] == MATRIX_AXIS_POLICY and "matrix_axis_order" in item}
    if len(scopes) > 1:
        raise ValueError("mixed matrix-axis pricing scopes in one fixed-reference pool")
    order = _order_register_ties(sorted(admitted, key=deployment_order))
    order_sha = digest(json.dumps([reference_identity, order], sort_keys=True, allow_nan=False))
    return dict(policy=UNIFIED_COST_POLICY, reference=list(candidate_key(baseline)), reference_identity=reference_identity,
                decisions=decisions, admitted=order, admitted_sha256=order_sha,
                **({"pair_evidence": alternatives} if central else {}),
                uncovered=[list(candidate_key(item)) for item in decisions
                           if not item["comparable"] and not item["blocked"] or central and (
                               authority.partial(item) or item.get("needs_service_review"))])


def add_default_source_evidence(pool, source_report, events, resource_report=None):
    """Freeze source-frequency prices after the existing priced queue."""
    from ..models.control.default_source_cost import freeze_source_order
    from ..diagnostics.path_cost_breakdown import shadow_summary

    paired = freeze_source_order(source_report, pool, events, resource_report)
    if shadow := shadow_summary(source_report):
        paired["path_cost_shadow"] = shadow
    successes = {candidate_key(entry): entry for entry in paired["admitted"]}
    decisions = []
    for decision in pool["decisions"]:
        qualified = successes.get(candidate_key(decision))
        decisions.append(decision if qualified is None else qualified | dict(
            comparable=True, admitted=True, blocked=False, rejection=None,
            evidence_sources=[*decision["evidence_sources"], qualified["source"]]))
    order = [*pool["admitted"], *paired["admitted"]]
    return pool | dict(decisions=decisions, admitted=order, default_source=paired,
                       uncovered=[key for key in pool["uncovered"] if tuple(key) not in successes],
                       admitted_sha256=digest(json.dumps([pool["reference_identity"], order],
                                                        sort_keys=True, allow_nan=False)))

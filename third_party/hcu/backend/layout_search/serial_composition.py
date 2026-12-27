"""One additional complete trial for serial, independently priced launches.

Stage costs only propose a mapping. The same full-plan predictor must price
the new mapping and choose from the union before any ISA is requested.
"""
from dataclasses import asdict
import math

from .candidate_rules import Rule
from .contracts import OperatorPlan
from .operator_trials import DOMAIN_SIZE


def propose(graph, plans, prediction, domain, *, pool_size):
    """Take one minimum per occurrence from comparable, already verified plans."""
    if (len(graph.calls) < 2 or pool_size >= DOMAIN_SIZE or graph.requires_common_prefix
            or prediction.get('winner_scope') != 'full_pool_model_evidence'
            or prediction.get('unjudged_layouts') or prediction.get('execution_status') == 'incomplete'):
        return None
    winner = prediction.get('selected_candidate')
    scores = prediction.get('candidate_scores', {})
    if winner not in plans or set(scores) != plans.keys():
        return None
    calls = {call.id for call in graph.calls}
    order = [name for name in graph.schedule if name in calls]
    if len(order) != len(calls) or set(order) != calls:
        return None
    prices, choices, parents = {}, {}, {}
    # Prefer the incumbent on ties, then the original proposal order.
    for cid in (winner, *(cid for cid in plans if cid != winner)):
        score = scores[cid]
        stages = score.get('stage_replay') or ()
        if (score.get('status') != 'scored' or score.get('execution_status') != 'completed'
                or score.get('comparability_key') != domain or len(stages) != len(order)
                or any(stage and 'loop_rate' in stage for stage in stages)
                or score.get('inter_stage_cache', {}).get('priced_cache_credit')):
            return None
        values = [(stage or {}).get('point_ticks') for stage in stages]
        if (type(score.get('score')) not in (int, float)
                or not all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in values)
                or not math.isclose(math.fsum(values), score['score'], rel_tol=1e-9)):
            return None
        assignment = dict(plans[cid].assignments)
        for site, ticks in zip(order, values):
            if site not in prices or (ticks < prices[site] and not math.isclose(ticks, prices[site])):
                prices[site], choices[site], parents[site] = ticks, assignment[site], cid
    proposed = OperatorPlan(graph.id, tuple((c.id, choices[c.id]) for c in graph.calls))
    if proposed.id in plans or len(set(parents.values())) < 2:
        return None
    return proposed, parents


def record(collection, report, plan, baseline, parents):
    """Preserve search attribution without creating new kernel variants."""
    pool = report['candidate_pool']
    reference = dict(baseline.assignments)
    changed = tuple((v, v) for name, v in plan.assignments if reference[name] != v)
    collection.rule_ledger.emit(plan.id, changed, Rule.COMPOSITION)
    pool['plans'].append(dict(asdict(plan), id=plan.id,
                              rule_attribution=collection.operator_rule_attribution(plan.id)))
    pool['rule_summary'] = collection.operator_rule_summary(p['id'] for p in pool['plans'])
    pool['serial_composition'] = {'plan_id': plan.id, 'stage_sources': parents,
                                  'initial_plan_count': len(pool['plans']) - 1}
    pool['raw_operator_proposals'] += 1
    admission = pool['operator_admission']
    admission['before'] += 1
    admission['eligible'] += 1
    lowering = report['lowering']
    lowering['model_candidate_count'] += 1
    lowering['complete_plan_stages'][plan.id] = dict(
        pooled=True, lowered=True, model_representative=plan.id, model_evaluated=False)

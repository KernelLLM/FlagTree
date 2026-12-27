"""Commit one TTGIR multi-candidate prediction; no pairwise tournament."""
from dataclasses import dataclass
import math
from .contracts import ContractError

@dataclass(frozen=True)
class Choice:
    plan_id: str | None
    status: str
    reason: str
    unjudged_layouts: tuple[str,...] = ()


def select_prediction(plan_ids, prediction, *, baseline=None):
    """Validate model evidence; a live comparison has no required model baseline."""
    ids=tuple(plan_ids)
    if len(set(ids))!=len(ids) or (baseline is not None and baseline not in ids):
        raise ContractError('Invalid complete candidate pool/baseline')
    if not ids:return Choice(None,'fallback_insufficient','No legal executable model candidate')
    if baseline is not None and len(ids)==1:
        return Choice(baseline,'equivalent_baseline','Only one distinct legal executable plan')
    if prediction is None:return Choice(baseline,'fallback_insufficient','Model failed or produced no complete prediction')
    if prediction.get('schema')!='ttgir-selection.v1' or prediction.get('selection_strategy')!='independent-score':raise ContractError('Not a TTGIR multi-candidate prediction')
    if prediction.get('candidate_count')!=len(ids):raise ContractError('Prediction does not cover the complete model pool')
    selected=prediction.get('selected_candidate');best=prediction.get('best_candidate_set',[])
    unknown=prediction.get('unjudged_layouts',{})
    if not isinstance(best,list) or not isinstance(unknown,dict) or len(set(best))!=len(best) or not set(best)<=set(ids) or not set(unknown)<=set(ids):raise ContractError('Prediction contains foreign/duplicate candidates')
    if selected is None:
        if best:raise ContractError('Best set without execution representative')
        return Choice(baseline,'fallback_insufficient','No candidate has a valid model selection',tuple(sorted(unknown)))
    if selected not in best or selected not in ids or set(best)&set(unknown):raise ContractError('Invalid selected execution representative')
    dispositions=prediction.get('candidate_dispositions',{})
    if not isinstance(dispositions,dict) or set(dispositions)!=set(ids):
        raise ContractError('Missing TTGIR candidate dispositions')
    for cid in best:
        row=dispositions[cid]
        expected='selected_execution_representative' if cid==selected else 'tied_best'
        if not isinstance(row,dict) or row.get('state')!=expected or row.get('status')!='scored':
            raise ContractError('Best candidate has no valid TTGIR disposition')
    row=prediction.get('selected_score') if prediction.get('output_mode')=='fast' else prediction.get('candidate_scores',{}).get(selected)
    value=row.get('score') if isinstance(row,dict) else None
    if not isinstance(row,dict) or row.get('status')!='scored' or row.get('execution_status', 'completed') != 'completed' or not isinstance(value,(int,float)) or isinstance(value,bool) or not math.isfinite(value) or value < 0:
        raise ContractError('Selected candidate has no finite TTGIR score')
    traffic = prediction.get('opaque_traffic_comparison') or {}
    scope = prediction.get('winner_scope', 'full_pool_model_evidence')
    evidence = 'judged subset' if unknown else 'full-pool model evidence'
    if scope in ('sustained_loop_service', 'parametric_loop_service'):
        evidence = scope.replace('_', ' ')
    return Choice(selected,'selected',
        'TTGIR execution representative; '+evidence+
        ('; minimax backing regret' if traffic.get('policy') == 'minimax_regret' else '')+
        ('; tied best set' if len(best)>1 else ''),tuple(sorted(unknown)))

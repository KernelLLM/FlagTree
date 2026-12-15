"""Complete structural candidates -> cost-model winner or exhaustive artifacts."""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict
from .outcome import WinnerBundle, record_selection, terminal_report
from concurrent.futures import TimeoutError as FutureTimeoutError
from pathlib import Path
import json
import os
import time
from . import _require_enabled
from .contracts import ContractError,KernelPlan,OperatorGraph,identity
from .compiler import LoweredVariant,file_sha256
from .candidates import CandidateLimits,CandidateCollection,CandidateBudgetExceeded,CandidateWorkers,CANDIDATE_POLICY
from .sources import KernelSource
from .selection import Choice,select_prediction
from .budget import check_deadline, remaining
from .candidate_workspace import CandidateWorkspace, storage_full
from .recording import write_record as _write_json, ProgressWriter

SearchLimits=CandidateLimits
COMPILE_MODES=('cost-model','all-candidates')

def verify_scored_files(request, selected, graph, mapping):
    """Bind each scheduled occurrence to the precise TTGIR read by the model."""
    entries = [entry for entry in request['candidates'] if entry['id'] == selected]
    if len(entries) != 1:
        raise ContractError('Selected plan is absent or duplicated in the scoring request')
    ttgir = entries[0]['ttgir']
    contract = request['read_contract']
    upper = Path(ttgir['upper_ir'])
    if contract.get(str(upper)) != file_sha256(upper):
        raise ContractError('Scored caller bindings changed')
    calls = json.loads(upper.read_text())['operations']
    kernels = ttgir['kernels']
    if len(calls) != len(kernels) or len(calls) != len(graph.calls):
        raise ContractError('Scored kernel count differs from the complete operator')
    checked = {}
    for call, kernel in zip(calls, kernels):
        name = call['callsite']
        artifact = mapping.get(name)
        if artifact is None or name in checked:
            raise ContractError('Missing or duplicated scored callsite')
        path = artifact.directory / 'final.ttgir'
        if path != Path(kernel['ttgir']) or contract.get(str(path)) != file_sha256(path):
            raise ContractError('Scored final.ttgir differs from continuation input')
        checked[name] = contract[str(path)]
    return checked


@contextmanager
def stage_timing(timings, stage):
    start = time.monotonic()
    try:
        yield
    finally:
        timings[stage] = timings.get(stage, 0.) + time.monotonic() - start

def executable_key(artifact):
    from .compiler import executable_identity
    abi=artifact.directory/'kernel-abi.json'
    if not abi.is_file():raise ContractError('Executable equivalence requires the actual exported ABI')
    return executable_identity(file_sha256(artifact.directory/'kernel.amdgcn'),json.loads(abi.read_text()),artifact.metadata)


class OperatorSearch:
    def __init__(self,*,limits=None,model=None,collection_factory=None,lowering_jobs=2,
                 compile_mode='cost-model'):
        if type(lowering_jobs) is not int or lowering_jobs not in (1,2):raise ContractError('Lowering concurrency must be 1 or 2')
        if compile_mode not in COMPILE_MODES:raise ContractError('Unknown compile mode: '+str(compile_mode))
        self.compile_mode=compile_mode
        self.lowering_jobs=lowering_jobs
        self.limits=limits or CandidateLimits();self.model=model
        self.collection_factory=collection_factory or CandidateCollection

    def prepare(self,graph:OperatorGraph,sources,directory,*,prefix_certificate=None,origin='explicit_aot_graph',finalize=True,deadline=None):
        with terminal_report(Path(directory) / 'report.json') as report:
            bundle = self.compile(graph, sources, directory, report, prefix_certificate=prefix_certificate,
                                  origin=origin, finalize=finalize, deadline=deadline)
            return record_selection(report, bundle)

    def _score_reference(self, model, graph, mapping, directory, *, deadline, captured, origin, prefix_certificate):
        from .contracts import OperatorPlan
        from .model_adapter import score_official

        plan = OperatorPlan(graph.id, tuple((call.id, mapping[call.id].id) for call in graph.calls))
        options = dict(deadline=deadline, origin=origin, prefix_certificate=prefix_certificate)
        try:
            preflight = getattr(model, 'baseline_preflight', None)
            if preflight is not None:
                return preflight(graph, plan.id, mapping, directory, **options)
            result, _ = score_official(model, graph, plan.id, mapping, directory, **options)
            return result
        except Exception as error:
            if not captured:
                raise
            return dict(plan_id=plan.id, reference_available=False, known_unscorable=False,
                        execution_status='timed_out' if isinstance(error, TimeoutError) else 'failed',
                        error_type=type(error).__name__, reason=str(error))

    def _collect(self, graph, sources, directory, *, work_deadline, deadline, staged, report):
        staged = (staged and self.collection_factory is CandidateCollection and
                  os.environ.get('HCU_LAYOUT_WORKER_MODE', 'persistent') == 'persistent')
        timings = report['timings_seconds']
        begin = time.monotonic()
        while True:
            with CandidateWorkspace(directory, enabled=staged) as workspace:
                collection = None
                try:
                    options = {'workspace': workspace} if workspace.staged else {}
                    collection = self.collection_factory(graph, sources, directory, self.limits,
                                                         deadline=work_deadline, **options)
                    plans = []
                    iterator = collection.iter_operator_plans()
                    try:
                        for plan in iterator:
                            check_deadline(deadline)
                            plans.append(plan)
                    except CandidateBudgetExceeded as error:
                        report['diagnostics'].append({'stage': 'enumeration',
                            'error_type': type(error).__name__, 'reason': str(error)})
                        if not plans:
                            raise
                    finally:
                        iterator.close()
                except BaseException as error:
                    close = getattr(collection, 'close', None)
                    if close is not None:
                        close()
                    if workspace.staged and storage_full(error):
                        # A task can outgrow the reserved headroom. Retry the
                        # pool in the output directory under the same deadline.
                        staged = False
                        report['diagnostics'].append({'stage': 'candidate-workspace', 'reason': str(error)})
                        continue
                    workspace.publish()
                    raise
                else:
                    try:
                        workspace.publish()
                    except BaseException:
                        close = getattr(collection, 'close', None)
                        if close is not None:
                            close()
                        raise
                    report['candidate_storage'] = workspace.mode
                    timings['candidate_publication'] = workspace.publish_seconds
                    return collection, plans
                finally:
                    timings['candidate_generation'] = time.monotonic() - begin

    def compile(self, graph, sources, directory, report, *, prefix_certificate=None,
                origin='explicit_aot_graph', finalize=True, deadline=None):
        """Return the chosen products and accumulate evidence for the caller's report."""
        _require_enabled()
        start=time.monotonic()
        deadline=start+self.limits.wall_time_seconds if deadline is None else deadline
        check_deadline(deadline)
        # Exhaustive mode has no model export/selection phase.  Let candidate
        # lowering use the full search budget and spend whatever remains on
        # finalizing every executable; the winner mode keeps its finalization
        # reserve for the selected plan.
        finalization_reserve=0 if self.compile_mode == 'all-candidates' else \
            min(self.limits.finalization_seconds,remaining(deadline)/4)
        work_deadline=deadline-finalization_reserve
        from .artifacts import read_verified_variant,finalize_selected_binary,official_bundle
        from .contracts import OperatorPlan
        directory=Path(directory).resolve()
        if directory.exists() and any(directory.iterdir()):raise ContractError('Search runs are immutable; use a fresh directory')
        if set(sources)!={c.id for c in graph.calls}:raise ContractError('Sources must cover every call occurrence')
        for call in graph.calls:
            if file_sha256(sources[call.id].ttir)!=call.specialization:raise ContractError('Kernel source hash differs from specialization')
        if graph.requires_common_prefix and not prefix_certificate:raise ContractError('Actual common-prefix certificate is required')
        directory.mkdir(parents=True,exist_ok=True);diagnostics=[];timings={};collection=None
        progress=ProgressWriter(directory/'progress.json')
        report.update({'schema':'hcu-operator-search.v3','graph_id':graph.id,'origin':origin,'limits':asdict(self.limits),
            'compile_mode':self.compile_mode,
            'candidate_policy':CANDIDATE_POLICY,'candidate_gpu_execution':False,'operator_timings_used':False,
            'status':'preparing','diagnostics':diagnostics,'timings_seconds':timings,'lowering_jobs':self.lowering_jobs,'unselected_binary_linking':False,
            'candidate_validity':('final TTGIR and ISA verified for all complete candidates' if self.compile_mode == 'all-candidates'
                                  else 'final TTGIR verified for all; executable lowered after selection')})
        _write_json(directory/'input.json',{'graph':asdict(graph),'sources':{k:{'ttir':str(v.ttir.resolve()),'options':v.options} for k,v in sources.items()},
            'prefix_certificate':prefix_certificate,'compile_mode':self.compile_mode})
        model=self.model if self.compile_mode == 'cost-model' else None
        if self.compile_mode == 'cost-model' and model is None:
            from .model_adapter import OperatorModelAdapter
            from .resources import model_runtime_options
            model=OperatorModelAdapter(**model_runtime_options())
        # The metadata-only AOT diagnostic has no guaranteed main JIT product.
        # Keep its existing fallback contract (and that of the exhaustive mode).
        captured_model=origin=='compiler_region' and self.compile_mode=='cost-model'
        baseline_ineligible=False
        official_artifacts={}
        begin_search=getattr(model,'begin_search',None)
        if begin_search is not None:begin_search(deadline=deadline)
        snapshot=getattr(model,'artifact_snapshot',None)
        try:
            for call in graph.calls:
                path=sources[call.id].ttir.parent/'official'
                if not (path/'manifest.json').is_file() or (captured_model and not all(
                        (path/name).is_file() for name in ('kernel.hsaco','binary-manifest.json'))):
                    official_artifacts={}; break
                official_artifacts[call.id]=(snapshot.acquire(path) if snapshot is not None
                    else read_verified_variant(path,deadline=deadline))
            if captured_model and not official_artifacts:
                raise ContractError('Captured search requires the complete ordinary JIT product before candidate construction')
            preflight = getattr(model, 'baseline_preflight', None)
            if official_artifacts and (captured_model or callable(preflight)):
                # A timed-out gate must leave time to compile and measure ordinary variants.
                gate_deadline = (min(work_deadline, time.monotonic() + remaining(deadline) / 3)
                                 if captured_model else work_deadline)
                with stage_timing(timings, 'baseline_preflight'):
                    gate = self._score_reference(model, graph, official_artifacts, directory/'baseline-model',
                        deadline=gate_deadline, captured=captured_model, origin=origin,
                        prefix_certificate=prefix_certificate)
                report['baseline_preflight'] = gate
                baseline_ineligible = gate['known_unscorable']
                if baseline_ineligible or not gate.get('reference_available', not captured_model):
                    reason = gate.get('reason') or gate.get('reason_code') or 'Official TTGIR has no valid score'
                    return official_bundle(graph, sources, directory/'report.json', artifacts=official_artifacts,
                        existing_binary=captured_model, deadline=deadline, reason=reason,
                        status='fallback_baseline_unjudged' if baseline_ineligible else 'fallback_baseline_incomplete')
            check_deadline(work_deadline)
            collection, plans = self._collect(graph, sources, directory / 'candidates',
                work_deadline=work_deadline, deadline=deadline, staged=captured_model, report=report)
            check_deadline(deadline)
            baseline_plan=None
            if not captured_model:
                baseline_assignments=tuple((call.id,collection.originals[sources[call.id].id].plan.id) for call in graph.calls)
                baseline_plan=OperatorPlan(graph.id,baseline_assignments)
                if not plans or plans[0].id!=baseline_plan.id:raise ContractError('Mandatory complete B0 must be the first candidate')
            checks = {key: collection.report.get(key) is True for key in (
                'discovery_complete', 'policy_complete', 'enumeration_exhausted',
                'native_verification_complete', 'final_layout_verification_complete')}
            complete = all(checks.values())
            report['verification_completeness'] = checks
            report['candidate_pool']={'plans':[asdict(p)|{'id':p.id} for p in plans],
                'enumeration_exhausted':collection.report.get('enumeration_exhausted',False),'discovery_complete':collection.report.get('discovery_complete',False),
                'complete':complete,'truncated':not complete,'policy_complete':complete,
                'structure_admission':collection.report.get('structure_admission',{}),
                'operator_admission':collection.report.get('operator_admission',{}),'candidate_collection':str(collection.directory)}
            attribution = getattr(collection, 'operator_rule_attribution', None)
            if attribution is not None:
                for row in report['candidate_pool']['plans']:
                    row['rule_attribution'] = attribution(row['id'])
                report['candidate_pool']['rule_summary'] = collection.operator_rule_summary(p.id for p in plans)
            if baseline_plan is not None:report['candidate_pool']['baseline_plan_id']=baseline_plan.id
            # An incomplete pool is never advertised/used as an optimized full-pool selection.
            eligible=plans if complete else ([] if captured_model else [baseline_plan])
            referenced=tuple(dict.fromkeys(v for p in eligible for _,v in p.assignments))
            worker_timings={'dispatch':0,'compiler_prepare':0,'constructors':{},'cache_compute':{},'cache_lookup':0,'cache_publish':0}
            report['timings_worker_seconds'] = worker_timings
            compiled_variants = {}
            report['lowering'] = {'compiled_variants': compiled_variants}
            lowered={};failures={};keys={};t=time.monotonic();completed=0
            phase_tasks={};completed_variants=set()
            mandatory=set(v for _,v in baseline_plan.assignments) if baseline_plan is not None else set()
            official={sources[call.id].id:artifact for call in graph.calls
                if (artifact:=official_artifacts.get(call.id)) is not None}
            ttgir_first = self.compile_mode == 'cost-model'
            report['isa_materialization'] = {'policy': 'ttgir-first' if ttgir_first else 'exhaustive',
                'equivalence': ('exact-TTGIR-ABI-metadata-before-ISA' if ttgir_first else 'exact-ASM-ABI-metadata'),
                'materialized_for_selection': [], 'candidate_amdgcn_clang_calls': 0}
            def lower_one(key,method):
                check_deadline(deadline)
                try:
                    variant=collection.variants[key]
                    # Reuse the already compiled unchanged kernel in any plan
                    # that happens to reference it; do not create a B0 plan.
                    if captured_model and getattr(variant,'original_pipeline',False):
                        artifact=official.get(variant.source.id)
                        if artifact is not None:
                            return {'status':'accepted','artifact_directory':str(artifact.directory),'artifact_stage':'isa'}
                    result=getattr(collection,method)(variant.plan)
                    check_deadline(deadline)
                    return result
                except Exception as error:
                    check_deadline(deadline)
                    return {'status':'unfinished','execution_status':'timed_out' if isinstance(error,TimeoutError) else 'failed',
                            'error_type':type(error).__name__,'reason':str(error)}
            def ttgir_key(artifact):
                metadata = {k: v for k, v in artifact.metadata.items() if k not in
                            ('hash', 'layout_plan_id', 'layout_search_source_sha256')}
                digest = snapshot.digest if snapshot is not None else file_sha256
                return identity(('complete-ttgir.v1', digest(artifact.directory/'final.ttgir'),
                                 digest(artifact.directory/'kernel-abi.json'), metadata))

            def accept(key,result,phase):
                nonlocal completed
                check_deadline(deadline if phase.startswith('baseline-') or phase == 'selected-codegen' else work_deadline)
                if result['status']=='accepted':
                    stage=result.get('artifact_stage', 'ttgir' if phase.endswith('ttgir') else 'isa')
                    artifact=(snapshot.acquire(result['artifact_directory'],stage=stage) if snapshot is not None
                        else read_verified_variant(result['artifact_directory'],stage=stage,deadline=deadline))
                    lowered[key]=artifact
                    compiled_variants[key] = dict(artifact_id=artifact.id, directory=str(artifact.directory), stage=artifact.stage)
                    keys[key] = ttgir_key(artifact) if ttgir_first else executable_key(artifact)
                else:
                    failures[key]=result
                    if phase != 'selected-codegen':
                        lowered.pop(key,None);keys.pop(key,None)
                        compiled_variants.pop(key,None)
                    if key in mandatory:raise ContractError('Mandatory B0 lowering failed: '+str(result))
                worker_timings['dispatch']+=result.get('dispatch_elapsed_seconds',0)
                worker_timings['compiler_prepare']+=result.get('compiler_prepare_seconds',0)
                for constructor in result.get('compiler_constructors',[]):
                    for name,value in constructor.items():worker_timings['constructors'][name]=worker_timings['constructors'].get(name,0)+value
                for event in result.get('lowering_cache_events',[]):
                    name=event['stage']
                    if name == 'amdgcn' and not event.get('hit'):
                        report['isa_materialization']['candidate_amdgcn_clang_calls'] += 1
                    worker_timings['cache_compute'][name]=worker_timings['cache_compute'].get(name,0)+event.get('compute_seconds',0)
                    worker_timings['cache_lookup']+=event.get('lookup_seconds',0)
                    worker_timings['cache_publish']+=event.get('publish_seconds',0)
                completed+=1
                phase_tasks[phase]=phase_tasks.get(phase,0)+1;completed_variants.add(key)
                report['progress']={'phase':phase,'completed_tasks':phase_tasks[phase],
                    'total_completed_tasks':completed,'unique_completed_variants':len(completed_variants),
                    'total_variants':len(referenced)}
                progress(report['progress'])
            from concurrent.futures import ThreadPoolExecutor,as_completed
            def run_keys(values,method,phase,*,stage_deadline=work_deadline):
                with ThreadPoolExecutor(max_workers=self.lowering_jobs) as executor:
                    pending={executor.submit(lower_one,key,method):key for key in values}
                    try:
                        for future in as_completed(pending,timeout=remaining(stage_deadline)):
                            accept(pending[future],future.result(),phase)
                    except BaseException:
                        if hasattr(collection,'workers'):collection.workers.close()
                        for future in pending:future.cancel()
                        raise
            # Reuse an existing official executable. Otherwise prepare only TTGIR for AOT scoring.
            official_paths={sources[call.id].id:sources[call.id].ttir.parent/'official' for call in graph.calls}
            for key in referenced:
                if key in mandatory:
                    path=official_paths.get(collection.variants[key].source.id) if hasattr(collection.variants[key],'source') else None
                    if path is not None and (path/'manifest.json').is_file():
                        accept(key,{'status':'accepted','artifact_directory':str(path),'artifact_stage':'isa'},'baseline-official')
                    elif ttgir_first:accept(key,lower_one(key,'lower_ttgir_for_model'),'baseline-ttgir')
                    else:accept(key,lower_one(key,'lower_executable'),'baseline-isa')
            discretionary=[key for key in referenced if key not in mandatory]
            initial_method='lower_ttgir_for_model' if ttgir_first else 'lower_executable'
            if ttgir_first:
                for key in discretionary: accept(key,lower_one(key,initial_method),'ttgir')
            else: run_keys(discretionary,initial_method,'isa')
            timings['candidate_lowering']=time.monotonic()-t
            legal=[p for p in eligible if all(v in lowered for _,v in p.assignments)]
            def artifact_at(call,key):
                artifact=lowered[key]
                # An unmodified specialization can occur more than once. Use
                # that occurrence's original JIT launcher for every such slot.
                original=official.get(sources[call].id)
                if captured_model and original is not None and artifact.directory==original.directory:
                    return official_artifacts[call]
                return artifact
            signatures={};aliases={};candidates={};plan_by_id={p.id:p for p in legal}
            for plan in legal:
                check_deadline(deadline)
                signature=identity((graph.id,tuple((c,keys[v]) for c,v in plan.assignments)))
                if signature in signatures:aliases[plan.id]=signatures[signature]
                else:
                    signatures[signature]=plan.id;candidates[plan.id]={c:artifact_at(c,v) for c,v in plan.assignments}
            report['lowering'].update({'unique_referenced_variants':len(referenced),
                'failures':failures,'rejected_complete_plans':[{'plan':p.id,'invalid_variants':[v for _,v in p.assignments if v not in lowered]} for p in eligible if p.id not in plan_by_id],
                'executable_aliases':aliases,'model_candidate_count':len(candidates),
                'complete_plan_stages':{p.id:{'pooled':True,'lowered':p.id in plan_by_id,'model_representative':aliases.get(p.id,p.id) if p.id in plan_by_id else None,'model_evaluated':False} for p in plans}})
            def ensure_isa(values):
                pending=[key for key in values if key in lowered and lowered[key].stage!='isa' and key not in failures]
                if pending:
                    with stage_timing(timings, 'selected_codegen'):
                        run_keys(pending, 'lower_executable', 'selected-codegen', stage_deadline=deadline)
                if any(key not in lowered or lowered[key].stage!='isa' for key in values):
                    raise ContractError('Selected ISA unavailable within its compilation budget')
                return pending
            if captured_model:
                # An official-only pool has no different executable to try.
                reference_signature = tuple(ttgir_key(official_artifacts[call.id]) for call in graph.calls)
                distinct = any(tuple(keys[v] for _, v in plan_by_id[cid].assignments) != reference_signature
                               for cid in candidates)
            if captured_model and any(row.get('status') == 'unfinished' for row in failures.values()):
                complete = False
                report['candidate_pool'].update(complete=False, truncated=True)
            request=None
            prediction=None;t=time.monotonic()
            if self.compile_mode == 'cost-model' and complete and (distinct if captured_model else len(candidates) > 1) and not baseline_ineligible:
                try:
                    check_deadline(work_deadline)
                    bounded=getattr(model,'predict_bounded',None)
                    if not callable(bounded):raise ContractError('Search models must support predict_bounded with the shared deadline')
                    with stage_timing(timings, 'model_export'):
                        request=model.export_request(graph,candidates,directory/'model',prefix_certificate=prefix_certificate,origin=origin,deadline=work_deadline)
                    report['progress']={'phase':'model','candidate_count':len(candidates)};progress(report['progress'])
                    with stage_timing(timings, 'model_service'):
                        prediction=bounded(request,deadline=work_deadline,progress=directory/'model/progress.json')
                    if not captured_model:check_deadline(deadline)
                    _write_json(directory/'prediction.json',prediction)
                except Exception as error:
                    check_deadline(deadline)
                    diagnostics.append({'stage':'model','error_type':type(error).__name__,'reason':str(error)});prediction=None
            timings['model_export_initialization_selection']=time.monotonic()-t
            if not captured_model:check_deadline(deadline)
            if self.compile_mode == 'all-candidates':
                # This mode is deliberately model-free: every complete plan is
                # compiled to ISA and finalized below so callers can benchmark
                # each plan independently.  The baseline remains the
                # compatibility/default invocation in PreparedOperator.
                if not complete:
                    choice=Choice(baseline_plan.id,'fallback_incomplete',
                        'Candidate discovery/enumeration incomplete; exhaustive output is unavailable')
                elif len(legal) != len(eligible):
                    choice=Choice(baseline_plan.id,'fallback_exhaustive_incomplete',
                        'At least one complete candidate failed ISA lowering')
                else:
                    choice=Choice(baseline_plan.id,'all_candidates',
                        'All complete candidate plans were lowered independently')
            elif captured_model:
                try:
                    choice=select_prediction(tuple(candidates),prediction)
                except ContractError as error:
                    diagnostics.append({'stage':'model-result','error_type':type(error).__name__,'reason':str(error)})
                    choice=select_prediction(tuple(candidates),None)
                if prediction is not None and choice.status == 'selected':
                    scores = prediction.get('candidate_scores', {})
                    domain = report['baseline_preflight']['comparability_key']
                    judged = [cid for cid, disposition in prediction.get('candidate_dispositions', {}).items()
                              if disposition.get('status') == 'scored']
                    if any(scores.get(cid, {}).get('comparability_key') != domain for cid in judged):
                        choice = Choice(None, 'fallback_domain', 'A judged candidate lacks the official score domain')
                    elif (prediction.get('execution_status') == 'incomplete' or
                          any(row.get('execution_status') not in (None, 'completed') for row in scores.values())):
                        choice = Choice(None, 'fallback_incomplete', 'Candidate scoring did not complete')
                elif prediction and prediction.get('selected_candidate') is None:
                    domains = {row.get('comparability_key') for row in prediction.get('candidate_scores', {}).values()
                               if row.get('status') == 'scored'}
                    if domains - {report['baseline_preflight']['comparability_key']}:
                        choice = Choice(None, 'fallback_domain', 'Model pool has incompatible score domains')
                if complete and not distinct:
                    choice = Choice(None, 'fallback_insufficient', 'No final TTGIR differs from the official mapping')
                if not complete:
                    choice=Choice(None,'fallback_incomplete','Candidate discovery/enumeration incomplete')
                # This record is committed before winner ISA/linking or any GPU
                # trial. The deployed choice may be main even if the model won.
                model_selection=asdict(choice)
                if choice.status=='selected':
                    score=prediction.get('selected_score') if prediction.get('output_mode')=='fast' else \
                        prediction.get('candidate_scores',{}).get(choice.plan_id)
                    model_selection.update(score=score,layouts={call:{
                        'kernel_plan_id':variant,'layout_record':str(collection.directory/'plans'/(variant+'.json')),
                        'ttgir':str(artifact_at(call,variant).directory/'final.ttgir')}
                        for call,variant in plan_by_id[choice.plan_id].assignments})
                report['model_selection']=model_selection
                report['model_selected_nonbaseline']=choice.status=='selected' and any(
                    a.directory != official_artifacts[c].directory for c,a in candidates[choice.plan_id].items())
            else:
                try:
                    choice=select_prediction(tuple(candidates),prediction,baseline=baseline_plan.id)
                except ContractError as error:
                    diagnostics.append({'stage':'model-result','error_type':type(error).__name__,'reason':str(error)})
                    prediction=None
                    choice=select_prediction(tuple(candidates),None,baseline=baseline_plan.id)
                if not complete:choice=Choice(baseline_plan.id,'fallback_incomplete','Candidate discovery/enumeration incomplete')
                if baseline_ineligible:
                    choice=Choice(baseline_plan.id,'fallback_baseline_unjudged',
                        'Official baseline is independently unscorable by TTGIR')
                if choice.status=='selected' and baseline_plan.id in prediction.get('unjudged_layouts',{}):
                    choice=Choice(baseline_plan.id,'fallback_baseline_unjudged',
                        'Official baseline has no valid TTGIR score',choice.unjudged_layouts)
            for pid,stage in report['lowering']['complete_plan_stages'].items():
                cid=aliases.get(pid,pid)
                disposition=(prediction or {}).get('candidate_dispositions',{}).get(cid,{})
                stage['model_evaluated']=disposition.get('status')=='scored'
                stage['model_disposition']=disposition
            def retain_main(status,reason):
                report['elapsed_seconds']=time.monotonic()-start
                bundle=official_bundle(graph,sources,directory/'report.json',status=status,reason=reason,
                    artifacts=official_artifacts,existing_binary=True)
                if bundle is None:raise ContractError('Missing ordinary JIT product for fallback')
                progress({'phase':'committed'},final=True)
                return bundle

            if captured_model and choice.status!='selected':return retain_main(choice.status,choice.reason)
            check_deadline(deadline)
            selected_plan=plan_by_id[choice.plan_id]
            begin_finalization = getattr(collection, 'begin_finalization', None)
            if begin_finalization is not None:
                begin_finalization(deadline)
            if snapshot is not None:
                snapshot.deadline = deadline
            try:
                if choice.status == 'selected' and isinstance(request, dict) and request.get('schema') == 'ttgir-request.v1':
                    report['scored_ttgir_sha256'] = verify_scored_files(
                        request, choice.plan_id, graph, candidates[choice.plan_id])
                report['isa_materialization']['materialized_for_selection'] = ensure_isa(
                    tuple(dict.fromkeys(v for _, v in selected_plan.assignments)))
                for call, key in selected_plan.assignments:
                    digest = report.get('scored_ttgir_sha256', {}).get(call)
                    if digest and file_sha256(artifact_at(call, key).directory / 'final.ttgir') != digest:
                        raise ContractError('Winning ISA continuation used different TTGIR bytes')
            except Exception as error:
                check_deadline(deadline)
                diagnostics.append({'stage':'selected-isa','error_type':type(error).__name__,'reason':str(error)})
                if captured_model:return retain_main('fallback_preflight','Winner ISA unavailable: '+str(error))
                choice=Choice(baseline_plan.id,'fallback_preflight','Winner ISA unavailable before execution');selected_plan=plan_by_id[baseline_plan.id]
                ensure_isa(tuple(dict.fromkeys(v for _, v in selected_plan.assignments)))
            selected={call:artifact_at(call,v) for call,v in selected_plan.assignments};binaries={};t=time.monotonic()
            candidate_artifacts={p.id:{call:artifact_at(call,v) for call,v in p.assignments} for p in legal}
            candidate_binaries={}
            binary_failures={}
            if finalize:
                # Do not launch multiple clangs at once; a single lazy worker
                # uses the search deadline and stays alive across unique binaries.
                with CandidateWorkers(deadline, directory / 'binary-finalization', worker_count=1) as workers:
                    if self.compile_mode == 'all-candidates':
                        targets=(a for mapping in candidate_artifacts.values() for a in mapping.values())
                    else:
                        targets=selected.values()

                    def finalize_binaries(artifacts):
                        for a in {a.id: a for a in artifacts}.values():
                            check_deadline(deadline)
                            try:
                                yield a.id, finalize_selected_binary(a.directory, deadline=deadline, workers=workers)
                            except Exception as error:
                                check_deadline(deadline)
                                if self.compile_mode != 'all-candidates':
                                    raise
                                binary_failures[a.id] = {'directory': str(a.directory),
                                    'error_type': type(error).__name__, 'reason': str(error)}

                    try:
                        binaries = dict(finalize_binaries(targets))
                    except Exception as error:
                        check_deadline(deadline)
                        diagnostics.append({'stage':'selected-binary-preflight',
                            'error_type':type(error).__name__,'reason':str(error)})
                        if captured_model:return retain_main('fallback_preflight','Winner binary unavailable: '+str(error))
                        choice=Choice(baseline_plan.id,'fallback_preflight','Winner binary finalization failed before execution')
                        ensure_isa(tuple(dict.fromkeys(v for _, v in baseline_plan.assignments)))
                        selected={call:artifact_at(call,v) for call,v in baseline_plan.assignments}
                        binaries = dict(finalize_binaries(selected.values()))
            if self.compile_mode == 'all-candidates' and finalize:
                candidate_binaries={pid:{call:binaries[a.id] for call,a in mapping.items()}
                    for pid,mapping in candidate_artifacts.items() if all(a.id in binaries for a in mapping.values())}
                if any(a.id not in binaries for a in selected.values()):
                    selected={}
                    choice=Choice(None,'fallback_exhaustive_incomplete','The ordinary plan failed binary finalization')
                report['lowering']['binary_failures'] = binary_failures
                report['lowering']['rejected_binary_plans'] = {
                    pid: {call: binary_failures[a.id] for call,a in mapping.items() if a.id in binary_failures}
                    for pid,mapping in candidate_artifacts.items() if pid not in candidate_binaries}
            timings['selected_binary_finalization']=time.monotonic()-t
            for pid,stage in report['lowering']['complete_plan_stages'].items():
                stage['isa_materialized']=pid in plan_by_id and all(v in lowered and lowered[v].stage=='isa' for _,v in plan_by_id[pid].assignments)
                if pid in plan_by_id and any(v not in lowered for _,v in plan_by_id[pid].assignments):
                    stage['lowered']=False;stage['model_evaluated']=False
            report['lowering']['rejected_complete_plans']=[{'plan':p.id,'invalid_variants':[v for _,v in p.assignments if v not in lowered]} for p in eligible if any(v not in lowered for _,v in p.assignments)]
            report['lowering']['candidate_artifacts']={pid:{call:str(a.directory) for call,a in mapping.items()}
                for pid,mapping in candidate_artifacts.items()}
            report['lowering']['candidate_binaries']={pid:{call:str(path) for call,path in mapping.items()}
                for pid,mapping in candidate_binaries.items()}
            report['lowering']['all_candidates_lowered']=self.compile_mode == 'all-candidates' and len(legal) == len(eligible)
            report['lowering']['all_candidates_finalized']=self.compile_mode == 'all-candidates' and \
                len(candidate_binaries) == len(legal)
            check_deadline(deadline)
            report.update(elapsed_seconds=time.monotonic()-start,
                model_selected_nonbaseline=(report['model_selected_nonbaseline'] if captured_model else
                    choice.status=='selected' and choice.plan_id!=baseline_plan.id),
                progress={**report.get('progress',{}),'phase':'committed'})
            progress(report['progress'],final=True)
            check_deadline(deadline)
            return WinnerBundle(graph.id,choice,selected,directory/'report.json',binaries,
                candidate_artifacts,candidate_binaries)
        except Exception as error:
            # Original JIT has already run successfully. Search cancellation or
            # unsupported optimization must not make that operator unusable.
            if 'lowering' in report and 'candidate_lowering' not in timings:
                timings['candidate_lowering_interrupted'] = time.monotonic() - t
            if time.monotonic()<deadline or (captured_model and official_artifacts):
                report['optimization_error']={'type':type(error).__name__,'reason':str(error)}
                report['elapsed_seconds']=time.monotonic()-start
                fallback=official_bundle(graph,sources,directory/'report.json',
                    status='fallback_search',reason='Official JIT retained: '+str(error),
                    deadline=None if captured_model else deadline,
                    artifacts=official_artifacts or None,existing_binary=captured_model)
                if fallback is not None:return fallback
            report.update(status='failed',error_type=type(error).__name__,reason=str(error),elapsed_seconds=time.monotonic()-start)
            progress({'phase':'failed','reason':str(error)},final=True)
            raise
        finally:
            close = getattr(collection, 'close', None)
            if close is not None:
                close()

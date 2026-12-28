#!/usr/bin/env python3
"""Persistent CPU scoring service; unchanged source selection, exact stage DAG.

A Linux forked pool shares read-only warm calibration pages and survives later
requests. Request caches and stage stores are isolated; the caller may cancel
the entire process group. No candidate GPU execution or timing-based pruning.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import copy
import importlib.util
import json
import multiprocessing
import os
from pathlib import Path
import signal
import socket
import sys
import time

_predictor=None
_request_path=None
_request_token=None
_analysis_session=None
_device_calendar=None
_score_seeds={}
_previous_serial_pool={}

def completed_score(row):
    """An interrupted execution cannot publish a provisional finite price."""
    if row.get('execution_status') in ('failed', 'timed_out'):
        return dict(row, status='unscorable', score=None)
    return row

def load_package(root):
    name='_hcu_ttgir_model_task'
    if name not in sys.modules:
        spec=importlib.util.spec_from_file_location(name,Path(root)/'__init__.py',submodule_search_locations=[str(root)])
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return sys.modules[name]


def initialize_scorer(root):
    global _predictor, _request_path, _request_token, _analysis_session, _device_calendar
    # Forked scorers own their analysis alarms, not the coordinator's signal
    # handler (which terminates the whole pool). Never inherit that closure.
    signal.setitimer(signal.ITIMER_REAL,0)
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    signal.signal(signal.SIGTERM,signal.SIG_DFL)
    load_package(root)
    from _hcu_ttgir_model_task.resources import create_predictor
    # Fork children inherit the warm, unpatched Predictor. Spawn is portable.
    if _predictor is None:
        _predictor=create_predictor()
        # The standalone CPU model has no Triton dependency. Supply the
        # compiled event engine when this service belongs to an HCU build.
        try:
            from triton._C.libtriton import hcu
        except ImportError:
            _device_calendar = None
        else:
            _device_calendar = getattr(getattr(hcu, 'layout', None), 'LocalCalendar', None)
    _request_path=None
    _request_token=None
    _analysis_session=None


def read_request(path, expected):
    from _hcu_ttgir_model_task.stage_cache import read_stable, sha
    data = read_stable(path)
    digest = sha(data)
    if expected is not None and digest != expected:
        raise ValueError('Model request changed between coordinator and scorer')
    return json.loads(data), digest


def load_request(task):
    global _request_path, _request_token, _request, _candidates, _request_hash, _evidence_root, _analysis_session
    token=task.get('request_token')
    if _request_path==task['request'] and _request_token==token:return
    from cost_model_ttgir.inputs import validated_contract
    from cost_model_ttgir.storage import identity
    from cost_model_ttgir.shared_stages import SharedStageStore
    from cost_model_ttgir.execution import RequestAnalysisSession
    if _analysis_session is not None:
        _analysis_session.clear()
    _analysis_session=RequestAnalysisSession(device_calendar=_device_calendar)
    _request_path = _request_token = None
    _request, _ = read_request(task['request'], task.get('request_digest'))
    contract = validated_contract(_request)
    _candidates={c['id']:c for c in _request['candidates']}
    _predictor._prepare_request(_request, contract)
    _request_hash = identity(_request) if task.get('output_mode') != 'fast' else None
    _evidence_root=Path(task['evidence'])
    memo = _predictor.stage_score_memo
    memo.clear();memo.shared_store=SharedStageStore(task['stage_cache'])
    _predictor.candidate_score_cache.clear()
    # Keep calibration resident; request-bound parsed programs/geometry do not
    # accumulate over the lifetime of a compiler serving many different graphs.
    _predictor._reset_score_model({})
    _request_path=task['request']
    _request_token=token


def score_one(candidate_id, task):
    from _hcu_ttgir_model_task.budget import check_deadline, remaining
    from _hcu_ttgir_model_task.score_evidence import save_score, PAYLOAD_FIELDS
    from cost_model_ttgir.budget import analysis_budget, AnalysisTimeout
    from cost_model_ttgir.configuration import candidate_timeout
    from cost_model_ttgir.execution import execution_scope

    check_deadline(task['deadline'])
    load_request(task)
    limit = remaining(task['deadline'])
    try:
        with analysis_budget(candidate_timeout(_predictor.config, limit)), \
                execution_scope(task['output_mode'], session=_analysis_session, selection_only=True):
            row = _predictor.score_ttgir(_request, _candidates[candidate_id], cache_result=False, remaining=limit)
    except AnalysisTimeout as error:
        row = {'status': 'unscorable', 'score': None, 'execution_status': 'timed_out',
               'reason_code': 'execution_timeout', 'reason': str(error), 'analysis_invoked': True}
        _predictor._reset_score_model(row)
    row = completed_score(row)
    check_deadline(task['deadline'])
    row['request_analysis_cache_entries'] = _analysis_session.sizes()
    if row.get('execution_status') in ('timed_out', 'failed'):
        _analysis_session.clear()
    if task['output_mode'] == 'fast':
        return {key: value for key, value in row.items() if key not in PAYLOAD_FIELDS}
    memo = _predictor.stage_score_memo
    keys = [memo.evidence_handles.get(id(stage), (None, None))[1] for stage in row.get('stages', [])]
    try:
        return save_score(_evidence_root, candidate_id=candidate_id, request_hash=_request_hash,
                          code_hash=_predictor.code_hash, config_hash=_predictor.config_hash, row=row,
                          stage_keys=keys if row.get('stages') else None)
    finally:
        memo.evidence_handles.clear()


def score_in_batches(candidates, score_group, size, on_batch):
    """Schedule bounded groups while preserving one comparison and refinement domain."""
    rows = {}
    for offset in range(0, len(candidates), size):
        group = candidates[offset:offset + size]
        ids = [candidate['id'] for candidate in group]
        scores = score_group(group)
        if scores.keys() != set(ids) or rows.keys() & scores.keys() or len(scores) != len(ids):
            raise ValueError('A scoring batch must cover its own candidates exactly once')
        rows.update((cid, scores[cid]) for cid in ids)
        finished = sum(row.get('execution_status') == 'completed' for row in scores.values())
        on_batch(dict(offset=offset, count=len(group), completed=finished,
                      remaining=len(candidates) - len(rows)))
    return rows


def run_request(a, executor):
    """Score one immutable TTGIR request with bounded CPU concurrency."""
    global _previous_serial_pool
    from _hcu_ttgir_model_task.budget import check_deadline, remaining
    from _hcu_ttgir_model_task.search import _write_json
    from _hcu_ttgir_model_task.recording import ProgressWriter
    from _hcu_ttgir_model_task.model_adapter import comparison_scope, prepared_ttgir_payloads
    from _hcu_ttgir_model_task.operator_trials import SCORE_BATCH_SIZE, DOMAIN_SIZE
    from cost_model_ttgir.execution import execution_scope, fast_prediction
    from cost_model_ttgir.storage import identity
    check_deadline(a.deadline)
    start = time.monotonic(); counts = {}; completed = {}; active = set()
    request, request_digest = read_request(a.request, a.request_digest)
    predictor = copy.copy(_predictor)
    stage_root = a.output.with_name(a.output.name+'.stages')
    # Leave time to classify completed rows and serialize a normal prediction.
    score_deadline = a.deadline-min(2., max(0., a.deadline-start)/10)
    task = {'request':str(a.request.resolve()), 'request_digest': request_digest,
            'evidence':str(a.output.with_name(a.output.name+'.evidence').resolve()),
            'stage_cache':str(stage_root.resolve()), 'output_mode':a.output_mode,
            'request_token':(os.getpid(),time.monotonic_ns()), 'deadline':score_deadline}
    payloads = prepared_ttgir_payloads(request, deadline=a.deadline)
    # At most one adjacent extension of an immutable serial pool. Keep
    # pre-refinement scores, never an earlier comparison or a winner. A
    # restart or interleaved request simply re-prices the entire superset.
    ids = tuple(row['id'] for row in request['candidates'])
    serial = (a.output_mode == 'fast' and 1 < len(ids) <= DOMAIN_SIZE
              and request.get('comparison_kind') == 'complete_compiler_operator_plan'
              and len(request['candidates'][0]['ttgir'].get('kernels', ())) > 1)
    previous, _previous_serial_pool = _previous_serial_pool, {}
    prior = previous.get(ids[:-1], {}) if serial else {}
    retained = {}

    def seed_key(candidate):
        payload = payloads[candidate['id']]
        return identity((payload, request['instance'], predictor.code_hash, predictor.config_hash)), payload

    write_progress=ProgressWriter(a.progress)
    def progress(event, *, final=False):
        key=event['event']; counts[key]=counts.get(key,0)+1
        write_progress({'elapsed_seconds':time.monotonic()-start,'workers':a.jobs,'pid':os.getpid(),
            'scorer_pids':[p.pid for p in list((getattr(executor,'_processes',None) or {}).values())],
            'counts':counts,'last':event},final=final)
    def unavailable(error, status='timed_out'):
        return {'status':'unscorable','score':None,'execution_status':status,
                'reason_code':'execution_timeout' if status=='timed_out' else 'execution_failure',
                'reason':str(error),'analysis_invoked':False}
    def score_group(candidates):
        rows={}; pending={}; keys={}
        def collect(done):
            for future in done:
                cid=pending.pop(future)
                active.discard(future)
                try: row=completed_score(future.result())
                except Exception as error: row=unavailable(error,'failed')
                rows[cid]=row; completed[cid]=row
                if a.output_mode == 'fast' and row.get('execution_status')=='completed' and len(request['candidates'])==1:
                    # Only retain the independent B0 results; bounded and request-verified.
                    _score_seeds[keys[cid]]=row
                    while len(_score_seeds)>4: _score_seeds.pop(next(iter(_score_seeds)))
                progress({'event':'score_completed','candidate_id':cid,
                          'status':row['status'],'execution_status':row.get('execution_status'),
                          'reason_code':row.get('reason_code')})
        requested=candidates; candidates=[]
        for candidate in requested:
            cid=candidate['id'];key,knowledge=seed_key(candidate)
            keys[cid] = key
            cached=_score_seeds.get(key)
            source='baseline-preflight'
            if cached is None and prior:
                cached=prior.get((cid,candidate['layout_identity'],key))
                source='serial-pool'
            if cached is not None and a.output_mode=='fast':
                from _hcu_ttgir_model_task.compiler import file_sha256
                declared = knowledge['contract']
                if all(file_sha256(path)==digest for path,digest in declared.items()):
                    rows[cid]=dict(cached,cache_hit=True,analysis_invoked=False,analysis_source=source)
                    completed[cid]=rows[cid]
                    continue
            candidates.append(candidate)
        for offset in range(0, len(candidates), a.jobs):
            if time.monotonic() >= score_deadline:
                break
            for candidate in candidates[offset:offset + a.jobs]:
                cid = candidate['id']
                future = executor.submit(score_one, cid, task)
                pending[future] = cid
                active.add(future)
                progress({'event': 'score_submitted', 'candidate_id': cid})
            collect([future for future in pending if future.done()])
            # Bound queued work independently of the candidate count.
            while len(pending)>=2*a.jobs and time.monotonic()<score_deadline:
                done,_=wait(pending,timeout=max(0,score_deadline-time.monotonic()),return_when=FIRST_COMPLETED)
                if not done: break
                collect(done)
        while pending and time.monotonic()<score_deadline:
            done,_=wait(pending,timeout=max(0,score_deadline-time.monotonic()),return_when=FIRST_COMPLETED)
            if not done: break
            collect(done)
        collect([future for future in pending if future.done()])
        for future,cid in pending.items(): future.cancel()
        for candidate in requested:
            rows.setdefault(candidate['id'],unavailable('Search score budget exhausted'))
            if serial and not prior:
                cid = candidate['id']
                if rows[cid].get('execution_status') == 'completed':
                    retained[cid, candidate['layout_identity'], keys[cid]] = copy.deepcopy(rows[cid])
        return rows

    batches = []
    def record_batch(batch):
        batches.append(batch)
        if len(request['candidates']) > SCORE_BATCH_SIZE:
            progress(dict(event='score_batch', **batch), final=True)

    def score_batch(candidates):
        return score_in_batches(candidates, score_group, SCORE_BATCH_SIZE, record_batch)

    stage_root.mkdir(mode=0o700, exist_ok=False)
    try:
        with execution_scope(a.output_mode, selection_only=True):
            result=predictor._predict(request,score_batch=score_batch)
        selected=result.get('selected_candidate')
        if (selected and result.get('winner_scope') == 'full_pool_model_evidence'
                and len(retained) == len(ids) and len(ids) < DOMAIN_SIZE):
            _previous_serial_pool[ids] = retained
        if a.output_mode=='fast': result=fast_prediction(result)
        if selected is not None:
            result['selected_layout_identity']=next(c['layout_identity'] for c in request['candidates'] if c['id']==selected)
        result['compiler_operator_scope']=request.get('comparison_kind')=='complete_compiler_operator_plan'
        result['inter_kernel_state_model'] = comparison_scope(result)
        result['compiler_scoring_adapter']={'version':'ttgir-batches.v1','workers':a.jobs,
            'batches':batches,
            'source_selection_unchanged':True,'completed_scores':len(completed),'output_mode':a.output_mode,
            'service_pid':os.getpid(),
            'unfinished_scores':sum(not f.done() for f in active),
            'budget_exhausted':time.monotonic()>=score_deadline}
        progress({'event':'complete','selected_candidate':selected},final=True)
        check_deadline(a.deadline); _write_json(a.output,result,deadline=a.deadline)
        return {'selected_candidate':selected,'candidate_count':result['candidate_count'],
                'score_requests':result['analysis_counts']['score_requests'],'scoring_workers':a.jobs,'worker_seconds':time.monotonic()-start}
    except BaseException as error:
        progress({'event':'failed','reason':str(error)},final=True)
        _write_json(a.output.with_name(a.output.name+'.failure.json'),{
            'error_type':type(error).__name__,'reason':str(error),
            'scorers':{str(p.pid):p.exitcode for p in list((getattr(executor,'_processes',None) or {}).values())},
            'completed_scores':len(completed),'elapsed_seconds':time.monotonic()-start})
        raise
    finally:
        if not any(not f.done() for f in active):
            import shutil
            shutil.rmtree(stage_root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    for key in ('request','output','progress'):parser.add_argument('--'+key,type=Path)
    # The entry point is a script. Resolve capacity through the same package
    # loader as the predictor instead of importing the compiler front end.
    parser.add_argument('--jobs',type=int,default=8)
    parser.add_argument('--output-mode',choices=('fast','evidence'),default='evidence')
    parser.add_argument('--deadline',type=float)
    parser.add_argument('--server-fd',type=int)
    parser.add_argument('--request-digest')
    a=parser.parse_args();load_package(a.root)
    from _hcu_ttgir_model_task.parallelism import MAX_SCORING_JOBS
    if not 1 <= a.jobs <= MAX_SCORING_JOBS:
        parser.error(f'--jobs must be between 1 and {MAX_SCORING_JOBS}')
    initialize_scorer(a.root)
    import threading
    fork_safe='fork' in multiprocessing.get_all_start_methods() and threading.active_count()==1
    context=multiprocessing.get_context('fork' if fork_safe else 'spawn')
    executor=ProcessPoolExecutor(max_workers=a.jobs,mp_context=context,initializer=initialize_scorer,
        initargs=(str(a.root),))
    def terminate(signum,frame):
        for process in list((getattr(executor,'_processes',None) or {}).values()):
            try:process.terminate()
            except (OSError,ValueError):pass
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,terminate)
    try:
        if a.server_fd is None:
            if any(getattr(a,k) is None for k in ('request','output','progress','deadline')):parser.error('request/output/progress/deadline required')
            print(json.dumps(run_request(a,executor)),flush=True)
        else:
            from _hcu_ttgir_model_task.model_transport import receive_frame, send_frame
            with socket.socket(fileno=a.server_fd) as control:
                while True:
                    try:command=receive_frame(control)
                    except EOFError:break
                    if command.get('command')=='shutdown':
                        break
                    try:
                        if set(command)!={'command','request','request_digest','output','progress','output_mode','nonce','deadline'} or command['command']!='predict':
                            raise ValueError('Invalid model service command')
                        task=argparse.Namespace(**vars(a))
                        if command['output_mode'] not in ('fast','evidence'):raise ValueError('Invalid output mode')
                        task.output_mode=command['output_mode']
                        task.request_digest=command['request_digest']
                        task.deadline=command['deadline']
                        for key in ('request','output','progress'):setattr(task,key,Path(command[key]))
                        stats=run_request(task,executor)
                        send_frame(control,{'ok':True,'nonce':command['nonce'],'stats':stats},deadline=task.deadline)
                    except BaseException as error:
                        try:send_frame(control,{'ok':False,'nonce':command.get('nonce'),'error_type':type(error).__name__,'reason':str(error)})
                        finally:raise
    finally:
        executor.shutdown(wait=True,cancel_futures=True)

if __name__=='__main__':main()

"""Isolated native compiler for model-free candidate collections."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import resource
import time
from collections import OrderedDict
from contextlib import contextmanager
from .compiler import KernelCompiler, _file_identity
from .contracts import ContractError, identity
from .domains import _typed_plan
from .native import baseline_materialization
from .recording import write_record, ProgressWriter
from .budget import check_deadline


def make_compiler(request, *, original=False, prefix=None):
    source = {'source_stage': request['source_stage']} if request.get('source_stage', 'ttir') != 'ttir' else {}
    return KernelCompiler(request['source'], request['options'], candidate_mode=not original,
                          candidate_cap=1 if original else 0, original_pipeline=original,
                          late_pipeline=request.get('late_pipeline', False) and not original,
                          structural_mode='identity' if original else request.get('structural_mode', 'identity'),
                          heuristic_facts=not original and not request.get('catalog_seeds', False), prefix=prefix, **source)


def run(request, *, compiler_factory=None, continuation_session=None):
    if request.get('schema') != 'hcu-candidate-worker.v1':
        raise ContractError('Unknown candidate worker protocol')
    deadline=request.get('deadline')
    if deadline is not None:check_deadline(deadline)
    if request['phase']=='continue-isa':
        from .compiler import continue_variant_isa
        def continued(phase,status,times):
            if request.get('progress_path'):
                write_record(request['progress_path'],{'phase':phase,'status':status,'completed_phases':times})
        begin=time.monotonic()
        artifact=continue_variant_isa(request['artifact_directory'],request['artifact_root'],
                                      progress=continued,session=continuation_session)
        if deadline is not None:check_deadline(deadline)
        manifest=json.loads((artifact.directory/'manifest.json').read_text())
        return {'schema':'hcu-candidate-worker.v1','status':'accepted',
                'artifact_directory':str(artifact.directory),'artifact_id':artifact.id,'artifact_stage':artifact.stage,
                'lowering_cache_events':[] if artifact.cache_hit else manifest.get('cache_events',[]),
                'worker_phases':{'continue-isa':{'seconds':time.monotonic()-begin}},
                'gpu_execution':False,'model_called':False}
    if request['phase']=='finalize-binary':
        from .artifacts import finalize_selected_binary
        binary=finalize_selected_binary(request['artifact_directory'])
        if deadline is not None:check_deadline(deadline)
        return {'schema':'hcu-candidate-worker.v1','binary':str(binary),'gpu_execution':False,'model_called':False}
    if _file_identity(request['source']) != request['source_sha256']:
        raise ContractError('TTIR changed before candidate compilation')
    phase = request['phase']
    begin = time.monotonic()
    stages = {}
    memo = None
    write_progress = ProgressWriter(request.get('progress_path'))
    def progress(name, status, **details):
        record = {'phase': name, 'status': status, 'elapsed_seconds': time.monotonic() - begin,
                  'completed_phases': stages}
        record.update(details)
        if memo is not None:
            record['inference'] = {'native_calls': memo.native_calls, 'cache_hits': memo.cache_hits,
                                   'certified_aliases': memo.certified_aliases}
        write_progress(record,final=status in ('complete','failed','timed_out'))

    @contextmanager
    def checkpoint(name):
        if deadline is not None:check_deadline(deadline)
        progress(name, 'running')
        started = time.monotonic()
        try:
            yield
        except BaseException:
            progress(name, 'failed')
            raise
        else:
            if deadline is not None:check_deadline(deadline)
            stages[name] = {'seconds': time.monotonic() - started}
            progress(name, 'complete')

    factory = compiler_factory or make_compiler
    with checkpoint('prepare'):
        compiler = factory(request, original=request.get('original_pipeline', False))
    result = {'schema': 'hcu-candidate-worker.v1', 'gpu_execution': False, 'model_called': False,
              'compiler_prepare_seconds': time.monotonic() - begin}
    from .discovery_records import shared_snapshot_key
    key = shared_snapshot_key(compiler, request) if phase == 'discover' else None
    if key and request.get('shared_snapshot_key') == key:
        result.update(reuse_shared_closure=True, compilation_identity=compiler.compilation_identity,
                      shared_snapshot_key=key)
    elif phase == 'discover':
        if key:
            result['shared_snapshot_key'] = key
        from .candidate_discovery import discover_closure
        from .heuristics import HEURISTIC_RULES
        # Source admission prunes seed lists. Keep the resident session's
        # catalog immutable across policy ablations and prefix reuse.
        from copy import deepcopy
        catalog = deepcopy(compiler.seed_catalog() if request.get('catalog_seeds') and hasattr(compiler, 'seed_catalog')
                           else compiler.catalog)
        catalog['candidate_stage'] = dict(source=request['source_sha256'],
            snapshot='late' if request.get('late_pipeline', False) else 'early',
            topology=request['options'].get('num_warps', catalog.get('num_warps', 0)),
            representation=request.get('structural_mode', 'identity'))
        catalog['heuristic_original_topology'] = request.get('original_num_warps')
        catalog['heuristic_dedicated_matrix'] = request.get('dedicated_matrix', False)
        closure, memo, heuristic_report = discover_closure(
            catalog, compiler.infer, request['request_cap'], rules=request.get('heuristic_rules', HEURISTIC_RULES),
            guide=getattr(compiler, 'guide', None),
            wave_requests=request.get('wave_requests', ()), checkpoint=checkpoint, deadline=deadline)
        with checkpoint('index-relations'):
            relations = list(closure.local_configurations)
            relation_ids = {memo.relation_key(value): index for index, value in enumerate(relations)}
        result.update(catalog=catalog, sparse_verification=isinstance(compiler, KernelCompiler),
            compilation_identity=compiler.compilation_identity,
            materialization_verification_supported=getattr(compiler, 'native_materialization_supported', False),
            candidate_normalization_supported=getattr(compiler, 'candidate_normalization_supported', False),
            observable_state_proof=getattr(compiler, 'observable_state_proof', None),
            structural_modes=list(getattr(compiler, 'structural_modes', ())),
            structural_analysis=getattr(compiler, 'structural_analysis', None),
            structural_analysis_error=getattr(compiler, 'structural_analysis_error', None),
            heuristics=heuristic_report,
            inference_rejections=list(memo.errors.items()),
            inference_requests=[(key, relation_ids[memo.relation_key(value)]) for key, value in memo.cache.items()
                                if memo.relation_key(value) in relation_ids],
            closure={'port_domains': [{'operation': key[0], 'side': key[1], 'index': key[2], 'encodings': value}
                                      for key, value in closure.port_domains.items()],
                     'local_configurations': relations, 'truncated': closure.truncated,
                     'requests': closure.requests, 'unsupported_boundaries': closure.unsupported_boundaries})
        if request.get('compact_discovery', False):
            from .discovery_records import pack_discovery
            with checkpoint('pack-discovery'):
                result = pack_discovery(result)
        if request.get('source_stage') == 'ttgir':
            result['encoded_topology_retargetable'] = compiler.encoded_topology_retargetable
        if request.get('include_original'):
            original = factory(request, original=True)
            spec = baseline_materialization(original.catalog)
            plan = _typed_plan(original, spec)
            result['original'] = {'plan': asdict(plan), 'specification': spec}
            if request.get('verify_original') and getattr(original, 'native_materialization_supported', False):
                from .candidate_records import pack_candidate_record
                from .verified_candidates import verify_materializations
                with checkpoint('verify-original'):
                    certificates = verify_materializations(original, [dict(
                        plan_id=plan.id, record=pack_candidate_record(plan, spec))], request['verification_root'], publish=True, deadline=deadline)
                certificate = certificates[0]
                if certificate['status'] != 'accepted':
                    raise ContractError('The mandatory original pipeline failed native verification: ' + certificate['reason'])
                result['original']['native_verification'] = certificate
    elif phase == 'plan-supplies':
        from .candidate_records import expand_verification_delta
        from .dot_supply import plan_supplies
        from .compiler import CandidateLoweringError
        baseline = baseline_materialization(compiler.catalog)
        assignments = {op['id']: op for op in baseline['operations']}
        result['supplies'] = {}
        with checkpoint('plan-supplies'):
            for item in request['candidates']:
                if deadline is not None:
                    check_deadline(deadline)
                spec = expand_verification_delta(baseline, assignments, item['delta'])
                if _typed_plan(compiler, spec).id != item['plan_id']:
                    raise ContractError('Supply projection belongs to another plan')
                try:
                    routes = plan_supplies(compiler, spec, deadline=deadline)
                except (ValueError, CandidateLoweringError) as error:
                    # Unsupported materializations still go through independent
                    # ordinary verification with the original full plan.
                    result.setdefault('supply_rejections', {})[item['plan_id']] = str(error)
                    routes = []
                result['supplies'][item['plan_id']] = routes
    elif phase == 'verify-materializations':
        from .verified_candidates import verify_materializations
        with checkpoint('native-materialization'):
            result['verification'] = verify_materializations(
                compiler, request['candidates'], request['verification_root'],
                progress=lambda **details: progress('native-materialization', 'running', **details),
                publish=True, deadline=deadline,
                on_result=lambda rows: write_record(request['partial_path'],
                    {'schema':'hcu-candidate-worker.v1','verification':rows}))
            result['verification_timings'] = compiler.verification_timings
    elif phase in ('materialize', 'lower', 'lower-isa', 'lower-ttgir'):
        spec = request['specification']
        if asdict(_typed_plan(compiler, spec)) != _normalize_plan(request['plan']):
            raise ContractError('Candidate plan does not reproduce its source/options/catalog')
        if phase == 'materialize':
            module = compiler.materialize(spec)
            destination = Path(request['artifact_root']) / request['plan_id'] if 'plan_id' in request else \
                          Path(request['artifact_root']) / _typed_plan(compiler, spec).id
            destination.mkdir(parents=True, exist_ok=True)
            if getattr(compiler, 'structural_proof', None) is not None:
                compiler.write_structural_evidence(destination)
            (destination / 'verified-materialized.ttgir').write_text(module.str())
            result['materialized_ttgir'] = str(destination / 'verified-materialized.ttgir')
            result['materialized_sha256'] = _file_identity(result['materialized_ttgir'])
        else:
            cache_start = len(getattr(getattr(compiler, 'stage_cache', None), 'events', ()))
            with checkpoint(phase):
                kwargs={}
                if request.get('prepared_verification') is not None:
                    kwargs['prepared_verification']=request['prepared_verification']
                artifact = compiler.lower(spec,request['artifact_root'],
                    stage='ttgir' if phase=='lower-ttgir' else 'isa',**kwargs)
            result.update(artifact_directory=str(artifact.directory), artifact_id=artifact.id, artifact_stage=getattr(artifact,'stage','ttgir' if phase=='lower-ttgir' else 'isa'),
                          certificate=artifact.certificate, artifact_cache_hit=getattr(artifact,'cache_hit',False),
                          lowering_cache_events=list(getattr(getattr(compiler,'stage_cache',None),'events',()))[cache_start:])
            if phase == 'lower':
                result['hsaco'] = str(compiler.finalize_binary(artifact))
    else:
        raise ContractError('Unknown candidate worker phase')
    if _file_identity(request['source']) != request['source_sha256']:
        raise ContractError('TTIR changed during candidate compilation')
    result['worker_phases'] = stages
    progress(phase, 'complete')
    if deadline is not None:check_deadline(deadline)
    return result


def _normalize_plan(raw):
    # JSON arrays vs immutable contract tuples are representation, not identity.
    from .serde import kernel_plan_from_dict
    return asdict(kernel_plan_from_dict(raw))


class CompilerSession:
    """Private contexts and immutable snapshots, bounded to twelve per server."""
    def __init__(self, capacity=12):
        self.capacity = capacity
        self.compilers = OrderedDict()
        self.hits = 0
        self.constructed=[]
        from .compiler import ContinuationSession
        self.continuations = ContinuationSession()

    def compiler(self, request, *, original=False):
        inputs = (request.get('source'), request['source_sha256'], request['options'], original,
                        request.get('late_pipeline', False) and not original,
                        'identity' if original else request.get('structural_mode', 'identity'))
        if request.get('source_stage', 'ttir') != 'ttir': inputs += (request['source_stage'],)
        from .compiler import pipeline_identity
        policy = pipeline_identity()
        key = identity((policy, inputs))
        if key in self.compilers:
            self.hits += 1
            self.compilers.move_to_end(key)
        else:
            from .compiler import POST_PREFIX_RECIPES
            prefix = None
            if not original and inputs[-1].partition('@')[0] in POST_PREFIX_RECIPES and len(inputs) == 6:
                prefix_key = identity((policy, (*inputs[:-1], 'identity')))
                prefix = self.compilers.get(prefix_key)
                if prefix is not None:
                    self.compilers.move_to_end(prefix_key)
            self.compilers[key] = make_compiler(request, original=original, **({'prefix': prefix} if prefix else {}))
            self.constructed.append(dict(getattr(self.compilers[key],'constructor_times',{})))
            self.snapshot_counts = getattr(self.compilers[key], 'snapshot_counts', {})

            if len(self.compilers) > self.capacity:
                self.compilers.popitem(last=False)
        return self.compilers[key]

    def __call__(self, request):
        hits = self.hits
        self.constructed=[]
        self.snapshot_counts = {}
        started = time.process_time()
        result = run(request, compiler_factory=self.compiler, continuation_session=self.continuations)
        result['worker_cpu_seconds'] = time.process_time() - started
        result['planning_cache_hit'] = self.hits > hits
        result['planning_cache_entries'] = len(self.compilers)
        result['snapshot_counts'] = self.snapshot_counts
        result['compiler_constructors']=self.constructed
        return result


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--control-fd', type=int)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--response', type=Path)
    args = parser.parse_args()
    if args.serve:
        if args.control_fd is None: parser.error('--serve requires --control-fd')
        from .persistent_workers import serve
        serve(CompilerSession(), args.control_fd)
    else:
        if args.request is None or args.response is None: parser.error('request and response are required')
        write_record(args.response, run(json.loads(args.request.read_text())))


if __name__ == '__main__':
    main()

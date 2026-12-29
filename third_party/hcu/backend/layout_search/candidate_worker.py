"""Isolated native compiler for model-free candidate collections."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import time
from collections import OrderedDict
from contextlib import contextmanager
from .compiler import KernelCompiler, _file_identity
from .contracts import CANDIDATE_POLICY, ContractError, identity
from .domains import _typed_plan
from .native import baseline_materialization
from .recording import write_record, ProgressWriter
from .budget import check_deadline


def make_compiler(request, *, original=False, prefix=None):
    if original:
        return KernelCompiler(request['source'], request['options'], is_baseline=True)
    return KernelCompiler(request['source'], request['options'], prefix=prefix,
                          structural_mode=request.get('structural_mode', 'identity'),
                          heuristic_facts=not request.get('catalog_seeds', False),
                          launch_facts=request.get('launch_facts'))


def run(request, *, compiler_factory=None, continuation_session=None):
    if request.get('schema') != 'hcu-candidate-worker.v1':
        raise ContractError('Unknown candidate worker protocol')
    if request.get('phase') not in ('discover', 'verify-materializations', 'continue-isa', 'finalize-binary'):
        raise ContractError('Unknown candidate worker phase')
    if request['phase'] in ('continue-isa', 'finalize-binary'):
        from .compiler import verify_selection
        verify_selection(request['artifact_directory'], request.get('selection'))
    deadline=request.get('deadline')
    if deadline is not None:check_deadline(deadline)
    if request['phase']=='continue-isa':
        from .compiler import continue_variant_isa, LDSCapacityError
        def continued(phase,status,times):
            if request.get('progress_path'):
                write_record(request['progress_path'],{'phase':phase,'status':status,'completed_phases':times})
        begin=time.monotonic()
        try:
            artifact = continue_variant_isa(request['artifact_directory'], request['artifact_root'],
                                            selection=request['selection'], progress=continued, session=continuation_session)
        except LDSCapacityError as error:
            return dict(schema='hcu-candidate-worker.v1', status='rejected', execution_status='completed',
                        error_type=type(error).__name__, reason=str(error), gpu_execution=False, model_called=False)
        if deadline is not None:check_deadline(deadline)
        manifest=json.loads((artifact.directory/'manifest.json').read_text())
        return {'schema':'hcu-candidate-worker.v1','status':'accepted',
                'artifact_directory':str(artifact.directory),'artifact_id':artifact.id,'artifact_stage':artifact.stage,
                'lowering_cache_events':[] if artifact.cache_hit else manifest.get('cache_events',[]),
                'worker_phases':{'continue-isa':{'seconds':time.monotonic()-begin}},
                'gpu_execution':False,'model_called':False}
    if request['phase']=='finalize-binary':
        from .artifacts import finalize_selected_binary
        binary=finalize_selected_binary(request['artifact_directory'], selection=request['selection'])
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

    factory = compiler_factory or CompilerSession().compiler
    with checkpoint('prepare'):
        compiler = factory(request)
        parent = request.get('interface_source')
        interfaces = None
        if parent is not None:
            if (parent != compiler.prefix_identity or
                    (compiler.structural_mode != 'identity' and not compiler.deferred_shared_interfaces)):
                raise ContractError('Interface proposal belongs to a different planning prefix')
            interfaces = compiler.scheduled_interfaces
        elif compiler.deferred_shared_interfaces:
            raise ContractError('Missing scheduled allocation facts')
        snapshot = interfaces or compiler.layout
        compilation = compiler.interface_identity if interfaces is not None else compiler.compilation_identity
    result = {'schema': 'hcu-candidate-worker.v1', 'gpu_execution': False, 'model_called': False,
              'compiler_prepare_seconds': time.monotonic() - begin}
    from .discovery_records import shared_snapshot_key
    key = shared_snapshot_key(compiler, request) if phase == 'discover' and interfaces else None
    if key and request.get('shared_snapshot_key') == key:
        result.update(reuse_shared_closure=True, compilation_identity=compilation,
                      shared_snapshot_key=key)
    elif phase == 'discover':
        if key:
            result['shared_snapshot_key'] = key
        from .candidate_discovery import discover_closure
        if request.get('candidate_policy') != CANDIDATE_POLICY:
            raise ContractError('Missing or stale layout policy')
        mode = compiler.structural_mode
        rules = request['rules']
        # Discovery prunes seed lists. The resident native snapshot stays immutable.
        from copy import deepcopy
        catalog = deepcopy(snapshot.seed_catalog() if request.get('catalog_seeds') else snapshot.catalog)
        catalog['structural_mode'] = mode
        if compiler.structural_proof is not None and interfaces is None:
            catalog['structural_proof'] = compiler.structural_proof
        if compiler.observable_state_proof is not None:
            catalog['observable_state_proof'] = compiler.observable_state_proof
        catalog['candidate_stage'] = dict(source=request['source_sha256'],
            snapshot='interfaces' if interfaces is not None else 'planning',
            topology=compiler.options.num_warps, representation=mode)
        modes, analysis = compiler.structural_modes, compiler.structural_analysis
        if interfaces is not None and mode == 'identity':
            modes, analysis = compiler.shared_proposals()
        catalog['heuristic_original_topology'] = request.get('original_num_warps')
        catalog['heuristic_dedicated_matrix'] = request.get('dedicated_matrix', False)
        if 'storage_aliases' in request:
            from .reduction_order import reference_requests
            orders = reference_requests(compiler, catalog, request['storage_aliases'],
                                        request.get('forwarded_arguments', ()))
            if orders:
                catalog['reduction_order_requests'] = orders
        closure, memo, heuristic_report = discover_closure(
            catalog, snapshot.infer, request['request_cap'], rules=rules,
            guide=snapshot.guide,
            wave_requests=request.get('wave_requests', ()), checkpoint=checkpoint, deadline=deadline)
        with checkpoint('index-relations'):
            relations = list(closure.local_configurations)
            relation_ids = {memo.relation_key(value): index for index, value in enumerate(relations)}
        result.update(catalog=catalog, sparse_verification=True,
            compilation_identity=compilation,
            materialization_verification_supported=True, candidate_normalization_supported=True,
            observable_state_proof=compiler.observable_state_proof,
            structural_modes=list(modes),
            structural_analysis=analysis,
            structural_analysis_error=compiler.structural_analysis_error,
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
        if request.get('include_original'):
            original = factory(request, original=True)
            spec = baseline_materialization(original.catalog)
            plan = _typed_plan(original, spec)
            result['original'] = {'plan': asdict(plan), 'specification': spec}
            if request.get('verify_original'):
                from .candidate_records import pack_candidate_record
                from .verified_candidates import verify_materializations
                with checkpoint('verify-original'):
                    certificates = verify_materializations(original, [dict(
                        plan_id=plan.id, record=pack_candidate_record(plan, spec))], request['verification_root'], publish=True, deadline=deadline)
                certificate = certificates[0]
                if certificate['status'] != 'accepted':
                    raise ContractError('The mandatory original pipeline failed native verification: ' + certificate['reason'])
                result['original']['native_verification'] = certificate
    elif phase == 'verify-materializations':
        from .verified_candidates import verify_materializations
        with checkpoint('native-materialization'):
            result['verification'] = verify_materializations(
                compiler, request['candidates'], request['verification_root'], interfaces=interfaces,
                progress=lambda **details: progress('native-materialization', 'running', **details),
                publish=True, deadline=deadline,
                on_result=lambda rows: write_record(request['partial_path'],
                    {'schema':'hcu-candidate-worker.v1','verification':rows}))
            result['verification_timings'] = compiler.verification_timings
            result['shared_input_reuses'] = compiler.shared_input_reuses
    else:
        raise ContractError('Unknown candidate worker phase')
    if _file_identity(request['source']) != request['source_sha256']:
        raise ContractError('TTIR changed during candidate compilation')
    result['worker_phases'] = stages
    progress(phase, 'complete')
    if deadline is not None:check_deadline(deadline)
    return result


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
        from .compiler import POST_PREFIX_RECIPES
        mode = 'identity' if original else request.get('structural_mode', 'identity')
        launch = None if original else request.get('launch_facts')
        key = identity((request.get('source'), request['source_sha256'], request['options'],
                        launch, original, mode))
        if key in self.compilers:
            self.hits += 1
            self.compilers.move_to_end(key)
        else:
            prefix = None
            if mode.partition('@')[0] in POST_PREFIX_RECIPES:
                # A worker can be restarted or evict a producer between discovery
                # and verification. Rebuild the same prefix, including launch facts.
                prefix = self.compiler(dict(request, structural_mode='identity'))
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
    parser.add_argument('--preload', action='store_true')
    parser.add_argument('--control-fd', type=int)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--response', type=Path)
    args = parser.parse_args()
    if args.serve:
        if args.control_fd is None: parser.error('--serve requires --control-fd')
        from .persistent_workers import serve
        if args.preload:
            # Hash the actual worker library once, independently of the host.
            # No source, layout, or GPU state is needed for this fingerprint.
            from triton.runtime.cache import triton_key
            triton_key()
        serve(CompilerSession(), args.control_fd)
    else:
        if args.request is None or args.response is None: parser.error('request and response are required')
        write_record(args.response, run(json.loads(args.request.read_text())))


if __name__ == '__main__':
    main()

"""Export complete compiler-owned operator plans to the private cost model.

Explicit AOT graph declarations are labeled as such, not passed off as automatic
host tracing. This module never reads benchmark timing/winner data or tensor
payloads and never launches a candidate kernel.
"""
from __future__ import annotations
from dataclasses import asdict
import json
import hashlib
import math
from pathlib import Path
from .contracts import ContractError, OperatorGraph, identity
from .compiler import write_hashed_file, LoweredVariant
from .resources import create_predictor
from .launch_facts import check_launch_facts
from . import cta_partition
from .budget import check_deadline, remaining
from .parallelism import MAX_SCORING_JOBS


def prepared_ttgir_payloads(request, *, deadline=None):
    """The exact per-candidate reachable contract, not N copies of the union.

    This follows the source Predictor's JSON reachability rules. Files outside the original declared contract are never admitted.
    """
    from .stage_cache import read_stable, sha
    contract={str(Path(path).resolve()):digest for path,digest in request['read_contract'].items()}
    adjacency={}; closures={}
    def declared(value):
        if isinstance(value,dict):
            for child in value.values():yield from declared(child)
        elif isinstance(value,(list,tuple)):
            for child in value:yield from declared(child)
        elif isinstance(value,str):
            if value in contract:yield value
            elif '/' in value and '\n' not in value:
                try:path=str(Path(value).resolve())
                except (OSError,ValueError):return
                if path in contract:yield path
    def children(path):
        if path not in adjacency:
            if Path(path).suffix=='.json':
                data=read_stable(path)
                if sha(data)!=contract[path]:raise ContractError('Late model input changed: '+path)
                adjacency[path]=tuple(declared(json.loads(data)))
            else:adjacency[path]=()
        return adjacency[path]
    result={}
    for candidate in request['candidates']:
        if deadline is not None:check_deadline(deadline)
        spec=candidate['ttgir']
        roots = list(declared(spec))
        # Common input facts affect the score and therefore the preflight seed
        # key, even though they are not part of an individual candidate spec.
        if input_facts := request.get('input_facts'):
            roots.extend(declared(input_facts))
        visited=set()
        for root in roots:
            if root not in closures:
                queue=[root];reachable=set()
                while queue:
                    path=queue.pop()
                    if path in reachable:continue
                    reachable.add(path)
                    if path in closures:reachable.update(closures[path])
                    else:queue.extend(children(path))
                closures[root]=frozenset(reachable)
            visited.update(closures[root])
        result[candidate['id']]={'spec':spec,'contract':{path:contract[path] for path in sorted(visited)}}
    return result


def comparison_scope(prediction):
    scope = prediction.get('winner_scope')
    if scope in ('sustained_loop_service', 'parametric_loop_service', 'incompatible_loop_service'):
        return scope
    return 'serial_stage_sum_with_verified_bindings; no cache-state simulation'


def score_official(model, graph, baseline, mapping, directory, *, deadline, origin, prefix_certificate=None):
    """Score only the ordinary mapping, including repeated occurrences."""
    directory = Path(directory)
    request = model.export_request(graph, {baseline: mapping}, directory,
        prefix_certificate=prefix_certificate, origin=origin, deadline=deadline)
    prediction = model.predict_bounded(request, deadline=deadline, progress=directory / 'progress.json')
    row = prediction.get('candidate_scores', {}).get(baseline, {})
    score = row.get('score')
    domain = row.get('comparability_key')
    completed = row.get('execution_status') == 'completed'
    valid = (prediction.get('selected_candidate') == baseline and row.get('status') == 'scored'
             and completed and isinstance(score, (int, float)) and not isinstance(score, bool)
             and math.isfinite(score) and score >= 0 and isinstance(domain, str) and bool(domain))
    result = {key: row.get(key) for key in
              ('status', 'execution_status', 'reason_code', 'reason', 'comparability_key')}
    if not valid and not result['reason']:
        result['reason'] = row.get('reason_code') or prediction.get('winner_scope') or 'Missing valid official score or domain'
    result.update(winner_scope=prediction.get('winner_scope'),
                  known_unscorable=completed and row.get('status') == 'unscorable',
                  reference_available=valid, score=score if valid else None, plan_id=baseline,
                  disposition=prediction.get('candidate_dispositions', {}).get(baseline, {}))
    return result, request


class OperatorModelAdapter:
    def __init__(self, *, model_jobs=8, output_mode='evidence', persistent=True, input_facts=None):
        # Optional trusted source-initializer sidecar for this exact graph, not
        # tensor data, a profile, or a promise inferred from a runtime value.
        self.input_facts = Path(input_facts).resolve() if input_facts is not None else None
        if type(model_jobs) is not int or not 1 <= model_jobs <= MAX_SCORING_JOBS:
            raise ContractError(f'Model scoring concurrency must be between 1 and {MAX_SCORING_JOBS}')
        if output_mode not in ('fast','evidence'):raise ContractError('Output mode must be fast or evidence')
        self.output_mode=output_mode;self.persistent=persistent
        self.model_jobs = model_jobs
        self.predictor = None
        self._baseline = None
        from .export_snapshot import ExportSnapshot
        self.artifact_snapshot = ExportSnapshot()

    def preload(self, deadline):
        if self.persistent:
            from .persistent_model import preload
            preload(Path(__file__).parent, self.model_jobs, deadline)

    def begin_search(self, *, deadline):
        from .export_snapshot import ExportSnapshot
        self.artifact_snapshot = ExportSnapshot(deadline=deadline)
        self._baseline = None

    def baseline_preflight(self, graph, baseline, mapping, directory, *, deadline, origin, prefix_certificate=None):
        result, request = score_official(self, graph, baseline, mapping, directory, deadline=deadline,
                                         origin=origin, prefix_certificate=prefix_certificate)
        self._baseline = (self._mapping_key(mapping), request, identity((graph.id, origin, prefix_certificate)))
        return result

    @staticmethod
    def _mapping_key(mapping):
        return tuple(sorted((call, a.id, str(a.directory)) for call,a in mapping.items()))

    def export_request(self, graph: OperatorGraph, candidates: dict[str, dict[str, LoweredVariant]],
                       directory, *, prefix_certificate=None, origin='explicit_aot_graph', deadline=None):
        if deadline is not None:check_deadline(deadline)
        directory = Path(directory)
        if directory.exists() and any(directory.iterdir()):
            raise ContractError('Model requests/artifacts must be immutable; use a fresh directory')
        directory.mkdir(parents=True, exist_ok=True)
        if not candidates: raise ContractError('At least one complete plan is needed')
        if origin not in ('explicit_aot_graph', 'compiler_region'):
            raise ContractError('Unrecognized operator-graph origin')
        if graph.requires_common_prefix and not prefix_certificate:
            raise ContractError('Prefix-derived controls require their actual execution/source certificate')
        if not graph.requires_common_prefix and prefix_certificate and prefix_certificate.get('executed_once'):
            raise ContractError('Metadata-complete compilation must not run a prefix')
        source = directory / 'operator-input.json'
        source_digest = write_hashed_file(source, json.dumps(asdict(graph), indent=2))
        producer = Path(__file__).resolve()
        snapshot = self.artifact_snapshot
        snapshot.deadline = deadline
        proofs = {'source': {'path': str(source), 'sha256': source_digest},
                  'producer': {'path': str(producer), 'sha256': snapshot.digest(producer)}}
        controls = {control.name: control for control in graph.controls}
        tensors = {tensor.name: tensor for tensor in graph.tensors}
        calls = {call.id: call for call in graph.calls}
        ordered_calls = [node for node in graph.schedule if node in calls]
        paths = snapshot.include(candidates, stage='ttgir')
        if snapshot.digest(source) != source_digest:
            raise ContractError('Model caller proof changed before export')
        graph_id = graph.id
        common = dict(proofs, dialect='compiler_operator_graph.v1', operator_graph_id=graph_id,
            target={'arch': graph.target.arch, 'wave_size': graph.target.wave_size}, origin=origin,
            decision_mode='prefix_conditioned' if graph.requires_common_prefix else 'compile_time',
            candidate_gpu_execution=False, has_tensor_payloads=False, operator_timings_used=False,
            prefix=prefix_certificate or {}, schedule=list(graph.schedule),
            buffers=[asdict(tensor) for tensor in graph.tensors],
            controls=[asdict(control) for control in graph.controls],
            fixed_effects=[asdict(effect) for effect in graph.fixed_effects])
        entries = []; contracts = {}
        written_callers = {}
        binding_cache = {}
        for candidate_id, mapping in candidates.items():
            if deadline is not None:check_deadline(deadline)
            if set(mapping) != set(calls):
                raise ContractError('A candidate must cover every operator call occurrence')
            if self._baseline is not None and self._mapping_key(mapping)==self._baseline[0] and \
                    self._baseline[2]==identity((graph.id,origin,prefix_certificate)):
                original=self._baseline[1]
                # Available B0 ISA is also iteration knowledge for TTGIR. Keep
                # the entire independent input, not just its kernel bytes.
                entry=dict(original['candidates'][0],id=candidate_id)
                entries.append(entry)
                contracts.update(original['read_contract'])
                continue
            source_identity = {}
            if deadline is not None:check_deadline(deadline)
            operations = []; kernels = []
            contract = {str(source): proofs['source']['sha256'], str(producer): proofs['producer']['sha256']}
            for callsite in ordered_calls:
                if deadline is not None:check_deadline(deadline)
                call = calls[callsite]
                supplied = mapping[callsite]
                artifact = snapshot.artifacts[str(supplied.directory)]
                if artifact.id != supplied.id: raise ContractError('Foreign lowered artifact handle')
                if artifact.metadata.get('layout_search_source_sha256') != call.specialization:
                    raise ContractError('Kernel artifact/source specialization binding is missing or different')
                source_identity[callsite] = artifact.id
                abi_file = artifact.directory / 'kernel-abi.json'
                if not abi_file.is_file(): raise ContractError('Actual compiler ABI export is required')
                abi = snapshot.abis[str(supplied.directory)]
                binding_key=(callsite,artifact.id)
                if binding_key not in binding_cache:
                    check_launch_facts(artifact, call, controls)
                    bindings = sorted(call.arguments, key=lambda binding: binding.index)
                    if [binding.index for binding in bindings] != list(range(len(abi))):
                        raise ContractError('Every public native argument needs an exporter binding')
                    arguments = []
                    for binding, formal in zip(bindings, abi):
                        if binding.tensor is not None:
                            tensor = tensors[binding.tensor]
                            if not formal['type'].startswith('!tt.ptr<'):
                                raise ContractError('Tensor argument is not a public pointer ABI port')
                            arguments.append({'index': binding.index, 'kind': 'tensor', 'buffer': tensor.name,
                                              'shape': list(tensor.shape), 'strides': list(tensor.strides),
                                              'dtype': tensor.dtype, 'storage': tensor.storage, 'offset': tensor.offset})
                        elif binding.scalar is not None:
                            control = controls[binding.scalar]
                            if formal['type'].startswith('!tt.ptr<'):
                                raise ContractError('Scalar cannot impersonate a pointer argument')
                            arguments.append({'index': binding.index, 'kind': 'scalar', 'value': control.value,
                                              'source': {'name': control.name, 'kind': control.origin.value,
                                                         'node': control.source_node}})
                        else:
                            arguments.append({'index': binding.index, 'kind': 'null'})
                    binding_cache[binding_key]=arguments
                arguments=binding_cache[binding_key]
                operations.append({'op': 'kernel_call', 'callsite': callsite,
                                   'kernel_symbol': artifact.metadata['name'], 'grid': list(call.grid),
                                   'grid_provenance': call.grid_provenance,
                                   'compiler_argument_bindings': arguments})
                partition = cta_partition.validated(artifact, call.grid)
                if partition:
                    if not set(partition['write_arguments']) <= set(cta_partition.distinct_arguments([call], graph.tensors)):
                        raise ContractError('CTA partition has no disjoint output in the captured graph')
                    operations[-1]['layout_partition'] = cta_partition.mapping(partition)
                path = artifact.directory / 'final.ttgir'
                record = {'ttgir': str(path)}
                contract[str(path)] = snapshot.digest(path)
                kernels.append(record)
            caller = dict(common, operations=operations, launches=list(range(len(operations))))
            encoded = json.dumps(caller, sort_keys=True, separators=(',', ':')).encode()
            caller_digest = hashlib.sha256(encoded).hexdigest()
            if caller_digest not in written_callers:
                path = directory / (caller_digest + '.caller.json')
                path.write_bytes(encoded)
                written_callers[caller_digest] = path
            path = written_callers[caller_digest]
            contract[str(path)] = caller_digest
            contracts.update(contract)
            entries.append({'id': candidate_id, 'layout_identity': identity((graph_id, source_identity)),
                            'ttgir': {'kernels': kernels, 'upper_ir': str(path)}})
        if len({entry['layout_identity'] for entry in entries}) != len(entries):
            raise ContractError('Duplicate complete compiled plans must be deduplicated before prediction')
        request = {'schema': 'ttgir-request.v1', 'id': identity((graph_id, tuple(candidates))),
                   'comparison_kind': 'complete_compiler_operator_plan',
                   'instance': {'sizes': {}, 'tensor_shapes': {}, 'provenance': {'compiler_graph_id': graph_id}},
                   'candidates': entries, 'read_contract': contracts}
        if self.input_facts is not None:
            from .model_inputs import attach_source_initializers
            attach_source_initializers(request, self.input_facts, directory, deadline=deadline)
        snapshot.check(paths=paths | {source, producer})
        if deadline is not None:check_deadline(deadline)
        request_data = json.dumps(request, separators=(',', ':')).encode()
        (directory / 'request.json').write_bytes(request_data)
        if deadline is not None:check_deadline(deadline)
        return request

    def extend_request(self, graph, request, plan, mapping, directory, *, deadline):
        """Seal an immutable superset while retaining each original caller proof."""
        if graph.requires_common_prefix or self.input_facts is not None:
            raise ContractError('Serial composition requires a fixed compiler call graph')
        directory = Path(directory)
        directory.mkdir()
        extra = self.export_request(graph, {plan.id: mapping}, directory / 'addition',
                                    origin='compiler_region', deadline=deadline)
        old = request['candidates']
        entry, = extra['candidates']
        if any(candidate['id'] == plan.id or candidate['layout_identity'] == entry['layout_identity']
               for candidate in old):
            raise ContractError('Composed plan is already present')
        combined = [*old, entry]
        proof = dict(request['read_contract'])
        for path, digest in extra['read_contract'].items():
            if proof.setdefault(path, digest) != digest:
                raise ContractError('Serial composition changed a frozen input')
        self.artifact_snapshot.check()
        expanded = dict(request, read_contract=proof, candidates=combined,
                        id=identity((graph.id, tuple(row['id'] for row in combined))))
        (directory / 'request.json').write_bytes(json.dumps(expanded, separators=(',', ':')).encode())
        return expanded

    def predict(self, request):
        # Direct CPU API for supplied immutable plans. Production uses isolation below.
        if self.predictor is None:
            self.predictor = create_predictor()
        result = self.predictor.predict(request, output_mode=self.output_mode)
        result['compiler_operator_scope'] = True
        result['inter_kernel_state_model'] = comparison_scope(result)
        return result

    def predict_bounded(self, request, *, deadline, progress):
        import time
        from .stage_cache import read_stable, sha
        directory=Path(progress).parent
        source=directory/'request.json';output=directory/'prediction-worker.json'
        data = read_stable(source)
        if json.loads(data) != request:
            raise ContractError('Model request changed before isolated execution')
        digest = sha(data)
        if deadline<=time.monotonic():raise TimeoutError('Whole-search deadline expired before model initialization')
        if self.persistent:
            from .persistent_model import predict
            return predict(Path(__file__).parent,self.model_jobs,self.output_mode,
                           source,output,Path(progress),deadline,request_digest=digest)
        return self._predict_once(digest, deadline=deadline, progress=progress)

    def _predict_once(self, request_digest, *, deadline, progress):
        """Cancel the entire model process at the coordinator's absolute deadline."""
        import os, signal, subprocess, sys
        directory=Path(progress).parent
        source=directory/'request.json'; output=directory/'prediction-worker.json'
        check_deadline(deadline)
        command=[sys.executable,'-B',str(Path(__file__).with_name('model_worker.py')),
            '--root',str(Path(__file__).parent),'--request',str(source),'--output',str(output),
            '--progress',str(progress),'--jobs',str(self.model_jobs),'--output-mode',self.output_mode,
            '--deadline',str(deadline), '--request-digest',request_digest]
        environment=dict(os.environ,HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
        with (directory/'worker.log').open('wb') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                       start_new_session=True)
            try:
                status = process.wait(timeout=remaining(deadline))
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
        if status:raise RuntimeError('TTGIR model worker failed: exit='+str(status)+'; log='+str(directory/'worker.log'))
        check_deadline(deadline)
        return json.loads(output.read_text())

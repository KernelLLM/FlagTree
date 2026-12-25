"""Explicit, CPU-only candidate construction. No winner and no model imports."""
from __future__ import annotations
from collections import Counter, defaultdict, deque
from itertools import islice
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace
import copy
import json
import os
import subprocess
import sys
import time
import threading
from .contracts import ContractError, KernelPlan, OperatorPlan, Topology
from .compiler import SHARED_RECIPES, file_sha256, _file_identity
from .sources import KernelSource
from .heuristic_space import candidate_space_from_catalog
from .propagation import LayoutClosure, InferenceMemo
from .domains import _typed_plan
from .candidate_records import pack_candidate_record, verification_delta
from .candidate_rules import CandidateRuleLedger, Rule, RuleAttribution
from .verified_candidates import MaterializationIndex
from .candidate_workspace import storage_full
from .discovery_records import SharedDiscovery
from .candidate_intents import (PlanOccurrence, Outcome, VariantKey,
                                TemplateIntent, TemplateKind, BoundaryContract)
from .candidate_regions import bind_late_contexts
from .budget import check_deadline, remaining
from .recording import write_record
from .heuristics import (HEURISTIC_RULES, loop_expansion, matrix_reduction_expansion,
                         repeated_atomic_loops, single_matrix_wave_tiles)
from .operator_admission import assignment_key, deferred_singletons, handoff_trials, identity_controls, shared_trials
from .operator_dependencies import assignments_stream, changed_interfaces
from .operator_trials import Axis, SearchDomain, assignment_order, scoring_order, SCORE_BATCH_SIZE, DOMAIN_SIZE
from .structural_search import ActionScope, SharedVariants
from .wave_layout import propose_wave_layouts
from .trial_policy import TrialPolicy, describe
from .trial_pairs import interface_sweeps
from .joint_trials import JointTrials

CANDIDATE_POLICY = 'layout-static.v13'


def _compact_field_launch(analysis, wave, original, wave_size):
    """Try packed I/O at the token coverage boundary and its first split."""
    if not analysis or not wave_size or wave >= original:
        return False
    directions = {}
    for group in analysis.get('groups', ()):
        tokens = group.get('token_extent', 0)
        if tokens > 0 and group.get('field_count', 0) > 1:
            directions.setdefault(tokens, set()).add(group.get('kind'))
    for tokens, kinds in directions.items():
        if {'load', 'store'} <= kinds:
            coverage = 1 << ((tokens - 1) // wave_size).bit_length()
            if wave in (coverage, 2 * coverage):
                return True
    return False


def _snapshot_rules(active, late_pipeline, structural_mode):
    if structural_mode in ('inputs', 'outputs', 'all'):
        compatible = {'record', 'handoff'}
    elif structural_mode == 'matrix-kpack':
        compatible = {'matrix'}
    elif structural_mode in ('scalar-views', 'use-ownership'):
        compatible = {'handoff', 'collective', 'memory'}
    elif late_pipeline:
        compatible = {'matrix', 'record', 'collective', 'handoff', 'shared', 'wave'}
    else:
        compatible = set(HEURISTIC_RULES)
    return tuple(rule for rule in active if rule in compatible)


class CandidateBudgetExceeded(TimeoutError):
    """The exported prefix is valid, but the candidate collection is incomplete."""


@dataclass(frozen=True)
class CandidateLimits:
    topologies: tuple[int, ...] = (1, 2, 4, 8, 16)
    request_cap: int = 200000
    wall_time_seconds: int = 21600
    native_task_seconds: int = 120
    finalization_seconds: int = 30

    def __post_init__(self):
        if not isinstance(self.topologies, tuple) or len(set(self.topologies)) != len(self.topologies):
            raise ContractError('Topologies must be an immutable unique tuple')
        for wave in self.topologies: Topology(wave)
        for name in ('request_cap', 'wall_time_seconds','native_task_seconds','finalization_seconds'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ContractError(name + ' must be a positive integer')


class CandidateWorkers:
    """At most two reusable crash-isolated native processes per collection."""
    def __init__(self, deadline, directory, *, task_seconds=120, worker_count=2, workspace=None):
        self.deadline, self.directory = deadline, Path(directory)
        self.workspace = workspace
        # A warm server holds its log open across publication. Network file
        # systems keep an unlinked open log in the old scratch directory.
        self.server_directory = (workspace.directory.parent / 'candidate-worker-logs'
                                 if workspace is not None and workspace.staged else self.directory)
        self.task_seconds=task_seconds
        self.worker_count = worker_count
        self.ordinal = 0
        self.dispatch_lock = threading.Lock()
        self.pool = None
        self.oneshot_processes = {}
        self.closed = False
        self.worker_mode = os.environ.get('HCU_LAYOUT_WORKER_MODE', 'persistent')
        if self.worker_mode not in ('persistent', 'oneshot'):
            raise ContractError('Unknown HCU_LAYOUT_WORKER_MODE')

    def run(self, request):
        if self.closed: raise CandidateBudgetExceeded('Candidate worker collection is closed')
        check_deadline(self.deadline)
        with self.dispatch_lock:
            if self.closed: raise CandidateBudgetExceeded('Candidate worker collection is closed')
            if self.workspace is not None:
                self.workspace.check_capacity()
            self.ordinal += 1
            task = self.directory / ('task-%06d' % self.ordinal)
            task.mkdir(parents=True, exist_ok=False)
        task_deadline=self.deadline
        task_deadline=min(task_deadline,time.monotonic()+self.task_seconds)
        request = dict(request, progress_path=str(task / 'progress.json'), partial_path=str(task/'partial.json'), deadline=task_deadline)
        write_record(task / 'request.json', request, compact=True)
        command = [sys.executable, '-m', 'triton.backends.hcu.layout_search.candidate_worker',
                   '--request', str(task / 'request.json'), '--response', str(task / 'response.json')]
        environment = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
        begin = time.monotonic()
        if self.worker_mode == 'persistent':
            from .persistent_workers import NativeWorkerPool
            with self.dispatch_lock:
                if self.closed: raise CandidateBudgetExceeded('Candidate worker collection is closed')
                check_deadline(self.deadline)
                if self.pool is None:
                    self.pool = NativeWorkerPool(self.server_directory, size=self.worker_count, environment=environment)
                pool = self.pool
            try:
                affinity = {'preferred_pid': request['preferred_worker_pid']} if request.get('preferred_worker_pid') else {}
                acknowledgement = pool.execute(task / 'request.json', task / 'response.json',
                    task / 'worker.log', deadline=task_deadline, **affinity)
                status = acknowledgement['returncode']
            except TimeoutError as error:
                write_record(task / 'status.json', {'status': 'timed_out', 'returncode': None,
                             'elapsed_seconds': time.monotonic() - begin,
                             'last_progress': json.loads((task / 'progress.json').read_text())
                             if (task / 'progress.json').exists() else None})
                if request.get('phase')=='verify-materializations' and (task/'partial.json').is_file():
                    partial=json.loads((task/'partial.json').read_text())
                    seen={row['plan_id'] for row in partial['verification']}
                    partial['verification'].extend({'plan_id':item['plan_id'],'status':'unfinished',
                        'execution_status':'timed_out','reason':'Native verification task budget exhausted'}
                        for item in request['candidates'] if item['plan_id'] not in seen)
                    return dict(partial,dispatch_elapsed_seconds=time.monotonic()-begin,worker_mode=self.worker_mode)
                raise CandidateBudgetExceeded('Native candidate worker timed out: ' + str(task)) from error
            except Exception as error:
                write_record(task / 'status.json', {'status':'failed','returncode':getattr(error,'returncode',None),
                             'error_type':type(error).__name__,'reason':str(error),
                             'elapsed_seconds':time.monotonic()-begin})
                raise
        else:
            from .persistent_workers import process_identity, terminate_process_group
            with (task / 'worker.log').open('wb') as log:
                with self.dispatch_lock:
                    if self.closed: raise CandidateBudgetExceeded('Candidate worker collection is closed')
                    check_deadline(self.deadline)
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               env=environment, start_new_session=True)
                    start_identity = process_identity(process.pid)
                    self.oneshot_processes[process] = start_identity
                try:
                    status = process.wait(timeout=remaining(task_deadline))
                except BaseException:
                    terminate_process_group(process, start_identity)
                    write_record(task / 'status.json', {'status': 'timed_out', 'returncode': process.returncode,
                                 'last_progress': json.loads((task / 'progress.json').read_text())
                                 if (task / 'progress.json').exists() else None})
                    raise
                finally:
                    with self.dispatch_lock:
                        self.oneshot_processes.pop(process, None)
        worker_pid = acknowledgement.get('pid') if self.worker_mode == 'persistent' else process.pid
        write_record(task / 'status.json', {'status': 'complete' if status == 0 else 'failed',
                     'returncode': status, 'elapsed_seconds': time.monotonic() - begin,
                     'worker_mode': self.worker_mode, 'worker_pid': worker_pid})
        if status or not (task / 'response.json').is_file():
            if self.worker_mode == 'persistent' and acknowledgement.get('errno') is not None:
                raise OSError(acknowledgement['errno'], acknowledgement['reason'], str(task))
            raise RuntimeError('Native candidate worker failed (exit=%s): %s' % (status, task))
        check_deadline(self.deadline)
        response = (task / 'response.json').read_bytes()
        result = json.loads(response)
        result['response_bytes'] = len(response)
        result['request_bytes'] = (task/'request.json').stat().st_size
        result['dispatch_elapsed_seconds']=time.monotonic()-begin
        result['worker_mode']=self.worker_mode
        result['worker_pid'] = worker_pid
        if result.get('schema') != 'hcu-candidate-worker.v1':
            raise ContractError('Unexpected candidate worker response')
        return result


    def close(self):
        with self.dispatch_lock:
            self.closed = True
            pool, self.pool = self.pool, None
            processes, self.oneshot_processes = self.oneshot_processes, {}
        if pool is not None:
            pool.close()
        if processes:
            from .persistent_workers import terminate_process_group
            for process, start_identity in processes.items():
                terminate_process_group(process, start_identity)

    def __enter__(self): return self
    def __exit__(self, *args): self.close()


@dataclass(frozen=True)
class CandidateVariant:
    plan: KernelPlan
    specification: dict
    source: KernelSource
    options: dict
    family: str
    original_pipeline: bool = False
    late_pipeline: bool = False
    structural_mode: str = 'identity'
    native_verification: dict | None = None
    rule_attribution: RuleAttribution | None = None


class CandidateCollection:
    def __init__(self, graph, sources, directory, limits=None, *, deadline=None, workspace=None):
        self.limits = limits or CandidateLimits()
        self.deadline = time.monotonic() + self.limits.wall_time_seconds if deadline is None else deadline
        check_deadline(self.deadline)
        self.graph = graph
        self._save_lock = threading.RLock()
        self.sources = {key: KernelSource(Path(source.ttir).resolve(), copy.deepcopy(source.options), getattr(source, 'stage', 'ttir'))
                        for key, source in sources.items()}
        self.trial_policy = TrialPolicy()
        self.workspace = workspace
        sources = self.sources
        self.source_digests = {source.ttir: call_hash(source) for source in sources.values()}
        self.directory = workspace.directory if workspace is not None else Path(directory).resolve()
        if self.directory.exists() and any(self.directory.iterdir()):
            raise ContractError('Candidate collections are immutable; use a fresh directory')
        if set(sources) != {call.id for call in graph.calls}:
            raise ContractError('Sources must cover every real kernel occurrence')
        for call in graph.calls:
            if file_sha256(sources[call.id].ttir) != call.specialization:
                raise ContractError('Kernel source differs from the call specialization')
            if sources[call.id].options.get('arch', 'gfx936') != 'gfx936':
                raise ContractError('Candidate generation supports gfx936 only')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.workers = CandidateWorkers(self.deadline, self.directory / 'workers',
                                        task_seconds=self.limits.native_task_seconds, workspace=workspace)
        self.spaces = {}; self.variants = {}; self.originals = {}; self.exhausted = set()
        self.interface_changes = {}
        self._source_seen = {}; self._source_materializations = {}; self._recorded_intents = {}
        self.recipe_aliases = {}
        self.intent_recipes = {}
        self.raw_intents = {}
        self.canonical_plan_ids = {}
        self.operator_aliases = {}
        self.deferred_operator_plans = ()
        self.typed_intents = {}
        self.plan_occurrences = []
        self.rule_ledger = CandidateRuleLedger()
        self.structure_stats = Counter()
        self._pending_kernel_origins = set()
        self.report = {'schema': 'hcu-candidate-collection.v2', 'graph_id': graph.id,
                       'limits': asdict(self.limits), 'status': 'pending',
                       'model_called': False, 'gpu_execution': False,
                       'candidate_policy': CANDIDATE_POLICY, 'cartesian_enumeration': False,
                       'enumeration_exhausted': False, 'discovery_complete': True,
                       'generated_kernel_plans': 0, 'generated_operator_plans': 0,
                       'native_verification_complete': True,
                       'final_layout_verification_complete': True,
                       'preverification_candidates': 0, 'native_accepted_candidates': 0,
                       'native_discovery_responses': [],
                       'native_verification_batches': [],
                       'native_rejected_candidates': [], 'native_equivalent_candidates': [],
                       'raw_operator_proposals': 0, 'equivalent_operator_proposals': 0,
                       'operator_source_policy_omissions': [],
                       'operator_composition_diagnostics': [],
                       'structural_source_normalizations': [],
                       'diagnostics': []}
        self._progress_started = time.monotonic()
        self._progress_updated = 0.0
        self._progress_stage = None
        write_record(self.directory / 'input.json', {'graph': asdict(graph),
            'sources': {key: {'ttir': str(value.ttir.resolve()), 'options': value.options,
                             **({'source_stage': value.stage} if value.stage != 'ttir' else {})}
                        for key, value in sources.items()}})
        self._discovered = False
        self._save()

    def discover(self):
        """Discover explicitly; constructing a collection never enters Native code."""
        if self._discovered: return
        self._budget()
        sources = self.sources
        self.report['status']='discovering'
        discovered = {}
        rules = HEURISTIC_RULES
        for source in sources.values():
            if source.id in discovered: continue
            original = source.options.get('num_warps', 4)
            Topology(original)
            discovered[source.id] = []
            fixed_topology_reason = None
            minimum_wave_count = 1
            matrix_wave_tiles = 0
            expansion = None
            single_call = len(self.graph.calls) == 1
            topologies = tuple(dict.fromkeys((original,) + self.limits.topologies))
            wave_requests = {}
            for wave in topologies:
                if wave < minimum_wave_count:
                    continue
                controls_only = expansion is not None and wave > expansion[1]
                if controls_only:
                    self.report['diagnostics'].append(dict(source_id=source.id, num_warps=wave,
                        status='natural_launch_controls', reason=expansion[0]))
                options = dict(source.options, num_warps=wave)
                shared = SharedDiscovery()
                snapshot = None
                stages = deque([(False, 'identity')])
                while stages:
                    late_pipeline, structural_mode = stages.popleft()
                    try:
                        dedicated_matrix = matrix_wave_tiles >= wave
                        enabled = () if controls_only else _snapshot_rules(rules, late_pipeline, structural_mode)
                        result = self.workers.run(self._request(source, options, 'discover',
                            request_cap=self.limits.request_cap, include_original=wave == original and not late_pipeline and structural_mode == 'identity',
                            verify_original=True, verification_root=str(self.directory / 'verified-materializations'),
                            late_pipeline=late_pipeline, structural_mode=structural_mode,
                            original_num_warps=original,
                            dedicated_matrix=dedicated_matrix, shared_snapshot_key=shared.key,
                            controls_only=controls_only, candidate_policy=CANDIDATE_POLICY,
                            catalog_seeds=bool(set(enabled) - {'shared'}),
                            wave_requests=wave_requests.get((late_pipeline, wave), ()) if structural_mode == 'identity'
                                or structural_mode.startswith('shared-') else (),
                            compact_discovery=True,
                            artifact_root=str(self.directory / 'artifacts')))
                        self.report.setdefault('native_discovery_responses', []).append({
                            'source_id': source.id, 'num_warps': wave, 'structural_mode': structural_mode,
                            'late_pipeline': late_pipeline, 'bytes': result.get('response_bytes'),
                            'dispatch_seconds': result.get('dispatch_elapsed_seconds'),
                            'worker_cpu_seconds': result.get('worker_cpu_seconds'),
                            'snapshot_counts': result.get('snapshot_counts', {}),
                        })
                        result = shared.expand(result, structural_mode)
                        if result.get('reuse_shared_closure'):
                            self.structure_stats['reused_closures'] += 1
                        catalog = result['catalog']; raw = result['closure']
                        if not late_pipeline and structural_mode == 'identity' and not controls_only:
                            modes = tuple(result.get('structural_modes', ()))
                            if len(set(modes)) != len(modes) or any(mode not in ('inputs', 'outputs', 'all', 'chains', 'use-ownership', 'scalar-views') for mode in modes):
                                raise ContractError('Malformed native structural-mode proposals')
                            compact = _compact_field_launch(result.get('structural_analysis'), wave, original,
                                                            catalog.get('wave_size'))
                            stages.extend((False, mode) for mode in modes
                                if ('handoff' if mode in {'use-ownership', 'scalar-views'} else 'record') in rules
                                and (wave == original or mode in ('chains', 'scalar-views', 'use-ownership')
                                     or (mode == 'all' and compact)))
                            if ('matrix' in rules and wave == original and source.stage == 'ttir'
                                    and options.get('kpack', 1) in (1, 2)
                                    and any(port.get('instruction_operand') for op in catalog['operations']
                                            if op['name'] == 'tt.dot' for port in op['operands'])):
                                stages.append((False, 'matrix-kpack'))
                            late_interfaces = any(
                                op.get('kind') == 'coupled-compute' or op.get('layout_mutable')
                                or ('shared' in rules and op['name'] == 'ttg.local_alloc')
                                for op in catalog['operations'])
                            if source.stage == 'ttir' and late_interfaces:
                                stages.append((True, 'identity'))
                        if late_pipeline and structural_mode == 'identity':
                            modes = tuple(result.get('structural_modes', ()))
                            if any(mode.partition('@')[0] not in SHARED_RECIPES for mode in modes):
                                raise ContractError('Unexpected late structural interface')
                            if 'shared' in rules:
                                stages.extend((True, mode) for mode in modes)
                        if result.get('structural_analysis_error'):
                            self.report['discovery_complete'] = False
                            self.report['diagnostics'].append({'source_id': source.id, 'num_warps': wave,
                                'status': 'structural_analysis_failed', 'reason': result['structural_analysis_error']})
                        sensitive = [op['id'] for op in catalog['operations']
                                     if op['name'] in {'tt.elementwise_inline_asm', 'gpu.thread_id',
                                                       'gpu.lane_id', 'gpu.subgroup_id'}]
                        if wave == original and not late_pipeline and structural_mode == 'identity':
                            if result.get('candidate_normalization_supported'):
                                self.trial_policy.observe(source, catalog)
                            if single_call:
                                matrix_wave_tiles = single_matrix_wave_tiles(catalog)
                                expansion = loop_expansion(catalog)
                            if 'wave' in rules and repeated_atomic_loops(catalog):
                                # Cutting several wave bits at once multiplies
                                # private update work in every serial stage.
                                # Keep the smaller adjacent launch as a control.
                                minimum_wave_count = max(1, original // 2)
                                self.report['diagnostics'].append({'source_id': source.id,
                                    'status': 'topology_atomic_loop_pressure', 'num_warps': original,
                                    'omitted_topologies': [n for n in topologies if n < minimum_wave_count]})
                            tensor_choices = any(port.get('tensor') for op in catalog['operations']
                                                 for port in (*op.get('operands', ()), *op.get('results', ())))
                            encoded_fixed = source.stage == 'ttgir' and not result.get('encoded_topology_retargetable')
                            if sensitive or not tensor_choices or encoded_fixed:
                                fixed_topology_reason = ('physical-thread-sensitive operation' if sensitive else
                                    'kernel has no tensor layout decisions' if not tensor_choices else
                                    'encoded snapshot has no proved topology transformation')
                                self.report['diagnostics'].append({'source_id': source.id,
                                    'status': 'fixed_topology', 'num_warps': original,
                                    'reason': fixed_topology_reason,
                                    'omitted_topologies': [n for n in self.limits.topologies if n != original]})
                        if wave != original and sensitive:
                            # Inline assembly may observe physical lane/warp IDs.
                            # Keep its original topology; no semantic proof permits
                            # treating a successful lowering as a topology proof.
                            self.report['diagnostics'].append({'source_id':source.id,'num_warps':wave,
                                'status':'unsupported_topology','operations':sensitive,
                                'reason':'physical-thread-sensitive inline assembly retains original topology'})
                            continue
                        domains = {(item['operation'], item['side'], item['index']): item['encodings']
                                   for item in raw['port_domains']}
                        closure = LayoutClosure(domains, tuple(raw['local_configurations']), raw['truncated'],
                                                raw['requests'], raw['unsupported_boundaries'])
                        memo = InferenceMemo(lambda *args: (_ for _ in ()).throw(ValueError('Outside frozen closure')))
                        memo.cache = {tuple(entry[0]): raw['local_configurations'][entry[1]]
                                      for entry in result['inference_requests']}
                        memo.errors = {tuple(key): reason for key, reason in result.get('inference_rejections', ())}
                        context = SimpleNamespace(source_identity=call_hash(source), catalog=catalog,
                            options=SimpleNamespace(num_warps=wave), compilation_identity=result['compilation_identity'],
                            late_pipeline=late_pipeline, structural_mode=structural_mode,
                            verification_supported=result.get('materialization_verification_supported', False),
                            normalization_supported=result.get('candidate_normalization_supported', False),
                            worker_pid=result.get('worker_pid'),
                            sparse_verification=result.get('sparse_verification', False))
                        self.report['native_verification_complete'] &= context.verification_supported
                        self.report['final_layout_verification_complete'] &= context.normalization_supported
                        if result.get('reuse_shared_closure'):
                            space = copy.copy(snapshot.space)
                            space.catalog = catalog
                            space.recipe_aliases, space.specification_rules, space.specification_intents = {}, {}, {}
                            space.statistics, space.rejection_reasons, space.template_variants = {}, {}, set()
                            space.facts = copy.copy(snapshot.space.facts)
                            space.facts.events = []
                        else:
                            space = candidate_space_from_catalog(catalog, closure, memo,
                                late_pipeline=late_pipeline, deadline=self.deadline)
                            if result.get('shared_snapshot_key'):
                                snapshot = SharedVariants(space, self.structure_stats)
                        context.shared = snapshot if result.get('shared_snapshot_key') else None
                        if wave == original and not late_pipeline and structural_mode == 'identity':
                            if single_call:
                                expansion = expansion or matrix_reduction_expansion(space)
                        if (wave == original and structural_mode == 'identity' and 'wave' in rules
                                and not fixed_topology_reason and source.stage == 'ttir'
                                and source.options.get('num_ctas', 1) == 1):
                            for row in propose_wave_layouts(catalog, topologies, domains):
                                if row['num_warps'] != original:
                                    wave_requests.setdefault((late_pipeline, row['num_warps']), []).append(row)
                        context.baseline = space.baseline
                        discovered[source.id].append((space, context, options))
                        self.report['discovery_complete'] &= not closure.truncated
                        self.report['diagnostics'].append({'source_id': source.id, 'num_warps': wave,
                            'status': 'discovered', 'closure_requests': closure.requests,
                            'heuristics': ({'reused': True} if result.get('reuse_shared_closure')
                                           else result.get('heuristics', {})),
                            'worker_phases': result.get('worker_phases', {}),
                            'observable_state_proof': result.get('observable_state_proof'),
                            'structural_mode': structural_mode,
                            'structural_modes_available': result.get('structural_modes', []),
                            'closure_truncated': closure.truncated, 'affected_operations': space.affected_operations,
                            'source_roots': len(space.roots), 'late_pipeline': late_pipeline, 'cartesian_enumeration': False})
                        if result.get('original'):
                            record = result['original']
                            from .serde import kernel_plan_from_dict
                            variant = CandidateVariant(kernel_plan_from_dict(record['plan']), record['specification'],
                                source, options, 'original-pipeline', True,
                                native_verification=record.get('native_verification'))
                            self.originals[source.id] = variant
                    except Exception as error:
                        if self.workspace is not None and self.workspace.staged and storage_full(error):
                            raise
                        self.report['discovery_complete'] = False
                        self.report['diagnostics'].append({'source_id': source.id, 'num_warps': wave,
                            'structural_mode': structural_mode,
                            'status': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
                        if wave == original and not late_pipeline and structural_mode == 'identity':
                            self.report['status'] = 'failed'; self._save()
                            self.workers.close()
                            raise
                if fixed_topology_reason:
                    break
            self.spaces[source.id] = discovered[source.id]
            bind_late_contexts(discovered[source.id], source.id)
            for wave in {options['num_warps'] for _, _, options in discovered[source.id]}:
                contexts = [(space, context) for space, context, options in discovered[source.id]
                            if options['num_warps'] == wave]
                chains = [space for space, _ in contexts if space.catalog.get('structural_mode') == 'chains'
                          and space.catalog.get('structural_proof', {}).get('groups')]
                if chains and not any(space.late_matrix_available for space, _ in contexts):
                    # Native has proved the reads-before-writes, independent
                    # chain batching and padding contract. Choose that graph
                    # normal form BEFORE layout experiments; the mandatory
                    # original pipeline remains an explicit complete plan.
                    for space, context in contexts:
                        space.canonical_structural_mode = 'chains'
                    self.report['structural_source_normalizations'].append(dict(
                        source_id=source.id, num_warps=wave, canonical_mode='chains',
                        proof=chains[0].catalog['structural_proof'],
                        omitted_modes=sorted({context.structural_mode for _, context in contexts
                                              if context.structural_mode != 'chains'})))
        shared_sources = {src for src, spaces in discovered.items()
                          if any(ctx.structural_mode.startswith('shared-') for _, ctx, _ in spaces)}
        shared_calls = sum(src.id in shared_sources for src in sources.values()) > 1
        for src, spaces in discovered.items():
            originals = {(ctx.late_pipeline, ctx.structural_mode): space for space, ctx, opts in spaces
                         if opts['num_warps'] == space.original_wave}
            for space, ctx, opts in spaces:
                space.scope = ActionScope(space, originals.get((ctx.late_pipeline, ctx.structural_mode)),
                                          shared_calls=shared_calls, has_shared=src in shared_sources)
                self.trial_policy.scope(space, True, self._budget)
        self._save()
        self._discovered = True

    @staticmethod
    def _request(source, options, phase, **extra):
        return {'schema': 'hcu-candidate-worker.v1', 'phase': phase,
                'source': str(source.ttir.resolve()), 'source_sha256': call_hash(source),
                'options': options,
                **({'source_stage': source.stage} if getattr(source, 'stage', 'ttir') != 'ttir' else {}), **extra}

    def close(self):
        self.workers.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()

    def _save(self):
        if not hasattr(self, '_save_lock'): self._save_lock = threading.RLock()
        with self._save_lock:
            for plan_id in sorted(self._pending_kernel_origins):
                self._write_kernel_plan(self.variants[plan_id])
                self._pending_kernel_origins.discard(plan_id)
            self.report['rule_statistics'] = [
                {'source_id': source, 'num_warps': options['num_warps'],
                 'structural_mode': getattr(context, 'structural_mode', 'identity'),
                 'late_pipeline': space.late_pipeline, **space.statistics,
                 'finite_template_variants': {kind.value: sum(v.kind == kind for v in space.template_variants)
                                               for kind in TemplateKind},
                 'propagation_rejection_reasons': dict(space.rejection_reasons)}
                for source, spaces in getattr(self, 'spaces', {}).items()
                for space, context, options in spaces]
            self.report['structure_admission'] = dict(self.structure_stats)
            self.report['physical_omissions'] = dict(self.trial_policy.omissions)
            batches = self.report['native_verification_batches']
            self.report['construction'] = dict(
                native_inference_calls=sum(d.get('heuristics', {}).get('native_inference_calls', 0)
                                           for d in self.report['diagnostics']),
                propagations=sum(row.get('propagations', 0) for row in self.report['rule_statistics']),
                specification_proposals=sum(row.get('specification_proposals', 0)
                                            for row in self.report['rule_statistics']),
                native_verification_dispatch_seconds=sum(row.get('dispatch_seconds') or 0 for row in batches),
                prepropagation_omissions=sum(sum(row.get('prepropagation_omissions', {}).values())
                    for row in self.report['rule_statistics']),
                verified_kernel_plans=self.report['generated_kernel_plans'])
            write_record(self.directory / 'report.json', self.report)
            if not self.exhausted and not self.report['enumeration_exhausted']:
                return
            write_record(self.directory / 'recipe-aliases.json',
                         {key: sorted(value) for key, value in self.recipe_aliases.items()})
            write_record(self.directory / 'intent-index.json', {
                key: {'canonical_plan_id': self.canonical_plan_ids.get(key), 'recipes': sorted(value)}
                for key, value in self.intent_recipes.items()}, compact=True)
            write_record(self.directory / 'operator-aliases.json', self.operator_aliases, compact=True)
            write_record(self.directory / 'typed-occurrences.json', [dict(occ.record(),
                canonical_plan_id=self.canonical_plan_ids.get(occ.plan_id)) for occ in self.plan_occurrences], compact=True)
            write_record(self.directory / 'ownership.json', [space.facts.record()
                for spaces in getattr(self, 'spaces', {}).values() for space, _, _ in spaces], compact=True)
            write_record(self.directory / 'source-intents.json', [dict(source_id=source,
                num_warps=options['num_warps'], representation=context.structural_mode,
                snapshot='late' if space.late_pipeline else 'early',
                sources=[asdict(intent) for intent in sorted(space.source_descriptors.values(), key=repr)],
                independent_roots=[list(root) for root in space.source_intents])
                for source, spaces in getattr(self, 'spaces', {}).items()
                for space, context, options in spaces], compact=True)
            write_record(self.directory / 'preclosure-source-omissions.json', [dict(source_id=source,
                num_warps=options['num_warps'], representation=context.structural_mode,
                snapshot='late' if space.late_pipeline else 'early',
                claims=space.catalog.get('candidate_owner_claims', ()),
                omitted=space.catalog.get('preclosure_source_omissions', ()))
                for source, spaces in getattr(self, 'spaces', {}).items()
                for space, context, options in spaces], compact=True)

    def _progress(self, stage, *, space=None):
        now = time.monotonic()
        if stage == self._progress_stage and now - self._progress_updated < 5:
            return
        workspace = getattr(self, 'workspace', None)
        if workspace is not None:
            workspace.check_capacity()
        self._progress_stage, self._progress_updated = stage, now
        record = {'stage': stage, 'elapsed_seconds': now - self._progress_started,
                  'generated_kernel_plans': self.report['generated_kernel_plans'],
                  'generated_operator_plans': self.report['generated_operator_plans']}
        if space is not None:
            record['num_warps'] = space.baseline['num_warps']
            record['structural_mode'] = space.catalog.get('structural_mode', 'identity')
            record['proposals'] = {key:space.statistics.get(key, 0) for key in (
                'specification_proposals', 'equivalent_specifications', 'propagation_rejections')}
        write_record(self.directory / 'coordinator-progress.json', record)

    def _budget(self):
        if time.monotonic() >= self.deadline:
            self.report['status'] = 'incomplete'; self._save()
            raise CandidateBudgetExceeded('Candidate enumeration is incomplete: wall-time budget exhausted')

    def _accept_origin(self, plan_id, representative, attribution):
        if self.rule_ledger.accept(plan_id, representative, attribution):
            self._pending_kernel_origins.add(representative)

    def _write_kernel_plan(self, variant):
        record = pack_candidate_record(variant.plan, variant.specification,
            source=str(variant.source.ttir), options=variant.options,
            **({'source_stage': variant.source.stage} if variant.source.stage != 'ttir' else {}),
            family=variant.family, original_pipeline=variant.original_pipeline,
            late_pipeline=variant.late_pipeline, structural_mode=variant.structural_mode,
            native_verification=variant.native_verification,
            rule_attribution=self.rule_ledger.kernel(variant.plan.id).record(),
            stage='generated', gpu_execution=False)
        key = variant.plan.id
        edit = self.trial_policy.edits.get(key) or describe(variant)
        self.trial_policy.edits[key] = replace(edit, order=assignment_order(record) or edit.order)
        write_record(self.directory / 'plans' / (key + '.json'), record, compact=True)

    def _publish(self, variant):
        self.recipe_aliases.setdefault(variant.plan.id, set()).add(variant.family)
        if variant.plan.id not in self.variants:
            self.variants[variant.plan.id] = variant
            self._write_kernel_plan(variant)
            self._pending_kernel_origins.discard(variant.plan.id)
            self.report['generated_kernel_plans'] += 1
        return variant.plan

    def _context_variants(self, source, space, context, options, *, specifications=None, controls=None):
        canonical = getattr(space, 'canonical_structural_mode', None)
        if canonical is not None and context.structural_mode != canonical:
            return
        variants = {}
        stream = specifications
        if stream is None:
            shared = getattr(context, 'shared', None)
            stream = shared.specifications(space, context.structural_mode) if shared else space.iter_specifications()
        for spec, family in stream:
            self._budget()
            self._progress('kernel-plan-construction', space=space)
            plan = _typed_plan(context, spec)
            key = space.physical.specification_identity(spec)
            self.intent_recipes[plan.id] = set(self.intent_recipes.get(plan.id, ())) | set(space.recipe_aliases[key])
            self.typed_intents[plan.id] = set(self.typed_intents.get(plan.id, ())) | set(
                space.specification_intents[key])
            if plan.id not in variants:
                if len(self.graph.calls) > 1:
                    self.interface_changes[plan.id] = changed_interfaces(
                        space.catalog, spec, space.baseline, space.physical,
                        retargeted=options['num_warps'] != source.options.get('num_warps', 4))
                variants[plan.id] = (CandidateVariant(plan, spec, source, options, family,
                    late_pipeline=getattr(context, 'late_pipeline', False),
                    structural_mode=getattr(context, 'structural_mode', 'identity')), key)
        # A later specification can add aliases to an earlier representative.
        rule_index = getattr(space, 'specification_rules', {})
        for plan_id, (variant, key) in variants.items():
            self._refresh_variant_intents(plan_id, space, key)
            variants[plan_id] = (replace(variant, rule_attribution=rule_index.get(key)), key)
        known = self._source_seen.get(source.id, ())
        for plan_id in tuple(variants):
            if plan_id in known:
                variant, _ = variants.pop(plan_id)
                yield variant, self.canonical_plan_ids.get(plan_id) is not None
        pending = {}
        if getattr(context, 'normalization_supported', False):
            self.trial_policy.snapshot(space.catalog, space.physical)
        for key, (v, _) in variants.items():
            self._budget()
            if (getattr(context, 'normalization_supported', False)
                    and not self.trial_policy.prepare(space.catalog, v, space.baseline)):
                # The original pipeline is emitted separately. These are
                # policy omissions before verification, never native failures.
                self.structure_stats['resource:preverification-skipped'] += 1
                if len(self.graph.calls) == 1:
                    self.recipe_aliases.pop(key, None)
                    self.typed_intents.pop(key, None)
                    self.intent_recipes.pop(key, None)
                continue
            pending[key] = v
        if len(self.graph.calls) > 1 and len(pending) != len(variants):
            # Cross-call templates zip raw slots, including rejected slots.
            # Batch only the admitted entries. Reinsert omitted slots in
            # their original order so no later pair silently slides forward.
            checked = self._verify_pending(source, context, options, pending)
            for key, (variant, _) in variants.items():
                item = next(checked) if key in pending else (variant, None)
                if item is not None:
                    yield item
            return
        trials = list(self._verification_trials(pending, space, context, controls))
        held = {key for _, _, optional in trials for key in optional}
        first = {k: v for k, v in pending.items() if k not in held} if held else pending
        verified = self._verify_pending(source, context, options, first)
        if getattr(context, 'shared', None) is not None and context.structural_mode == 'shared-interfaces':
            # Collect global proofs before narrower streams advance. Still
            # yield results in the original interleaved order for composition.
            verified = tuple(verified)
            rejected = {item[0].plan.id for item in verified if item and not item[1]}
            if held and all(required & rejected for _, required, _ in trials):
                # Every cover already lost a witness. Its fallback can also
                # supply empty-factory proofs before the first root trial.
                for reason, _, optional in trials:
                    self.structure_stats[reason + ':fallback'] += len(optional)
                retry = {k: v for k, v in pending.items() if k in held}
                verified += tuple(self._verify_pending(source, context, options, retry))
                held.clear()
        for item in verified:
            if item is not None:
                yield item
        if not held:
            return
        # _source_plans records each yielded receipt before resuming this
        # stream. An alias can lose its original pins during canonicalization.
        for reason, required, optional in trials:
            self._budget()
            if any(self.canonical_plan_ids.get(k) != k or
                   not (self.variants[k].native_verification or {}).get('final_layout_verified')
                   for k in required):
                held.difference_update(optional)
                self.structure_stats[reason + ':fallback'] += len(optional)
            else:
                self.structure_stats[reason + ':avoided'] += len(optional)
        for key in held:
            self.recipe_aliases.pop(key, None)
            self.typed_intents.pop(key, None)
            self.intent_recipes.pop(key, None)
        retry = {k: v for k, v in pending.items() if k not in first and k not in held}
        for item in self._verify_pending(source, context, options, retry):
            if item is not None:
                yield item

    def _verification_trials(self, pending, space, context, controls):
        if (len(self.graph.calls) != 1 or
                not getattr(context, 'normalization_supported', False)):
            return
        if controls and context.shared is not None:
            yield from shared_trials(pending, self.recipe_aliases, context.shared, controls, self._budget)
        else:
            covered = set()
            if not space.late_pipeline and context.structural_mode == 'identity':
                for required, optional in handoff_trials(
                        pending, self.recipe_aliases, self.typed_intents, space.graph, self._budget):
                    covered.update(required | optional)
                    yield 'handoff:dense-pairing', required, optional
            remaining = (k for k in pending if k not in covered)
            yield from self.trial_policy.local_trials(remaining, self._budget)

    def _verify_pending(self, source, context, options, pending):
        if not getattr(context, 'verification_supported', False):
            self.report['native_verification_complete'] = False
            yield from ((variant, True) for variant in pending.values())
            return
        stream = iter(pending.values())
        while batch := {variant.plan.id: variant for variant in islice(stream, 4)}:
            checked = {}
            shared = getattr(context, 'shared', None)
            if shared is not None and context.structural_mode.startswith('shared-interfaces@'):
                for key, variant in batch.items():
                    proof = shared.empty_factories.get(assignment_key(variant.plan))
                    if proof is None:
                        continue
                    # Keep the logical rejection and its raw slot, even on a
                    # multi-call graph. Only the native dispatch is elided.
                    checked[key] = variant, False
                    self.structure_stats['shared:empty-factory:avoided'] += 1
                    self.report['preverification_candidates'] += 1
                    self.report['native_rejected_candidates'].append(dict(
                        plan_id=key, source_id=source.id, num_warps=options['num_warps'],
                        status='rejected', execution_status='completed', error_type='EmptySharedFactory',
                        reason='No private LDS descriptor changed', proved_by=proof))
            needed = {k: v for k, v in batch.items() if k not in checked}
            if needed:
                for v, accepted in self._verify_native_batch(source, context, options, needed):
                    checked[v.plan.id] = v, accepted
            # Keep a hole for interrupted tasks, distinct from native rejection.
            for key in batch:
                yield checked.get(key)

    def _verify_native_batch(self, source, context, options, batch):
        try:
            self._budget()
            if getattr(context, 'sparse_verification', False):
                items = [dict(plan_id=v.plan.id, delta=verification_delta(context.baseline, v.specification))
                         for v in batch.values()]
            else:
                items = [dict(plan_id=v.plan.id, record=pack_candidate_record(v.plan, v.specification))
                         for v in batch.values()]
            result = self.workers.run(self._request(source, options, 'verify-materializations',
                late_pipeline=getattr(context, 'late_pipeline', False),
                structural_mode=getattr(context, 'structural_mode', 'identity'),
                preferred_worker_pid=getattr(context, 'worker_pid', None),
                verification_root=str(self.directory / 'verified-materializations'),
                candidates=items))
            rows = result['verification']
            if result.get('shared_input_reuses'):
                self.structure_stats['shared:input-reused'] += result['shared_input_reuses']
            self.report['native_verification_batches'].append(dict(
                source_id=source.id, num_warps=options['num_warps'],
                structural_mode=getattr(context, 'structural_mode', 'identity'),
                late_pipeline=getattr(context, 'late_pipeline', False),
                candidates=len(rows), timings=result.get('verification_timings', {}),
                dispatch_seconds=result.get('dispatch_elapsed_seconds'),
                worker_cpu_seconds=result.get('worker_cpu_seconds'),
                response_bytes=result.get('response_bytes'),
                request_bytes=result.get('request_bytes'), snapshot_counts=result.get('snapshot_counts')))
            if len(rows) != len(batch) or {row['plan_id'] for row in rows} != set(batch):
                raise ContractError('Native verification omitted a generated candidate')
            self.report['preverification_candidates'] += len(rows)
            verified = []
            for row in rows:
                if row['status'] == 'accepted':
                    self.report['final_layout_verification_complete'] &= row.get('final_layout_verified', False)
                    variant = replace(batch[row['plan_id']], native_verification=row)
                    self.report['native_accepted_candidates'] += 1
                    verified.append((variant, True))
                elif row['status'] == 'unfinished':
                    self.report['discovery_complete'] = False
                    self.report['native_verification_complete'] = False
                    self.report['final_layout_verification_complete'] = False
                    self.report['diagnostics'].append(dict(row, source_id=source.id))
                elif row['status'] == 'rejected':
                    if (getattr(context, 'shared', None) is not None
                            and context.structural_mode == 'shared-interfaces'
                            and row.get('execution_status') == 'completed' and row.get('empty_shared_factory')):
                        plan = batch[row['plan_id']].plan
                        context.shared.empty_factories[assignment_key(plan)] = plan.id
                    self.report['native_rejected_candidates'].append(dict(row,
                        source_id=source.id, num_warps=options['num_warps']))
                    verified.append((batch[row['plan_id']], False))
                else:
                    raise ContractError('Unknown native verification outcome')
            return verified
        except BaseException:
            self.workers.close()
            raise

    def _refresh_variant_intents(self, plan_id, space, key):
        # iter_specifications can discover equivalent aliases after yielding
        # their representative. Freeze only after refreshing its live sets.
        self.intent_recipes[plan_id] = frozenset(self.intent_recipes.get(plan_id, ())) | frozenset(
            space.recipe_aliases.get(key, ()))
        self.typed_intents[plan_id] = frozenset(self.typed_intents.get(plan_id, ())) | frozenset(
            space.specification_intents.get(key, ()))
        self.recipe_aliases.setdefault(plan_id, set()).update(self.intent_recipes[plan_id])

    def _record_variant(self, source, variant, accepted, *, compose=True):
        """Preserve raw semantic occurrences while reusing Native certificates."""
        plan = variant.plan
        seen = self._source_seen.setdefault(source.id, set())
        materializations = self._source_materializations.setdefault(source.id, MaterializationIndex())
        already_seen = plan.id in seen
        if not already_seen:
            seen.add(plan.id)
            if compose:
                self.raw_intents.setdefault(source.id, []).append(plan)
            self.canonical_plan_ids[plan.id] = None
        recorded = self._recorded_intents.setdefault(plan.id, set())
        for intent in sorted(self.typed_intents.get(plan.id, ()), key=repr):
            if intent in recorded: continue
            recorded.add(intent)
            outcome = Outcome.ACCEPTED if accepted else Outcome.NATIVE_REJECTED
            if accepted is None:
                outcome = Outcome.POLICY_OMITTED
            self.plan_occurrences.append(PlanOccurrence(plan.id, intent, outcome,
                aliases=tuple(sorted(self.intent_recipes.get(plan.id, ())))))
        if already_seen:
            aliases = tuple(sorted(self.intent_recipes.get(plan.id, ())))
            for index, occurrence in enumerate(self.plan_occurrences):
                if occurrence.plan_id == plan.id and occurrence.aliases != aliases:
                    self.plan_occurrences[index] = replace(occurrence, aliases=aliases)
            representative = self.canonical_plan_ids.get(plan.id)
            if representative is not None:
                self.recipe_aliases.setdefault(representative, set()).update(self.intent_recipes.get(plan.id, ()))
                if accepted:
                    self._accept_origin(plan.id, representative, variant.rule_attribution)
            return representative
        if not accepted: return None
        if variant.native_verification is not None:
            representative = materializations.find_or_add(plan.id, variant.native_verification)
            if representative is not None:
                self.recipe_aliases[representative].update(self.recipe_aliases[plan.id])
                self.canonical_plan_ids[plan.id] = representative
                self._accept_origin(plan.id, representative, variant.rule_attribution)
                alias = pack_candidate_record(plan, variant.specification,
                    representative=representative, family=variant.family,
                    source=str(variant.source.ttir), options=variant.options,
                    source_stage=variant.source.stage, original_pipeline=variant.original_pipeline,
                    late_pipeline=variant.late_pipeline, structural_mode=variant.structural_mode,
                    native_verification=variant.native_verification,
                    rule_attribution=(variant.rule_attribution or RuleAttribution.only(Rule.UNCLASSIFIED)).record(),
                    stage='verified-equivalent-source', gpu_execution=False)
                alias_path = self.directory / 'equivalent-plans' / (plan.id + '.json')
                write_record(alias_path, alias, compact=True)
                self.report['native_equivalent_candidates'].append(dict(
                    plan_id=plan.id, representative=representative, equivalent_plan_record=str(alias_path),
                    materialized_sha256=variant.native_verification['materialized_sha256'],
                    canonical_sha256=variant.native_verification.get('canonical_sha256'),
                    equivalence_sha256=variant.native_verification.get('equivalence_sha256'),
                    native_verification=variant.native_verification,
                    proof='exact complete verified final semantic IR, typed codegen metadata/ABI and continuation; debug provenance retained separately'
                          if variant.native_verification.get('canonical_ttgir') else
                          'exact complete native IR bytes, codegen context and continuation'))
                return representative
        self.canonical_plan_ids[plan.id] = plan.id
        self._accept_origin(plan.id, plan.id, variant.rule_attribution)
        self._publish(variant)
        return plan.id

    def _source_plans(self, source, *, original_only=False):
        self._budget()
        if call_hash(source) != self.source_digests[source.ttir]:
            raise ContractError('Kernel source changed after candidate discovery')
        if source.id in self.exhausted:
            if original_only and source.id in self.originals:
                yield self.originals[source.id].plan
                return
            yielded = set()
            for raw in self.raw_intents.get(source.id, ()):
                self._budget()
                representative = self.canonical_plan_ids.get(raw.id)
                if representative is not None and representative not in yielded:
                    yielded.add(representative)
                    yield self.variants[representative].plan
            return
        seen = self._source_seen.setdefault(source.id, set())
        self.raw_intents.setdefault(source.id, [])
        materializations = self._source_materializations.setdefault(source.id, MaterializationIndex())
        if source.id in self.originals:
            variant = self.originals[source.id]
            if variant.plan.id not in seen:
                seen.add(variant.plan.id)
                self.intent_recipes[variant.plan.id] = frozenset(('original-pipeline',))
                original_intent = TemplateIntent(VariantKey(TemplateKind.BASELINE, 'original-pipeline'), BoundaryContract(closed=True))
                self.typed_intents[variant.plan.id] = frozenset((original_intent,))
                self._recorded_intents.setdefault(variant.plan.id, set()).add(original_intent)
                self.plan_occurrences.append(PlanOccurrence(variant.plan.id, original_intent, Outcome.ACCEPTED,
                    variant.plan.id, ('original-pipeline',)))
                self.raw_intents[source.id].append(variant.plan)
                self.canonical_plan_ids[variant.plan.id] = variant.plan.id
                self._accept_origin(variant.plan.id, variant.plan.id,
                    RuleAttribution.only(Rule.ORIGINAL_BASELINE).trace(Rule.ORIGINAL_BASELINE, 'original-pipeline'))
                if variant.native_verification is not None:
                    materializations.find_or_add(variant.plan.id, variant.native_verification)
                    self.report['preverification_candidates'] += 1
                    self.report['native_accepted_candidates'] += 1
                    self.report['final_layout_verification_complete'] &= variant.native_verification.get('final_layout_verified', False)
                else:
                    self.report['native_verification_complete'] = False
                    self.report['final_layout_verification_complete'] = False
                yield self._publish(variant)
            if original_only:
                self.exhausted.add(source.id)
                self._save()
                return
        try:
            for contexts, controls in self._verification_stages(source):
                streams = deque((space, self._context_variants(source, space, context, options, controls=controls))
                                for space, context, options in contexts)
                while streams:
                    self._budget()
                    space, stream = streams.popleft()
                    self._progress('kernel-plan-construction', space=space)
                    try: variant, accepted = next(stream)
                    except StopIteration: continue
                    streams.append((space, stream))
                    fresh = variant.plan.id not in seen
                    representative = self._record_variant(source, variant, accepted)
                    if fresh and representative == variant.plan.id:
                        yield self.variants[representative].plan
            self.exhausted.add(source.id)
        finally:
            self._save()

    def _verification_stages(self, source):
        # Multi-call composition depends on the original raw slot order,
        # including rejected slots. Restrict early factoring to single calls.
        primary, descriptors = [], []
        for row in self.spaces[source.id]:
            _, context, _ = row
            if (len(self.graph.calls) == 1 and getattr(context, 'shared', None) is not None
                    and context.structural_mode.startswith('shared-')):
                descriptors.append(row)
            else:
                primary.append(row)
        yield primary, None
        if descriptors:
            controls = identity_controls(self.variants.values(), source.options.get('num_warps', 4),
                                         self.recipe_aliases, self._budget)
            yield descriptors, controls

    def iter_kernel_plans(self, call_id=None):
        self.discover()
        if call_id is not None:
            if call_id not in self.sources: raise ContractError('Unknown kernel occurrence')
            try:
                yield from self._source_plans(self.sources[call_id])
            finally:
                self._save()
            return
        unique = {source.id: source for source in self.sources.values()}
        streams = deque(iter(self._source_plans(source)) for source in unique.values())
        try:
            while streams:
                stream = streams.popleft()
                try: plan = next(stream)
                except StopIteration: continue
                streams.append(stream); yield plan
        finally: self._save()

    def operator_rule_attribution(self, plan_id):
        return self.rule_ledger.operator(plan_id).record()

    def operator_rule_summary(self, plan_ids):
        return self.rule_ledger.summary(plan_ids)

    def _write_operator_plan(self, plan, attribution):
        path = self.directory / 'operator-plans' / (plan.id + '.json')
        first_write = not path.exists()
        write_record(path, {'plan': asdict(plan), 'stage': 'generated', 'gpu_execution': False,
                            'rule_attribution': attribution.record()})
        if first_write:
            self.report['generated_operator_plans'] += 1

    def _deferred_singletons(self, source, domain, baseline_id):
        representatives = dict.fromkeys(self.canonical_plan_ids[p.id] for p in domain)
        variants = (self.variants[key] for key in representatives if key is not None and key != baseline_id)
        snapshots = {(options['num_warps'], context.structural_mode): context.shared
                     for _, context, options in self.spaces.get(source.id, ())
                     if getattr(context, 'shared', None) is not None}
        return deferred_singletons(variants, source.options.get('num_warps', 4),
                                   self.recipe_aliases, self.typed_intents, self._budget,
                                   reduce_dense_handoffs=True,
                                   shared_snapshots=snapshots)

    def iter_operator_plans(self):
        self.discover()
        self.report.update(policy_complete=False, enumeration_exhausted=False,
                           raw_operator_proposals=0, equivalent_operator_proposals=0,
                           operator_source_policy_omissions=[])
        self.operator_aliases = {}
        self.deferred_operator_plans = ()
        calls = tuple(self.graph.calls)
        composed = {}
        published_rules = {}
        try:
            source_domains = {}
            source_ids = {call.id: self.sources[call.id].id for call in calls}
            catalogs = {}
            for call in calls:
                source = self.sources[call.id]
                if source.id not in source_domains:
                    tuple(self._source_plans(source))
                    source_domains[source.id] = tuple(self.raw_intents[source.id])
                for space, context, options in self.spaces[source.id]:
                    if options['num_warps'] == source.options.get('num_warps', 4) and \
                            not context.late_pipeline and context.structural_mode == 'identity':
                        catalogs[call.id] = space.catalog
                        break
            domains = {call.id: source_domains[source_ids[call.id]] for call in calls}
            if not all(domains.values()):
                raise ContractError('Missing verified planning baseline')
            baseline = {call.id: domains[call.id][0] for call in calls}
            baseline_ids = tuple(self.canonical_plan_ids[baseline[call.id].id] for call in calls)
            kernel_plans = {key: value.plan for key, value in self.variants.items()}
            baseline_by_call = dict(zip((call.id for call in calls), baseline_ids))
            order = {call.id: i for i, call in enumerate(calls)}
            deferred, omitted = {}, {}
            origins = defaultdict(list)
            edits = self.trial_policy.edits
            domain = SearchDomain(edits, self._budget, compact=True)
            available = defaultdict(dict)
            for pins in assignments_stream(self.graph, domains, catalogs, source_ids, self.interface_changes,
                                           self.typed_intents, self.canonical_plan_ids, self._budget):
                self._budget()
                self._progress('operator-intent-analysis')
                self.report['raw_operator_proposals'] += 1
                raw = {name: plan.id for name, plan in pins}
                sparse = tuple((name, self.canonical_plan_ids[raw[name]]) for name in sorted(raw, key=order.get)
                               if self.canonical_plan_ids[raw[name]] != baseline_by_call[name])
                if sparse in origins:
                    origins[sparse].append(raw)
                    self.report['equivalent_operator_proposals'] += 1
                    continue
                origins[sparse].append(raw)
                if not sparse:
                    # Preserve the independently usable B0 prefix on timeout.
                    plan = OperatorPlan(self.graph.id, tuple(baseline_by_call.items()))
                    plan.validate(self.graph, kernel_plans)
                    composed[()] = plan
                    self.rule_ledger.emit(plan.id, (), baseline_representatives=baseline_ids)
                    attribution = self.rule_ledger.operator(plan.id)
                    self._write_operator_plan(plan, attribution)
                    published_rules[plan.id] = attribution
                    yield plan
                    continue
                name, key = sparse[0]
                if len(sparse) == 1:
                    if (self.variants[key].native_verification or {}).get('final_layout_verified'):
                        available[name][key] = None
                    source_id = source_ids[name]
                    if source_id not in deferred:
                        deferred[source_id] = self._deferred_singletons(
                            self.sources[name], domains[name], baseline_by_call[name])
                    reason = deferred[source_id].get(key)
                    if reason:
                        omitted[sparse] = reason
                        continue
                    domain.add(Axis(name), (key,))
                else:
                    # The typed stream includes repeated bindings, aligned
                    # collective/matrix slots and proved producer-reader edges.
                    relation = 'chain' if len(sparse) > 2 else (
                        'binding' if len({source_ids[c] for c, _ in sparse}) == 1 else 'storage')
                    domain.add(Axis(name, sparse[1:], relation), (key,))
            sites = None
            if len(available) > 1:
                sites = interface_sweeps(domain, self.graph, available, catalogs, source_ids)
            selected, analysis = domain.solve(order)
            if sites is not None:
                trials = JointTrials(domain, self.graph, available, order, origins, sites)
                selected = trials.solve(selected, analysis)
                # A direct control may restore an otherwise deferred singleton.
                for sparse in selected:
                    omitted.pop(sparse, None)
            self.report['search_domain'] = analysis
            self.operator_aliases[composed[()].id] = [list(raw.items()) for raw in origins[()]]
            for sparse in origins:
                if sparse and sparse not in selected:
                    omitted.setdefault(sparse, 'region:covered-direction')
            for sparse, reason in omitted.items():
                self.report['operator_source_policy_omissions'].append(dict(
                    substitutions=sparse, reason=reason, aliases=[list(raw.items()) for raw in origins[sparse]]))
            additions = 0
            for sparse in selected:
                self._budget()
                # Only the solved intents become complete operator assignments.
                plan = OperatorPlan(self.graph.id, tuple((baseline_by_call | dict(sparse)).items()))
                plan.validate(self.graph, kernel_plans)
                composed[sparse] = plan
                paths = origins.get(sparse)
                if not paths:
                    paths = [dict(sparse)]
                    additions += 1
                self.operator_aliases[plan.id] = [list(raw.items()) for raw in paths]
                rule = Rule.COMPOSITION if len(sparse) > 1 else None
                for raw in paths:
                    self.rule_ledger.emit(plan.id, tuple((raw[c], rep) for c, rep in sparse), rule,
                                          baseline_representatives=baseline_ids)
            self.report['raw_operator_proposals'] += additions
            analysis['interface_additions'] = additions
            ordered = scoring_order(composed, edits)
            limit = DOMAIN_SIZE
            total = len(composed)
            self.report['operator_admission'] = dict(before=total + len(omitted), eligible=total,
                deferred=len(omitted), by_reason=dict(Counter(omitted.values())))
            limited = total > limit
            self.report['operator_candidate_budget'] = dict(limit=limit, eligible=total,
                selected=1 if limited else total, omitted=total - 1 if limited else 0,
                all_verified_plans_included=not limited and not omitted)
            self.report['operator_reserve_count'] = len(self.deferred_operator_plans)
            if total > SCORE_BATCH_SIZE:
                causes = Counter()
                for sparse in composed:
                    for call, key in sparse:
                        variant = self.variants[key]
                        causes[(call, variant.options['num_warps'], variant.structural_mode,
                                self.rule_ledger.kernel(key).primary.code)] += 1
                self.report['large_pool'] = dict(total=total, substitutions=[
                    dict(call=call, waves=waves, mode=mode, rule=rule, count=count)
                    for (call, waves, mode, rule), count in causes.most_common()])
            if limited:
                self.report['diagnostics'].append(dict(status='operator_limit_exceeded', limit=limit, eligible=total))
                raise CandidateBudgetExceeded(f'{total} distinct operator plans exceed explicit limit {limit}')
            for plan in ordered:
                if plan.id in published_rules:
                    continue
                self._budget()
                attribution = self.rule_ledger.operator(plan.id)
                self._write_operator_plan(plan, attribution)
                published_rules[plan.id] = attribution
                yield plan
            self.report['policy_complete'] = self.report['discovery_complete']
            self.report['enumeration_exhausted'] = self.report['policy_complete']
            self.report['status'] = 'complete' if self.report['policy_complete'] else 'incomplete'
        finally:
            # A late equivalent can extend an already emitted candidate.
            # Refresh only changed records, including after iterator.close().
            for plan in composed.values():
                attribution = self.rule_ledger.operator(plan.id)
                if plan.id in published_rules and attribution != published_rules[plan.id]:
                    self._write_operator_plan(plan, attribution)
            self.report['rule_summary'] = self.operator_rule_summary(published_rules)
            if not self.report.get('policy_complete') and self.report['status'] != 'failed':
                self.report['status'] = 'incomplete'
            self._save()

    def lower_ttgir_for_model(self, plan):
        """Generation already produced the final verified artifact."""
        self._budget()
        receipt = self.variants[plan.id].native_verification
        if not receipt or not receipt.get('artifact_directory'):
            raise ContractError('Generated candidate has no final TTGIR artifact')
        return {'status':'accepted', 'artifact_directory':receipt['artifact_directory'], 'artifact_stage':'ttgir'}

    def begin_finalization(self, deadline):
        """Scoring is finished; continuation may use the reserved time."""
        check_deadline(deadline)
        self.deadline = self.workers.deadline = deadline

    def continue_selected(self, plan, selection):
        result = self.lower_ttgir_for_model(plan)
        return self.workers.run({'schema':'hcu-candidate-worker.v1', 'phase':'continue-isa', 'selection': selection,
            'artifact_directory':result['artifact_directory'], 'artifact_root':str(self.directory/'artifacts')})


def call_hash(source):
    return _file_identity(source.ttir)

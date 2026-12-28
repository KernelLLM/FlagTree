"""Explicit, CPU-only candidate construction. No winner and no model imports."""
from __future__ import annotations
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import chain, islice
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
from .contracts import CANDIDATE_POLICY, ContractError, KernelPlan, OperatorPlan, Topology
from .compiler import SHARED_RECIPES, file_sha256, _file_identity
from .sources import KernelSource
from .launch_facts import common_launch_facts
from . import cta_partition, loop_variants, program_packets, stream_trials
from .heuristic_space import candidate_space_from_catalog
from .propagation import LayoutClosure, InferenceMemo
from .domains import _typed_plan
from .candidate_records import pack_candidate_record, verification_delta
from .candidate_rules import CandidateRuleLedger, Rule, RuleAttribution
from .verified_candidates import MaterializationIndex
from .verification_queue import MAX_BATCH_PLANS, VerificationQueue
from .candidate_workspace import storage_full
from .discovery_records import SharedDiscovery, TopologyResult, TopologySeed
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
from .matrix_probes import can_change_kpack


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
    if structural_mode in (*loop_variants.ORDERS, *loop_variants.INDICES):
        return tuple(rule for rule in active if rule in ('memory', 'collective', 'handoff'))
    if structural_mode == cta_partition.BRANCH_PAIR:
        return tuple(rule for rule in active if rule in ('memory', 'record', 'collective', 'handoff'))
    if structural_mode in program_packets.SCOPED:
        return tuple(rule for rule in active if rule in ('memory', 'collective'))
    if structural_mode in loop_variants.ISOLATED and structural_mode != cta_partition.ACTIVE:
        return ()
    if structural_mode in ('inputs', 'outputs', 'all'):
        compatible = {'record', 'handoff'}
    elif structural_mode in (cta_partition.MODE, cta_partition.ACTIVE):
        # Slicing changes alignment and ownership at both sides of the
        # matrix. Recompute load packets and conversion boundaries on the
        # actual sub-tile, without importing full-tile pins or wave moves.
        compatible = {'matrix', 'memory', 'handoff'}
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
    """Bounded crash-isolated compiler processes with a shared deadline."""
    def __init__(self, deadline, directory, *, task_seconds=120, worker_count=2, workspace=None, pool=None):
        self.deadline, self.directory = deadline, Path(directory)
        self.workspace = workspace
        # A warm server holds its log open across publication. Network file
        # systems keep an unlinked open log in the old scratch directory.
        self.server_directory = (workspace.directory.parent / 'candidate-worker-logs'
                                 if workspace is not None and workspace.staged else self.directory)
        self.task_seconds=task_seconds
        self.worker_count = len(pool.slots) if pool is not None else worker_count
        self.ordinal = 0
        self.dispatch_lock = threading.Lock()
        self.pool = pool
        self.in_flight = 0
        self.verifier = None
        self.oneshot_processes = {}
        self.closed = False
        self.worker_mode = os.environ.get('HCU_LAYOUT_WORKER_MODE', 'persistent')
        if self.worker_mode not in ('persistent', 'oneshot'):
            raise ContractError('Unknown HCU_LAYOUT_WORKER_MODE')

    def _reserve(self):
        """Reserve a task under dispatch_lock, before any asynchronous I/O."""
        if self.closed:
            raise CandidateBudgetExceeded('Candidate worker collection is closed')
        check_deadline(self.deadline)
        if self.workspace is not None and not self.in_flight:
            self.workspace.check_capacity()
        self.ordinal += 1
        task = self.directory / ('task-%06d' % self.ordinal)
        task.mkdir(parents=True, exist_ok=False)
        self.in_flight += 1
        return task

    def run(self, request):
        with self.dispatch_lock:
            task = self._reserve()
        return self._dispatch(request, task)

    def _dispatch(self, request, task):
        try:
            return self._execute(request, task)
        finally:
            with self.dispatch_lock:
                self.in_flight -= 1

    def _execute(self, request, task):
        task_deadline = min(self.deadline, time.monotonic() + self.task_seconds)
        request = dict(request, progress_path=str(task / 'progress.json'), partial_path=str(task/'partial.json'), deadline=task_deadline)
        write_record(task / 'request.json', request, compact=True)
        begin = time.monotonic()
        if self.worker_mode == 'persistent':
            from .persistent_workers import NativeWorkerPool
            with self.dispatch_lock:
                if self.closed: raise CandidateBudgetExceeded('Candidate worker collection is closed')
                check_deadline(self.deadline)
                if self.pool is None:
                    self.pool = NativeWorkerPool(self.server_directory, size=self.worker_count)
                pool = self.pool
            try:
                acknowledgement = pool.execute(task / 'request.json', task / 'response.json',
                    task / 'worker.log', deadline=task_deadline, preferred_pid=request.get('preferred_worker_pid'))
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
            command = [sys.executable, '-m', 'triton.backends.hcu.layout_search.candidate_worker',
                       '--request', str(task / 'request.json'), '--response', str(task / 'response.json')]
            environment = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='')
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


    def verify(self, request):
        """Dispatch disjoint plan IDs, returning batches in proposal order."""
        items = request['candidates']
        if len(items) <= MAX_BATCH_PLANS:
            return [self.run(request)]
        def submit(batch):
            return self.submit(dict(request, candidates=list(batch.values())))
        queue = VerificationQueue(dict(enumerate(items)), self.worker_count, submit)
        return [result for _, result in queue]

    def submit(self, request):
        # Reserve on the planner thread. A new background task must never
        # move the workspace while the planner is reading a prior receipt.
        with self.dispatch_lock:
            task = self._reserve()
            try:
                if self.verifier is None:
                    self.verifier = ThreadPoolExecutor(max_workers=self.worker_count, thread_name_prefix='hcu-verify')
                future = self.verifier.submit(self._dispatch, request, task)
            except BaseException:
                self.in_flight -= 1
                raise
        future.add_done_callback(self._release_cancelled)
        return future

    def _release_cancelled(self, future):
        if future.cancelled():  # _dispatch was never entered.
            with self.dispatch_lock:
                self.in_flight -= 1

    def check_capacity(self):
        with self.dispatch_lock:
            if self.workspace is not None and not self.in_flight:
                self.workspace.check_capacity()

    def close(self):
        with self.dispatch_lock:
            self.closed = True
            pool, self.pool = self.pool, None
            verifier, self.verifier = self.verifier, None
            processes, self.oneshot_processes = self.oneshot_processes, {}
        if pool is not None:
            pool.close()
        if processes:
            from .persistent_workers import terminate_process_group
            for process, start_identity in processes.items():
                terminate_process_group(process, start_identity)
        if verifier is not None:
            verifier.shutdown(wait=True, cancel_futures=True)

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
    def __init__(self, graph, sources, directory, limits=None, *, deadline=None, workspace=None, native_pool=None,
                 worker_count=2, bind_launch=False, preserve_iteration=False):
        self.limits = limits or CandidateLimits()
        self.deadline = time.monotonic() + self.limits.wall_time_seconds if deadline is None else deadline
        check_deadline(self.deadline)
        self.graph = graph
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
        self.launch_facts = common_launch_facts(graph, sources) if bind_launch else {}
        if preserve_iteration:
            # A rate compares the same contraction per CTA. Changing the
            # grid or either tile axis changes the unit of work itself.
            for facts in self.launch_facts.values():
                facts['preserve_iteration'] = True
        from .reduction_order import forwarded_arguments, storage_aliases
        self.storage_aliases = storage_aliases(graph, sources) if bind_launch else None
        self.forwarded = forwarded_arguments(graph, sources) if bind_launch else {}
        self.directory.mkdir(parents=True, exist_ok=True)
        self.workers = CandidateWorkers(self.deadline, self.directory / 'workers', worker_count=worker_count,
                                        task_seconds=self.limits.native_task_seconds, workspace=workspace, pool=native_pool)
        self.spaces = {}; self.variants = {}; self.originals = {}; self.exhausted = set()
        self.interface_changes = {}
        self._source_seen = {}; self._source_materializations = {}; self._recorded_intents = {}
        self.recipe_aliases = {}
        self.intent_recipes = {}
        self.raw_intents = {}
        self.canonical_plan_ids = {}
        self.operator_aliases = {}
        self.typed_intents = {}
        self.plan_occurrences = []
        self.rule_ledger = CandidateRuleLedger()
        self.structure_stats = Counter()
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
                       'native_rejected_candidates': [], 'native_equivalent_count': 0,
                       'raw_operator_proposals': 0, 'equivalent_operator_proposals': 0,
                       'operator_source_policy_omissions': [],
                       'structural_source_normalizations': [],
                       'diagnostics': []}
        self._progress_started = time.monotonic()
        self._progress_updated = 0.0
        self._progress_stage = None
        self._discovered = False
        self._source_keys = {}

    def _source_key(self, source):
        # These are private source copies retained by self.sources throughout
        # enumeration. Revalidate the live identity at both phase boundaries.
        return self._source_keys[id(source)]

    def _discover_topology(self, source, source_id, topologies, seed):
        """Keep one wave's structural recipes in order on a private native session."""
        original, wave = topologies[0], seed.wave
        rules = HEURISTIC_RULES
        single_call = len(self.graph.calls) == 1
        fixed_topology_reason = None
        minimum_wave_count = 1
        matrix_wave_tiles = seed.matrix_tiles
        expansion = None
        wave_requests = {}
        result_log = TopologyResult()
        previous_pid = None
        controls_only = seed.controls_reason is not None
        if controls_only:
            result_log.diagnostics.append(dict(source_id=source_id, num_warps=wave,
                status='natural_launch_controls', reason=seed.controls_reason))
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
                    preferred_worker_pid=previous_pid,
                    request_cap=self.limits.request_cap, include_original=wave == original and not late_pipeline and structural_mode == 'identity',
                    verify_original=True, verification_root=str(self.directory / 'verified-materializations'),
                    late_pipeline=late_pipeline, structural_mode=structural_mode,
                    original_num_warps=original,
                    dedicated_matrix=dedicated_matrix, shared_snapshot_key=shared.key,
                    controls_only=controls_only, candidate_policy=CANDIDATE_POLICY,
                    catalog_seeds=structural_mode not in program_packets.SCOPED and bool(set(enabled) - {'shared'}),
                    wave_requests=seed.requests(late_pipeline, structural_mode),
                    compact_discovery=True,
                    artifact_root=str(self.directory / 'artifacts')))
                previous_pid = result.get('worker_pid')
                result_log.responses.append({
                    'source_id': source_id, 'num_warps': wave, 'structural_mode': structural_mode,
                    'late_pipeline': late_pipeline, 'bytes': result.get('response_bytes'),
                    'dispatch_seconds': result.get('dispatch_elapsed_seconds'),
                    'worker_cpu_seconds': result.get('worker_cpu_seconds'),
                    'snapshot_counts': result.get('snapshot_counts', {}),
                })
                result = shared.expand(result, structural_mode)
                if result.get('reuse_shared_closure'):
                    result_log.stats['reused_closures'] += 1
                catalog = result['catalog']; raw = result['closure']
                if not late_pipeline and structural_mode == 'identity' and not controls_only:
                    modes = tuple(result.get('structural_modes', ()))
                    if len(set(modes)) != len(modes) or not set(modes) <= loop_variants.EARLY_MODES:
                        raise ContractError('Malformed native structural-mode proposals')
                    compact = _compact_field_launch(result.get('structural_analysis'), wave, original,
                                                    catalog.get('wave_size'))
                    for mode in loop_variants.select(modes, rules, wave, original, compact):
                        stages.append((False, mode))
                    if ('matrix' in rules and wave == original and source.stage == 'ttir'
                            and can_change_kpack(catalog, options.get('kpack', 1))):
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
                    result_log.discovery_complete = False
                    result_log.diagnostics.append({'source_id': source_id, 'num_warps': wave,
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
                        result_log.diagnostics.append({'source_id': source_id,
                            'status': 'topology_atomic_loop_pressure', 'num_warps': original,
                            'omitted_topologies': [n for n in topologies if n < minimum_wave_count]})
                    tensor_choices = any(port.get('tensor') for op in catalog['operations']
                                         for port in (*op.get('operands', ()), *op.get('results', ())))
                    encoded_fixed = source.stage == 'ttgir' and not result.get('encoded_topology_retargetable')
                    if sensitive or not tensor_choices or encoded_fixed:
                        fixed_topology_reason = ('physical-thread-sensitive operation' if sensitive else
                            'kernel has no tensor layout decisions' if not tensor_choices else
                            'encoded snapshot has no proved topology transformation')
                        result_log.diagnostics.append({'source_id': source_id,
                            'status': 'fixed_topology', 'num_warps': original,
                            'reason': fixed_topology_reason,
                            'omitted_topologies': [n for n in self.limits.topologies if n != original]})
                if wave != original and sensitive:
                    # Inline assembly may observe physical lane/warp IDs.
                    # Keep its original topology; no semantic proof permits
                    # treating a successful lowering as a topology proof.
                    result_log.diagnostics.append({'source_id':source_id,'num_warps':wave,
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
                result_log.native_verification_complete &= context.verification_supported
                result_log.final_layout_verification_complete &= context.normalization_supported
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
                        snapshot = SharedVariants(space, result_log.stats)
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
                result_log.contexts.append((space, context, options))
                result_log.discovery_complete &= not closure.truncated
                result_log.diagnostics.append({'source_id': source_id, 'num_warps': wave,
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
                    if wave != original or late_pipeline or structural_mode != 'identity':
                        raise ContractError('Unexpected original pipeline in an alternate snapshot')
                    from .serde import kernel_plan_from_dict
                    record = result['original']
                    result_log.original = CandidateVariant(kernel_plan_from_dict(record['plan']), record['specification'],
                        source, options, 'original-pipeline', True,
                        native_verification=record.get('native_verification'))
            except Exception as error:
                if self.workspace is not None and self.workspace.staged and storage_full(error):
                    raise
                result_log.discovery_complete = False
                result_log.diagnostics.append({'source_id': source_id, 'num_warps': wave,
                    'structural_mode': structural_mode,
                    'status': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
                if wave == original and not late_pipeline and structural_mode == 'identity':
                    result_log.commit(self.report, self.structure_stats, [])
                    self.report['status'] = 'failed'
                    self.workers.close()
                    raise

        # The reference owns both early and late layout requests. Materialize
        # every independent job only after all restrictions have been proved.
        if wave == original and not fixed_topology_reason:
            result_log.followups = tuple(
                TopologySeed(other, matrix_wave_tiles,
                             expansion[0] if expansion is not None and other > expansion[1] else None,
                             tuple(wave_requests.get((False, other), ())),
                             tuple(wave_requests.get((True, other), ())))
                for other in topologies[1:] if other >= minimum_wave_count)
        return result_log

    def _discover_source(self, source, source_id):
        original = source.options.get('num_warps', 4)
        Topology(original)
        topologies = tuple(dict.fromkeys((original,) + self.limits.topologies))
        run = partial(self._discover_topology, source, source_id, topologies)
        spaces = []
        reference = run(TopologySeed(original))
        reference.commit(self.report, self.structure_stats, spaces)
        if reference.original is not None:
            self.originals[source_id] = reference.original
        jobs = min(len(reference.followups), self.workers.worker_count)
        if jobs > 1 and self.workers.worker_mode == 'persistent':
            with ThreadPoolExecutor(max_workers=jobs, thread_name_prefix='hcu-discover') as executor:
                for result in executor.map(run, reference.followups):
                    result.commit(self.report, self.structure_stats, spaces)
        else:
            for seed in reference.followups:
                run(seed).commit(self.report, self.structure_stats, spaces)
        if source.id != source_id:
            raise ContractError('Kernel source changed during topology discovery')
        return spaces

    def discover(self):
        """Discover explicitly; constructing a collection never enters Native code."""
        if self._discovered:
            return
        self._budget()
        sources = self.sources
        self.report['status'] = 'discovering'
        discovered = {}
        for source in sources.values():
            source_id = source.id
            self._source_keys[id(source)] = source_id
            if source_id in discovered:
                continue
            spaces = discovered[source_id] = self._discover_source(source, source_id)
            self.spaces[source_id] = spaces
            bind_late_contexts(spaces, source_id)
            for wave in {options['num_warps'] for _, _, options in spaces}:
                contexts = [(space, context) for space, context, options in spaces
                            if options['num_warps'] == wave]
                chains = [space for space, _ in contexts if space.catalog.get('structural_mode') == 'chains'
                          and space.catalog.get('structural_proof', {}).get('groups')]
                if chains and not any(space.late_matrix_available for space, _ in contexts):
                    # Native has proved the reads-before-writes, independent
                    # chain batching and padding contract. Choose that graph
                    # normal form BEFORE layout experiments; the mandatory
                    # original pipeline remains an explicit complete plan.
                    # A different program traversal or physical grid is
                    # not an alternate representation of a field chain.
                    omitted = set()
                    for space, context in contexts:
                        if context.structural_mode not in loop_variants.CONTROLS:
                            space.canonical_structural_mode = 'chains'
                            if context.structural_mode != 'chains':
                                omitted.add(context.structural_mode)
                    self.report['structural_source_normalizations'].append(dict(
                        source_id=source_id, num_warps=wave, canonical_mode='chains',
                        proof=chains[0].catalog['structural_proof'],
                        omitted_modes=sorted(omitted)))
        shared_sources = {src for src, spaces in discovered.items()
                          if any(ctx.structural_mode.startswith('shared-') for _, ctx, _ in spaces)}
        shared_calls = sum(src.id in shared_sources for src in sources.values()) > 1
        for src, spaces in discovered.items():
            originals = {(ctx.late_pipeline, ctx.structural_mode): space for space, ctx, opts in spaces
                         if opts['num_warps'] == space.original_wave}
            for space, ctx, opts in spaces:
                space.scope = ActionScope(space, originals.get((ctx.late_pipeline, ctx.structural_mode)),
                                          shared_calls=shared_calls, has_shared=src in shared_sources)
                self.trial_policy.scope(space, self._budget)
        self._discovered = True

    def _request(self, source, options, phase, **extra):
        if phase == 'discover' and self.storage_aliases is not None:
            extra['storage_aliases'] = self.storage_aliases.get(self._source_key(source), ())
            extra['forwarded_arguments'] = self.forwarded.get(self._source_key(source), ())
        if self.launch_facts and not extra.get('late_pipeline'):
            facts = self.launch_facts.get(self._source_key(source))
            if facts:
                extra['launch_facts'] = facts
        return {'schema': 'hcu-candidate-worker.v1', 'phase': phase,
                'source': str(source.ttir.resolve()), 'source_sha256': call_hash(source),
                'options': options,
                **({'source_stage': source.stage} if getattr(source, 'stage', 'ttir') != 'ttir' else {}), **extra}

    def close(self):
        self.workers.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()

    def _summarize(self):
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

    def _progress(self, stage, *, space=None):
        now = time.monotonic()
        if stage == self._progress_stage and now - self._progress_updated < 5:
            return
        workspace = getattr(self, 'workspace', None)
        if workspace is not None:
            self.workers.check_capacity()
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
            self.report['status'] = 'incomplete'
            raise CandidateBudgetExceeded('Candidate enumeration is incomplete: wall-time budget exhausted')

    def _bind_assignment_order(self, variant):
        """Use the physical assignment for ties and keep the full ID for receipts."""
        key = variant.plan.id
        edit = self.trial_policy.edits.get(key) or describe(variant)
        if edit.order == key:
            record = pack_candidate_record(variant.plan, variant.specification)
            self.trial_policy.edits[key] = replace(edit, order=assignment_order(record) or key)

    def _publish(self, variant):
        self.recipe_aliases.setdefault(variant.plan.id, set()).add(variant.family)
        if variant.plan.id not in self.variants:
            self._bind_assignment_order(variant)
            self.variants[variant.plan.id] = variant
            self.report['generated_kernel_plans'] += 1
        return variant.plan

    def _context_variants(self, source, space, context, options, *, specifications=None, controls=None):
        """Prepare one immutable assignment stream before consuming any receipts."""
        canonical = getattr(space, 'canonical_structural_mode', None)
        if canonical is not None and context.structural_mode != canonical:
            return iter(())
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
        known = self._source_seen.get(self._source_key(source), ())
        prior = []
        for plan_id in tuple(variants):
            if plan_id in known:
                variant, _ = variants.pop(plan_id)
                prior.append((variant, self.canonical_plan_ids.get(plan_id) is not None))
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
            slots = (next(checked) if key in pending else (variant, None)
                     for key, (variant, _) in variants.items())
            return chain(prior, (item for item in slots if item is not None))
        trials = list(self._verification_trials(pending, space, context, controls))
        held = {key for _, _, optional in trials for key in optional}
        first = {k: v for k, v in pending.items() if k not in held} if held else pending
        verified = self._verify_pending(source, context, options, first)
        return chain(prior, self._consume_trials(source, context, options, pending, trials, held, first, verified))

    def _consume_trials(self, source, context, options, pending, trials, held, first, verified):
        """Defer all decisions that require canonical representatives until consumption."""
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
                for reason, required, optional in stream_trials.control_trials(
                        pending, self.trial_policy.edits, self._budget):
                    covered.update(required | optional)
                    yield reason, required, optional
                available = {k: v for k, v in pending.items() if k not in covered} if covered else pending
                for required, optional in handoff_trials(
                        available, self.recipe_aliases, self.typed_intents, space.graph, self._budget):
                    covered.update(required | optional)
                    yield 'handoff:dense-pairing', required, optional
            remaining = [k for k in pending if k not in covered]
            # Repeated matrix trials choose their witness before publication.
            # Give them the same tie break as operator-level trials. The plan
            # ID includes the compiler revision and can flip a physical tie.
            for key in remaining:
                edit = self.trial_policy.edits.get(key)
                if edit is not None and edit.geometry.matrices:
                    self._budget()
                    self._bind_assignment_order(pending[key])
            yield from self.trial_policy.local_trials(remaining, self._budget)

    def _independent(self, context):
        # Root-specific shared-interface trials read the global factory's
        # rejection ledger. All other recipes have private output paths.
        # Multi-call streams can expose policy holes before that ledger is
        # complete, so keep their global factory on its original batch size.
        mode = getattr(context, 'structural_mode', 'identity')
        return (getattr(context, 'sparse_verification', False)
                and getattr(context, 'verification_supported', False)
                and not mode.startswith('shared-interfaces@')
                and (mode != 'shared-interfaces' or len(self.graph.calls) == 1)
                and self.workers.worker_mode == 'persistent' and self.workers.worker_count > 1)

    def _verify_pending(self, source, context, options, pending):
        if not self._independent(context):
            return self._verify_dependent(source, context, options, pending)

        def submit(batch):
            self._budget()
            request = self._verification_request(source, context, options, batch)
            return self.workers.submit(request)

        queue = VerificationQueue(pending, self.workers.worker_count, submit)
        return self._verified_slots(source, context, options, queue)

    def _verified_slots(self, source, context, options, queue):
        try:
            for batch, result in queue:
                checked = self._verify_native_batch(source, context, options, batch, result=result)
                slots = {v.plan.id: (v, accepted) for v, accepted in checked}
                for key in batch:
                    yield slots.get(key)
        except Exception:
            # Includes exceptions from a worker future, before receipt parsing.
            self.workers.close()
            raise

    def _verify_dependent(self, source, context, options, pending):
        if not getattr(context, 'verification_supported', False):
            self.report['native_verification_complete'] = False
            yield from ((variant, True) for variant in pending.values())
            return
        stream = iter(pending.values())
        # Descriptor trials consume empty-factory proofs between batches.
        while batch := {variant.plan.id: variant for variant in islice(stream, MAX_BATCH_PLANS)}:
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
                        plan_id=key, source_id=self._source_key(source), num_warps=options['num_warps'],
                        status='rejected', execution_status='completed', error_type='EmptySharedFactory',
                        reason='No private LDS descriptor changed', proved_by=proof))
            needed = {k: v for k, v in batch.items() if k not in checked}
            if needed:
                for v, accepted in self._verify_native_batch(source, context, options, needed):
                    checked[v.plan.id] = v, accepted
            # Keep a hole for interrupted tasks, distinct from native rejection.
            for key in batch:
                yield checked.get(key)

    def _verification_request(self, source, context, options, batch):
        if getattr(context, 'sparse_verification', False):
            items = [dict(plan_id=v.plan.id, delta=verification_delta(context.baseline, v.specification))
                     for v in batch.values()]
        else:
            items = [dict(plan_id=v.plan.id, record=pack_candidate_record(v.plan, v.specification))
                     for v in batch.values()]
        return self._request(source, options, 'verify-materializations',
            late_pipeline=getattr(context, 'late_pipeline', False),
            structural_mode=getattr(context, 'structural_mode', 'identity'),
            preferred_worker_pid=getattr(context, 'worker_pid', None),
            verification_root=str(self.directory / 'verified-materializations'),
            candidates=items)

    def _verify_native_batch(self, source, context, options, batch, *, result=None):
        try:
            self._budget()
            source_id = self._source_key(source)
            results = ([result] if result is not None else
                       self.workers.verify(self._verification_request(source, context, options, batch)))
            rows = []
            for result in results:
                rows.extend(result['verification'])
                if result.get('shared_input_reuses'):
                    self.structure_stats['shared:input-reused'] += result['shared_input_reuses']
                self.report['native_verification_batches'].append(dict(
                    source_id=source_id, num_warps=options['num_warps'],
                    structural_mode=getattr(context, 'structural_mode', 'identity'),
                    late_pipeline=getattr(context, 'late_pipeline', False),
                    candidates=len(result['verification']), timings=result.get('verification_timings', {}),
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
                    self.report['diagnostics'].append(dict(row, source_id=source_id))
                elif row['status'] == 'rejected':
                    if (getattr(context, 'shared', None) is not None
                            and context.structural_mode == 'shared-interfaces'
                            and row.get('execution_status') == 'completed' and row.get('empty_shared_factory')):
                        plan = batch[row['plan_id']].plan
                        context.shared.empty_factories[assignment_key(plan)] = plan.id
                    self.report['native_rejected_candidates'].append(dict(row,
                        source_id=source_id, num_warps=options['num_warps']))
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
        source_id = self._source_key(source)
        seen = self._source_seen.setdefault(source_id, set())
        materializations = self._source_materializations.setdefault(source_id, MaterializationIndex())
        already_seen = plan.id in seen
        if not already_seen:
            seen.add(plan.id)
            if compose:
                self.raw_intents.setdefault(source_id, []).append(plan)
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
                    self.rule_ledger.accept(plan.id, representative, variant.rule_attribution)
            return representative
        if not accepted: return None
        if variant.native_verification is not None:
            representative = materializations.find_or_add(plan.id, variant.native_verification)
            if representative is not None:
                self.recipe_aliases[representative].update(self.recipe_aliases[plan.id])
                self.canonical_plan_ids[plan.id] = representative
                self.rule_ledger.accept(plan.id, representative, variant.rule_attribution)
                self.report['native_equivalent_count'] += 1
                return representative
        self.canonical_plan_ids[plan.id] = plan.id
        self.rule_ledger.accept(plan.id, plan.id, variant.rule_attribution)
        self._publish(variant)
        return plan.id

    def _source_plans(self, source, *, original_only=False):
        self._budget()
        source_id = self._source_key(source)
        if call_hash(source) != self.source_digests[source.ttir] or source.id != source_id:
            raise ContractError('Kernel source changed after candidate discovery')
        if source_id in self.exhausted:
            if original_only and source_id in self.originals:
                yield self.originals[source_id].plan
                return
            yielded = set()
            for raw in self.raw_intents.get(source_id, ()):
                self._budget()
                representative = self.canonical_plan_ids.get(raw.id)
                if representative is not None and representative not in yielded:
                    yielded.add(representative)
                    yield self.variants[representative].plan
            return
        seen = self._source_seen.setdefault(source_id, set())
        self.raw_intents.setdefault(source_id, [])
        materializations = self._source_materializations.setdefault(source_id, MaterializationIndex())
        if source_id in self.originals:
            variant = self.originals[source_id]
            if variant.plan.id not in seen:
                seen.add(variant.plan.id)
                self.intent_recipes[variant.plan.id] = frozenset(('original-pipeline',))
                original_intent = TemplateIntent(VariantKey(TemplateKind.BASELINE, 'original-pipeline'), BoundaryContract(closed=True))
                self.typed_intents[variant.plan.id] = frozenset((original_intent,))
                self._recorded_intents.setdefault(variant.plan.id, set()).add(original_intent)
                self.plan_occurrences.append(PlanOccurrence(variant.plan.id, original_intent, Outcome.ACCEPTED,
                    variant.plan.id, ('original-pipeline',)))
                self.raw_intents[source_id].append(variant.plan)
                self.canonical_plan_ids[variant.plan.id] = variant.plan.id
                self.rule_ledger.accept(variant.plan.id, variant.plan.id,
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
                if source.id != source_id:
                    raise ContractError('Kernel source changed during candidate verification')
                self.exhausted.add(source_id)
                return
        for contexts, controls in self._verification_stages(source):
            def deferred(space, context, options):
                yield from self._context_variants(source, space, context, options, controls=controls)

            # Only disjoint snapshot identities can be prepared together.
            # Keep consumers of shared proofs and repeated IDs demand-driven.
            counts = Counter(ctx.compilation_identity for _, ctx, _ in contexts)
            streams = deque()
            for space, ctx, options in contexts:
                if self._independent(ctx) and counts[ctx.compilation_identity] == 1:
                    stream = self._context_variants(source, space, ctx, options, controls=controls)
                else:
                    stream = deferred(space, ctx, options)
                streams.append((space, stream))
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
        if source.id != source_id:
            raise ContractError('Kernel source changed during candidate verification')
        self.exhausted.add(source_id)

    def _verification_stages(self, source):
        # Multi-call composition depends on the original raw slot order,
        # including rejected slots. Restrict early factoring to single calls.
        primary, descriptors = [], []
        for row in self.spaces[self._source_key(source)]:
            _, context, _ = row
            if (len(self.graph.calls) == 1 and getattr(context, 'shared', None) is not None
                    and context.structural_mode.startswith('shared-')):
                descriptors.append(row)
            else:
                primary.append(row)
        yield primary, None
        if descriptors:
            controls = identity_controls(self.variants.values(), self._budget)
            yield descriptors, controls

    def iter_kernel_plans(self, call_id=None):
        self.discover()
        if call_id is not None:
            if call_id not in self.sources: raise ContractError('Unknown kernel occurrence')
            try:
                yield from self._source_plans(self.sources[call_id])
            finally:
                self._summarize()
            return
        unique = {source.id: source for source in self.sources.values()}
        streams = deque(iter(self._source_plans(source)) for source in unique.values())
        try:
            while streams:
                stream = streams.popleft()
                try: plan = next(stream)
                except StopIteration: continue
                streams.append(stream); yield plan
        finally: self._summarize()

    def operator_rule_attribution(self, plan_id):
        return self.rule_ledger.operator(plan_id).record()

    def operator_rule_summary(self, plan_ids):
        return self.rule_ledger.summary(plan_ids)

    def _deferred_singletons(self, source, domain, baseline_id):
        representatives = dict.fromkeys(self.canonical_plan_ids[p.id] for p in domain)
        variants = [self.variants[key] for key in representatives if key is not None and key != baseline_id]
        snapshots = {(options['num_warps'], context.structural_mode): context.shared
                     for _, context, options in self.spaces.get(source.id, ())
                     if getattr(context, 'shared', None) is not None}
        deferred = deferred_singletons(variants, self.recipe_aliases, self.typed_intents, self._budget,
                                       shared_snapshots=snapshots)
        if len(self.graph.calls) == 1:
            remaining = (v for v in variants if v.plan.id not in deferred)
            partitions = {(context.structural_mode, options['num_warps']): proof
                          for space, context, options in self.spaces.get(source.id, ())
                          if (proof := space.catalog.get('structural_proof', {}).get('partition'))}
            deferred.update(stream_trials.dispatch_controls(remaining, self.trial_policy.edits,
                                                            self._budget, partitions))
        return deferred

    def iter_operator_plans(self):
        self.discover()
        self.report.update(policy_complete=False, enumeration_exhausted=False,
                           raw_operator_proposals=0, equivalent_operator_proposals=0,
                           operator_source_policy_omissions=[])
        self.operator_aliases = {}
        calls = tuple(self.graph.calls)
        composed = {}
        emitted = {}
        self.report['generated_operator_plans'] = 0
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
            domain = SearchDomain(edits, self._budget)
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
                    emitted[plan.id] = None
                    self.report['generated_operator_plans'] = len(emitted)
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
                if plan.id in emitted:
                    continue
                self._budget()
                emitted[plan.id] = None
                self.report['generated_operator_plans'] = len(emitted)
                yield plan
            self.report['policy_complete'] = self.report['discovery_complete']
            self.report['enumeration_exhausted'] = self.report['policy_complete']
            self.report['status'] = 'complete' if self.report['policy_complete'] else 'incomplete'
        finally:
            # Resolve attribution after all late equivalents, even on iterator.close().
            self.report['rule_summary'] = self.operator_rule_summary(emitted)
            if not self.report.get('policy_complete') and self.report['status'] != 'failed':
                self.report['status'] = 'incomplete'
            self._summarize()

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
        if self.workspace is not None and self.workspace.staged:
            # Do not spill or relocate inputs already bound to a scoring request.
            self.workers.workspace = None
            self.workers.directory = self.workers.server_directory

    def continue_selected(self, plan, selection):
        result = self.lower_ttgir_for_model(plan)
        # Only selected executables must outlive the private TTGIR pool.
        root = self.directory.parent if self.workspace is not None and self.workspace.staged else self.directory
        return self.workers.run({'schema':'hcu-candidate-worker.v1', 'phase':'continue-isa', 'selection': selection,
            'artifact_directory':result['artifact_directory'], 'artifact_root':str(root / 'artifacts')})


def call_hash(source):
    return _file_identity(source.ttir)

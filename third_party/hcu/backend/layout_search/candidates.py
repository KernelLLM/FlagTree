"""Explicit, CPU-only candidate construction. No winner and no model imports."""
from __future__ import annotations
from collections import Counter, deque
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
from .compiler import file_sha256, _file_identity
from .sources import KernelSource
from .heuristic_space import candidate_space_from_catalog
from .propagation import LayoutClosure, InferenceMemo
from .domains import _typed_plan
from .candidate_records import pack_candidate_record, verification_delta
from .candidate_rules import CandidateRuleLedger, Rule, RuleAttribution
from .verified_candidates import MaterializationIndex
from .candidate_workspace import storage_full
from .discovery_records import unpack_discovery
from .candidate_intents import (PlanOccurrence, Outcome, VariantKey,
                                TemplateIntent, TemplateKind, BoundaryContract)
from .budget import check_deadline, remaining
from .recording import write_record
from .heuristics import HEURISTIC_RULES, repeated_atomic_loops, single_matrix_wave_tiles
from .operator_admission import deferred_singletons
from .operator_dependencies import assignments_stream, changed_interfaces
from .structural_search import ActionScope
from .wave_layout import propose_wave_layouts

CANDIDATE_POLICY = 'layout-static.v7'


def _snapshot_rules(active, late_pipeline, structural_mode):
    if structural_mode in ('inputs', 'outputs', 'all'):
        compatible = {'record', 'handoff'}
    elif structural_mode == 'matrix-kpack':
        compatible = {'matrix', 'shared', 'collective'}
    elif structural_mode in ('scalar-views', 'use-ownership'):
        compatible = {'handoff', 'collective', 'memory'}
    elif late_pipeline:
        # Diagnostic readers of archived v3 graphs still use this filter.
        compatible = {'matrix', 'record', 'collective', 'handoff', 'shared', 'wave'}
    else:
        compatible = set(HEURISTIC_RULES)
    return tuple(rule for rule in active if rule in compatible)


class CandidateBudgetExceeded(TimeoutError):
    """The exported prefix is valid, but the candidate collection is incomplete."""


@dataclass(frozen=True)
class CandidateLimits:
    topologies: tuple[int, ...] = (1, 2, 4, 8, 16)
    page_size: int = 512
    request_cap: int = 200000
    wall_time_seconds: int = 21600
    heuristic_rules: tuple[str, ...] = HEURISTIC_RULES
    native_task_seconds: int = 120
    finalization_seconds: int = 30
    operator_plan_limit: int | None = None
    reduce_dense_handoffs: bool = True

    def __post_init__(self):
        if not isinstance(self.topologies, tuple) or len(set(self.topologies)) != len(self.topologies):
            raise ContractError('Topologies must be an immutable unique tuple')
        for wave in self.topologies: Topology(wave)
        for name in ('page_size', 'request_cap', 'wall_time_seconds','native_task_seconds','finalization_seconds'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ContractError(name + ' must be a positive integer')
        if self.operator_plan_limit is not None and (type(self.operator_plan_limit) is not int or self.operator_plan_limit < 1):
            raise ContractError('operator_plan_limit must be a positive integer')
        if type(self.reduce_dense_handoffs) is not bool:
            raise ContractError('reduce_dense_handoffs must be a boolean')
        if (not isinstance(self.heuristic_rules, tuple)
                or any(rule not in HEURISTIC_RULES for rule in self.heuristic_rules)
                or len(set(self.heuristic_rules)) != len(self.heuristic_rules)):
            raise ContractError('heuristic_rules must be a tuple of unique rule identifiers')

    @property
    def active_heuristics(self):
        return tuple(rule for rule in HEURISTIC_RULES if rule in self.heuristic_rules)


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
        self._sealed = False
        self._save()

    def discover(self):
        """Discover explicitly; constructing a collection never enters Native code."""
        if self._discovered: return
        self._budget()
        sources = self.sources
        self.report['status']='discovering'
        discovered = {}
        rules = self.limits.active_heuristics
        for source in sources.values():
            if source.id in discovered: continue
            original = source.options.get('num_warps', 4)
            Topology(original)
            discovered[source.id] = []
            fixed_topology_reason = None
            minimum_wave_count = 1
            matrix_wave_tiles = 0
            single_call = len(self.graph.calls) == 1
            topologies = tuple(dict.fromkeys((original,) + self.limits.topologies))
            wave_requests = {}
            if 'wave' not in rules:
                topologies = (original,)
            for wave in topologies:
                if wave < minimum_wave_count:
                    continue
                options = dict(source.options, num_warps=wave)
                stages = deque(['identity'])
                while stages:
                    structural_mode = stages.popleft()
                    try:
                        dedicated_matrix = matrix_wave_tiles >= wave
                        enabled = _snapshot_rules(rules, False, structural_mode)
                        result = self.workers.run(self._request(source, options, 'discover',
                            request_cap=self.limits.request_cap, include_original=wave == original and structural_mode == 'identity',
                            verify_original=True, verification_root=str(self.directory / 'verified-materializations'),
                            late_pipeline=False, structural_mode=structural_mode,
                            original_num_warps=original,
                            dedicated_matrix=dedicated_matrix,
                            heuristic_rules=enabled, candidate_policy=CANDIDATE_POLICY,
                            catalog_seeds=bool(set(enabled) - {'shared'}),
                            wave_requests=wave_requests.get(wave, ()) if structural_mode == 'identity' else (),
                            compact_discovery=os.environ.get('HCU_LAYOUT_OUTPUT_MODE', 'fast') == 'fast',
                            artifact_root=str(self.directory / 'artifacts')))
                        self.report.setdefault('native_discovery_responses', []).append({
                            'source_id': source.id, 'num_warps': wave, 'structural_mode': structural_mode,
                            'late_pipeline': False, 'bytes': result.get('response_bytes'),
                            'dispatch_seconds': result.get('dispatch_elapsed_seconds'),
                            'worker_cpu_seconds': result.get('worker_cpu_seconds'),
                            'snapshot_counts': result.get('snapshot_counts', {}),
                        })
                        result = unpack_discovery(result)
                        catalog = result['catalog']; raw = result['closure']
                        if structural_mode == 'identity':
                            modes = tuple(result.get('structural_modes', ()))
                            if len(set(modes)) != len(modes) or any(mode not in ('inputs', 'outputs', 'all', 'chains', 'use-ownership', 'scalar-views') for mode in modes):
                                raise ContractError('Malformed native structural-mode proposals')
                            stages.extend(mode for mode in modes
                                if ('handoff' if mode in {'use-ownership', 'scalar-views'} else 'record') in rules
                                and (wave == original or mode in ('chains', 'scalar-views', 'use-ownership')))
                            if ('matrix' in rules and wave == original and source.stage == 'ttir'
                                    and options.get('kpack', 1) in (1, 2)
                                    and any(port.get('instruction_operand') for op in catalog['operations']
                                            if op['name'] == 'tt.dot' for port in op['operands'])):
                                stages.append('matrix-kpack')
                        if result.get('structural_analysis_error'):
                            self.report['discovery_complete'] = False
                            self.report['diagnostics'].append({'source_id': source.id, 'num_warps': wave,
                                'status': 'structural_analysis_failed', 'reason': result['structural_analysis_error']})
                        sensitive = [op['id'] for op in catalog['operations']
                                     if op['name'] in {'tt.elementwise_inline_asm', 'gpu.thread_id',
                                                       'gpu.lane_id', 'gpu.subgroup_id'}]
                        if wave == original and structural_mode == 'identity':
                            if single_call:
                                matrix_wave_tiles = single_matrix_wave_tiles(catalog)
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
                            late_pipeline=False, structural_mode=structural_mode,
                            verification_supported=result.get('materialization_verification_supported', False),
                            normalization_supported=result.get('candidate_normalization_supported', False),
                            worker_pid=result.get('worker_pid'),
                            sparse_verification=result.get('sparse_verification', False))
                        self.report['native_verification_complete'] &= context.verification_supported
                        self.report['final_layout_verification_complete'] &= context.normalization_supported
                        space = candidate_space_from_catalog(catalog, closure, memo,
                            late_pipeline=False, deadline=self.deadline)
                        context.baseline = space.baseline
                        context.project_supplies = (
                            source.stage == 'ttir' and 'shared' in enabled and context.sparse_verification
                            and (bool(space.ownership['matrix_roots']) or
                                 any(op['name'] == 'ttg.local_alloc' for op in catalog['operations'])))
                        if (wave == original and structural_mode == 'identity' and 'wave' in rules
                                and not fixed_topology_reason and source.stage == 'ttir'
                                and source.options.get('num_ctas', 1) == 1):
                            for row in propose_wave_layouts(catalog, topologies, domains):
                                if row['num_warps'] != original:
                                    wave_requests.setdefault(row['num_warps'], []).append(row)
                        discovered[source.id].append((space, context, options))
                        self.report['discovery_complete'] &= not closure.truncated
                        self.report['diagnostics'].append({'source_id': source.id, 'num_warps': wave,
                            'status': 'discovered', 'closure_requests': closure.requests,
                            'heuristics': result.get('heuristics', {}),
                            'worker_phases': result.get('worker_phases', {}),
                            'observable_state_proof': result.get('observable_state_proof'),
                            'structural_mode': structural_mode,
                            'structural_modes_available': result.get('structural_modes', []),
                            'closure_truncated': closure.truncated, 'affected_operations': space.affected_operations,
                            'source_roots': len(space.roots), 'late_pipeline': False, 'cartesian_enumeration': False})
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
                        if wave == original and structural_mode == 'identity':
                            self.report['status'] = 'failed'; self._save()
                            self.workers.close()
                            raise
                if fixed_topology_reason:
                    break
            self.spaces[source.id] = discovered[source.id]
        # A structural proof permits an additional graph. It cannot prove
        # that every layout of another graph has an equivalent realization.
        shared_sources = {src for src, spaces in discovered.items()
                          if any(ctx.project_supplies for _, ctx, _ in spaces)}
        shared_calls = sum(src.id in shared_sources for src in sources.values()) > 1
        for src, spaces in discovered.items():
            originals = {ctx.structural_mode: space for space, ctx, opts in spaces
                         if opts['num_warps'] == space.original_wave}
            for space, ctx, opts in spaces:
                space.scope = ActionScope(space, originals.get(ctx.structural_mode),
                                          shared_calls=shared_calls, has_shared=src in shared_sources)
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
            batches = self.report['native_verification_batches']
            self.report['construction'] = dict(
                native_inference_calls=sum(d.get('heuristics', {}).get('native_inference_calls', 0)
                                           for d in self.report['diagnostics']),
                propagations=sum(row.get('propagations', 0) for row in self.report['rule_statistics']),
                specification_proposals=sum(row.get('specification_proposals', 0)
                                            for row in self.report['rule_statistics']),
                native_verification_dispatch_seconds=sum(row.get('dispatch_seconds') or 0 for row in batches),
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
        write_record(self.directory / 'plans' / (variant.plan.id + '.json'), record, compact=True)

    def _publish(self, variant):
        self.recipe_aliases.setdefault(variant.plan.id, set()).add(variant.family)
        if variant.plan.id not in self.variants:
            self.variants[variant.plan.id] = variant
            self._write_kernel_plan(variant)
            self._pending_kernel_origins.discard(variant.plan.id)
            self.report['generated_kernel_plans'] += 1
        return variant.plan

    def _build_variants(self, source, space, context, options, specifications=None):
        variants = {}
        stream = space.iter_specifications() if specifications is None else specifications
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
        if getattr(context, 'project_supplies', False):
            self._plan_supplies(source, context, options, variants)
        return variants

    def _plan_supplies(self, source, context, options, variants):
        # The unprojected plan always remains available. Only the original
        # tensor assignments are visited, never a second generation of routes.
        stream = iter(tuple(variants))
        while ids := list(islice(stream, 8)):
            self._budget()
            items = [dict(plan_id=key, delta=verification_delta(context.baseline, variants[key][0].specification))
                     for key in ids]
            result = self.workers.run(self._request(source, options, 'plan-supplies',
                structural_mode=context.structural_mode, preferred_worker_pid=context.worker_pid, candidates=items))
            if set(result['supplies']) != set(ids):
                raise ContractError('Native worker omitted a supply planning result')
            self.structure_stats['supply_inputs'] += len(ids)
            for key, reason in result.get('supply_rejections', {}).items():
                self.report['diagnostics'].append(dict(status='supply-rejected', plan_id=key, reason=reason))
            for key in ids:
                base, physical_key = variants[key]
                for route in result['supplies'][key]:
                    spec = dict(base.specification, dot_supply=route)
                    plan = _typed_plan(context, spec)
                    mode = route['mode']
                    family = 'dot-supply:' + mode
                    attr = (base.rule_attribution or RuleAttribution.only(Rule.SHARED)).via(Rule.SHARED)
                    attr = attr.trace(Rule.SHARED, family, witness=tuple(sorted(route['descriptors'].items())))
                    variants[plan.id] = (replace(base, plan=plan, specification=spec, family=family,
                                                 rule_attribution=attr), physical_key)
                    self.intent_recipes[plan.id] = frozenset(a + ':' + family for a in self.intent_recipes[key])
                    self.recipe_aliases[plan.id] = set(self.intent_recipes[plan.id])
                    self.typed_intents[plan.id] = frozenset(
                        t.step(('dot-supply', mode, tuple(sorted(route['descriptors'].items()))))
                        for t in self.typed_intents[key])
                    if key in self.interface_changes:
                        self.interface_changes[plan.id] = self.interface_changes[key]
                    self.structure_stats['supply_variants'] += 1

    def _seal_candidates(self):
        if self._sealed:
            return
        sources = {src.id: src for src in self.sources.values()}
        manifest = {}
        for src, spaces in self.spaces.items():
            manifest[src] = []
            for space, context, options in spaces:
                context.pending = self._build_variants(sources[src], space, context, options)
                manifest[src].append(dict(compilation=context.compilation_identity,
                    structural_mode=context.structural_mode, num_warps=options['num_warps'],
                    candidates=list(context.pending)))
        write_record(self.directory / 'sealed-plans.json', manifest, compact=True)
        self.report['sealed_candidates'] = sum(len(row['candidates']) for stages in manifest.values()
                                               for row in stages)
        self._sealed = True
        self._progress('kernel-plan-verification')

    def _context_variants(self, source, space, context, options, *, specifications=None):
        if specifications is not None or not self._sealed:
            variants = self._build_variants(source, space, context, options, specifications)
        else:
            variants = dict(context.pending)
        known = self._source_seen.get(source.id, ())
        for plan_id in tuple(variants):
            if plan_id in known:
                variant, _ = variants.pop(plan_id)
                yield variant, self.canonical_plan_ids.get(plan_id) is not None
        pending = {key: v for key, (v, _) in variants.items()}
        for item in self._verify_pending(source, context, options, pending):
            if item is not None:
                yield item

    def _verify_pending(self, source, context, options, pending):
        if not getattr(context, 'verification_supported', False):
            self.report['native_verification_complete'] = False
            yield from ((variant, True) for variant in pending.values())
            return
        stream = iter(pending.values())
        while batch := {variant.plan.id: variant for variant in islice(stream, 4)}:
            checked = {v.plan.id: (v, accepted) for v, accepted in
                       self._verify_native_batch(source, context, options, batch)}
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
            self.plan_occurrences.append(PlanOccurrence(plan.id, intent,
                Outcome.ACCEPTED if accepted else Outcome.NATIVE_REJECTED,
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
        streams = deque((space, iter(self._context_variants(source, space, context, options)))
                        for space, context, options in self.spaces[source.id])
        try:
            while streams:
                self._budget()
                space, stream = streams.popleft()
                self._progress('kernel-plan-verification', space=space)
                try: variant, accepted = next(stream)
                except StopIteration: continue
                streams.append((space, stream))
                fresh = variant.plan.id not in seen
                representative = self._record_variant(source, variant, accepted)
                if fresh and representative == variant.plan.id:
                    yield self.variants[representative].plan
            self.exhausted.add(source.id)
            # The sealed manifest and the representative index are sufficient
            # for re-iteration. Do not retain every rejected materialization.
            for _, context, _ in self.spaces[source.id]:
                if hasattr(context, 'pending'):
                    del context.pending
        finally:
            self._save()

    def iter_kernel_plans(self, call_id=None):
        self.discover()
        self._seal_candidates()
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
        return deferred_singletons(variants, source.options.get('num_warps', 4),
                                   self.recipe_aliases, self.typed_intents, self._budget,
                                   reduce_dense_handoffs=self.limits.reduce_dense_handoffs)

    def iter_operator_plans(self):
        self.discover()
        self._seal_candidates()
        self.report.update(policy_complete=False, enumeration_exhausted=False,
                           raw_operator_proposals=0, equivalent_operator_proposals=0,
                           operator_source_policy_omissions=[])
        self.operator_aliases = {}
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
            deferred = {}
            omitted = {}
            for pins in assignments_stream(self.graph, domains, catalogs, source_ids, self.interface_changes,
                                           self.typed_intents, self.canonical_plan_ids, self._budget):
                self._budget()
                self._progress('complete-operator-composition')
                self.report['raw_operator_proposals'] += 1
                raw = {name: plan.id for name, plan in pins}
                sparse = tuple((name, self.canonical_plan_ids[raw[name]]) for name in sorted(raw, key=order.get)
                               if self.canonical_plan_ids[raw[name]] != baseline_by_call[name])
                # Decide after canonicalization: a raw pair may be a single
                # edit, and an omitted single can still serve a joint plan.
                if len(sparse) == 1:
                    (name, key), = sparse
                    source_id = source_ids[name]
                    if source_id not in deferred:
                        deferred[source_id] = self._deferred_singletons(
                            self.sources[name], domains[name], baseline_by_call[name])
                    reason = deferred[source_id].get(key)
                    if reason:
                        if sparse in omitted:
                            self.report['equivalent_operator_proposals'] += 1
                        else:
                            omitted[sparse] = reason
                            self.report['operator_source_policy_omissions'].append(
                                dict(call=name, kernel_plan_id=key, reason=reason))
                        continue
                changed_calls = tuple((raw[name], rep) for name, rep in sparse)
                rule = Rule.COMPOSITION
                # A proposed pair that canonicalizes to a single substitution
                # contributes the single's kernel rules only.
                if len(changed_calls) < 2:
                    rule = None
                if sparse in composed:
                    plan_id = composed[sparse].id
                    self.operator_aliases.setdefault(plan_id, []).append(list(raw.items()))
                    self.rule_ledger.emit(plan_id, changed_calls, rule, baseline_representatives=baseline_ids)
                    self.report['equivalent_operator_proposals'] += 1
                    continue
                canonical = tuple((baseline_by_call | dict(sparse)).items())
                plan = OperatorPlan(self.graph.id, canonical)
                plan.validate(self.graph, kernel_plans)
                self.operator_aliases.setdefault(plan.id, []).append(list(raw.items()))
                composed[sparse] = plan
                self.rule_ledger.emit(plan.id, changed_calls, rule, baseline_representatives=baseline_ids)
                if changed_calls:
                    continue
                # B0 remains a usable prefix if the later composition runs
                # out of time. Publish the remaining mappings together.
                attribution = self.rule_ledger.operator(plan.id)
                self._write_operator_plan(plan, attribution)
                published_rules[plan.id] = attribution
                yield plan

            limit = self.limits.operator_plan_limit
            total = len(composed)
            self.report['operator_admission'] = dict(before=total + len(omitted), eligible=total,
                deferred=len(omitted), by_reason=dict(Counter(omitted.values())))
            limited = limit is not None and total > limit
            self.report['operator_candidate_budget'] = dict(limit=limit, eligible=total,
                selected=1 if limited else total, omitted=total - 1 if limited else 0,
                all_verified_plans_included=not limited and not omitted)
            if total > 800:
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
            for plan in composed.values():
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

    def pages(self, *, operators=False):
        iterator = self.iter_operator_plans() if operators else self.iter_kernel_plans()
        page = []
        for plan in iterator:
            page.append(plan)
            if len(page) == self.limits.page_size:
                yield tuple(page); page = []
        if page: yield tuple(page)

    def _process(self, plan, phase):
        self._budget()
        if isinstance(plan, OperatorPlan):
            plan.validate(self.graph, {key: value.plan for key, value in self.variants.items()})
            # A rejected kernel must not abort independent remaining stages.
            results = {key: self._process(self.variants[key].plan, phase)
                       for key in dict.fromkeys(value for _, value in plan.assignments)}
            record = {'plan_id': plan.id, 'status': 'accepted' if all(x['status'] == 'accepted' for x in results.values())
                      else 'rejected', 'variants': results}
            write_record(self.directory / 'checks' / (plan.id + '-' + phase + '.json'), record)
            return record
        if not isinstance(plan, KernelPlan) or plan.id not in self.variants:
            raise ContractError('Plan was not generated by this collection')
        variant = self.variants[plan.id]
        result_path = self.directory / 'checks' / (plan.id + '-' + phase + '.json')
        if result_path.is_file():
            cached = json.loads(result_path.read_text())
            if cached.get('plan_id') != plan.id:
                raise ContractError('Cached candidate check belongs to another plan')
            if cached.get('status') != 'accepted':
                return cached
            if cached.get('status') == 'accepted':
                if phase in ('lower', 'lower-isa', 'lower-ttgir'):
                    from .artifacts import read_verified_variant
                    read_verified_variant(cached['artifact_directory'],stage=cached.get('artifact_stage', 'ttgir' if phase=='lower-ttgir' else 'isa'))
                elif file_sha256(cached['materialized_ttgir']) != cached['materialized_sha256']:
                    raise ContractError('Verified materialized TTGIR was modified')
            return cached
        try:
            self._budget()
            result = self.workers.run(self._request(variant.source, variant.options, phase,
                plan=asdict(plan), specification=variant.specification,
                original_pipeline=variant.original_pipeline, late_pipeline=variant.late_pipeline,
                structural_mode=variant.structural_mode,
                prepared_verification=variant.native_verification,
                artifact_root=str(self.directory / 'artifacts')))
            result.update(plan_id=plan.id, status='accepted')
            if variant.native_verification is not None:
                path = Path(result['materialized_ttgir']) if phase == 'materialize' else \
                    Path(result['artifact_directory']) / 'materialized.ttgir'
                if file_sha256(path) != variant.native_verification['materialized_sha256']:
                    raise ContractError('Lowering changed the native-verified materialization')
                if phase != 'materialize' and variant.native_verification.get('canonical_sha256') and \
                        file_sha256(Path(result['artifact_directory']) / 'final.ttgir') != \
                        variant.native_verification['canonical_sha256']:
                    raise ContractError('Lowering changed the complete normalized candidate')
        except Exception as error:
            self._budget()
            result = {'plan_id': plan.id, 'status': 'unfinished' if isinstance(error,(TimeoutError,RuntimeError)) else 'rejected',
                      'execution_status':'timed_out' if isinstance(error,TimeoutError) else 'failed',
                      'error_type': type(error).__name__, 'reason': str(error)}
        write_record(result_path, result)
        return result

    def materialize(self, plan):
        return self._process(plan, 'materialize')

    def lower(self, plan):
        return self._process(plan, 'lower')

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

    def lower_executable(self, plan):
        result = self.lower_ttgir_for_model(plan)
        return self.workers.run({'schema':'hcu-candidate-worker.v1', 'phase':'continue-isa',
            'artifact_directory':result['artifact_directory'], 'artifact_root':str(self.directory/'artifacts')})


def call_hash(source):
    return _file_identity(source.ttir)


def generate_layout_candidates(graph, sources, directory, limits=None, *, deadline=None):
    """Construct a model-free collection. Iteration never executes a candidate."""
    return CandidateCollection(graph, sources, directory, limits,deadline=deadline)

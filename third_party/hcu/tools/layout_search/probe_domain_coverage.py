#!/usr/bin/env python3
"""Offline physical-reference coverage of GENERIC finite compiler domains.

Reference layouts are used only after candidate generation, never as seeds or
model winner rules. This test compares ordered bases (including zero bases),
not encoding spellings. Anchor-multiset coverage is not whole-program semantic
or performance equivalence. Each topology is a crash-isolated CPU worker.
"""
import argparse
import itertools
from collections import Counter
import json
import os
import signal
from pathlib import Path
import resource
import subprocess
import sys
import time
from probe_inputs import source_record_options


def physical_key(kind, tensor):
    from candidate_audit import physical_key as key
    return key(kind, tensor)


def catalog_anchors(catalog, trace_roots=False):
    from candidate_audit import catalog_anchors as anchors
    return anchors(catalog, trace_roots)


def reference_anchors(path):
    data = json.loads(Path(path).read_text()); values = []
    for op in data['operations']:
        if op['kind'] in ('load', 'store', 'reduce'):
            values.extend(physical_key(op['kind'], tensor) for tensor in op['tensors'])
        elif op['kind'] == 'dot':
            values.append(json.dumps(['dot', sorted(physical_key('dot-port', tensor) for tensor in op['tensors'])]))
    waves = tuple(int(value) for value in data['num_warps'])
    if len(waves) != 1: raise ValueError('A reference must describe one complete kernel topology')
    return waves[0], Counter(values)


def worker(record, output, limit, lower_matches, candidate_mode=False):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    from dataclasses import asdict
    from triton.backends.hcu.layout_search.compiler import KernelCompiler
    from triton.backends.hcu.layout_search.diagnostics.domains import build_kernel_domain
    compiler = KernelCompiler(record['ttir'], source_record_options(record),
                              candidate_mode=candidate_mode, heuristic_facts=True)
    begin = time.monotonic()
    (output / 'catalog.json').write_text(json.dumps(compiler.catalog, indent=2))
    if candidate_mode:
        from types import SimpleNamespace
        from triton.backends.hcu.layout_search.candidate_discovery import discover_closure
        from triton.backends.hcu.layout_search.candidate_regions import bind_late_contexts
        from triton.backends.hcu.layout_search.candidate_space import LocalCandidateSpace
        from triton.backends.hcu.layout_search.domains import _typed_plan
        from triton.backends.hcu.layout_search.contracts import identity
        from triton.backends.hcu.layout_search.diagnostics.planner import VariantChoice
        early_compiler = compiler
        from triton.backends.hcu.layout_search.native import baseline_materialization
        original_compiler = KernelCompiler(record['ttir'], source_record_options(record),
                                           candidate_cap=1, original_pipeline=True)
        original_spec = baseline_materialization(original_compiler.catalog)
        original_plan = _typed_plan(original_compiler, original_spec)
        specifications = {original_plan.id: original_spec}
        choices = [VariantChoice(original_plan, 'original-pipeline')]
        plan_compilers = {original_plan.id: original_compiler}
        plan_stages = {original_plan.id: False}; recipe_aliases = {original_plan.id: ['original-pipeline']}
        compilers = [early_compiler]
        if any(op['kind'] == 'coupled-compute' for op in early_compiler.catalog['operations']):
            compilers.append(KernelCompiler(record['ttir'], source_record_options(record),
                candidate_mode=True, late_pipeline=True, heuristic_facts=True))
        exhausted = True; closure_requests = 0; closure_truncated = False; rejections = 0; affected = 0
        spaces = []
        discovered = []
        for current in compilers:
            late = current.late_pipeline
            if late: (output / 'late-catalog.json').write_text(json.dumps(current.catalog, indent=2))
            closure, memo, guidance = discover_closure(current.catalog, current.infer, 200000)
            space = LocalCandidateSpace(current.catalog, closure, memo, late_pipeline=late); spaces.append(space)
            discovered.append((current, space, closure, memo))
        bind_late_contexts([(space, current, {'num_warps': current.options.num_warps})
                            for current, space, _, _ in discovered], compiler.source_identity)
        for current, space, closure, memo in discovered:
            late = current.late_pipeline
            iterator = space.iter_specifications(); stage_exhausted = False
            stage_choices = []
            for _ in (range(limit) if limit else itertools.count()):
                try: spec, family = next(iterator)
                except StopIteration: stage_exhausted = True; break
                plan = _typed_plan(current, spec)
                specifications[plan.id] = spec; choices.append(VariantChoice(plan, family)); stage_choices.append(plan)
                plan_compilers[plan.id] = current; plan_stages[plan.id] = late
            iterator.close(); exhausted &= stage_exhausted
            for plan in stage_choices:
                recipe_aliases[plan.id] = sorted(space.recipe_aliases[identity(specifications[plan.id])])
            closure_requests += closure.requests; closure_truncated |= closure.truncated
            rejections += len(memo.errors); affected += len(space.variables)
        compiler = early_compiler
        domain = SimpleNamespace(native_specifications=specifications, choices=choices,
            baseline_id=choices[0].plan.id, closure_requests=closure_requests,
            closure_truncated=closure_truncated, candidate_budget_truncated=not exhausted,
            composition_count=0, pin_intent_count=affected,
            rejected_roots=(), native_rejections=rejections)
    else:
        domain = build_kernel_domain(compiler, max_plans=limit or 32, domain_cap=96)
        specifications = domain.native_specifications
    (output / 'domain.json').write_text(json.dumps({'baseline_id': domain.baseline_id,
        'choices': [{'plan': asdict(choice.plan), 'family': choice.family,
                     'late_pipeline': plan_stages[choice.plan.id] if candidate_mode else False} for choice in domain.choices],
        'specifications': specifications}, indent=2))
    (output / 'domain-index.json').write_text(json.dumps({
        'schema': 'hcu-frozen-kernel-domain.v1', 'baseline_id': domain.baseline_id,
        'source_sha256': compiler.source_identity, 'source_ttir': str(compiler.source),
        'operation_kinds': sorted({op['kind'] for op in compiler.catalog['operations']}),
        'choices': [{'id': choice.plan.id, 'family': choice.family,
                     'recipes': recipe_aliases[choice.plan.id] if candidate_mode else [choice.family],
                     'late_pipeline': plan_stages[choice.plan.id] if candidate_mode else False}
                    for choice in domain.choices],
        'closure_truncated': domain.closure_truncated,
        'enumeration_exhausted': not domain.candidate_budget_truncated}, indent=2))
    # Only now open reference bytes, after the finite domain is frozen.
    references = {name: reference_anchors(path) for name, path in record.get('references', {}).items()}
    trace_references = {}; address_references = {}; allocation_references = {}; shared_bytes_references = {}
    def allocations(catalog):
        return [port['type'] for op in catalog['operations'] if op['name'] == 'ttg.local_alloc'
                for port in op['results']]
    for name, path in record.get('reference_ir', {}).items():
        module = compiler.ir.parse_mlir_module(str(path), compiler.context); module.context = compiler.context
        traced = json.loads(compiler.hcu.layout.analyze(module, 1))
        trace_references[name] = (traced['num_warps'], catalog_anchors(traced, trace_roots=True))
        address_references[name] = catalog_anchors(traced, trace_roots='address')
        allocation_references[name] = allocations(traced)
        shared = json.loads(Path(record['references'][name]).read_text()).get('shared_contract', {})
        shared_bytes_references[name] = shared.get('shared_bytes')
    matches = {name: [] for name in references}; coverage = []; lowered_names = set(); ownership_lowered_names = set()
    planning_compiler = compiler
    for plan_id, spec in specifications.items():
        compiler = plan_compilers[plan_id] if candidate_mode else planning_compiler
        try:
            module = compiler.materialize(spec)
            if not module.verify(): raise RuntimeError('A generated candidate failed MLIR verification')
            actual_catalog = json.loads(compiler.hcu.layout.analyze(module, 1))
            actual = catalog_anchors(actual_catalog)
            actual_traced = catalog_anchors(actual_catalog, trace_roots=True) if trace_references else Counter()
            actual_addresses = catalog_anchors(actual_catalog, trace_roots='address') if trace_references else Counter()
        except Exception as error:
            coverage.append({'plan_id': plan_id, 'native_rejected': True,
                             'error_type': type(error).__name__, 'reason': str(error)})
            continue
        plan_matches = [name for name, (waves, expected) in references.items()
                        if waves == compiler.options.num_warps and expected and (
                            (name in trace_references and not set(address_references[name]) - set(actual_addresses)) or
                            (name not in trace_references and not set(expected) - set(actual)))]
        for name in plan_matches: matches[name].append(plan_id)
        result = {'plan_id': plan_id, 'anchor_counter': dict(actual),
                  'anchor_trace_counter': dict(actual_traced),
                  'reference_ownership_signatures_present_pre_lowering': plan_matches}
        needed = set(plan_matches) - lowered_names
        if lower_matches and (needed or (candidate_mode and plan_id == original_plan.id)):
            try:
                artifact = compiler.lower(spec, output / 'variants')
                final = compiler.ir.parse_mlir_module(str(artifact.directory / 'final.ttgir'), compiler.context)
                final.context = compiler.context
                final_catalog = json.loads(compiler.hcu.layout.analyze(final, 1))
                final_anchors = catalog_anchors(final_catalog)
                final_traced = catalog_anchors(final_catalog, trace_roots=True) if trace_references else Counter()
                final_addresses = catalog_anchors(final_catalog, trace_roots='address') if trace_references else Counter()
                ownership_survived = [name for name in needed if name in address_references
                                      and not address_references[name] - final_addresses]
                ownership_lowered_names.update(ownership_survived)
                survived = [name for name in needed if (
                    (name not in trace_references and not references[name][1] - final_anchors) or
                    (name in trace_references and not trace_references[name][1] - final_traced
                     and Counter(allocation_references[name]) == Counter(allocations(final_catalog))
                     and (shared_bytes_references[name] is None or
                          shared_bytes_references[name] == artifact.metadata.get('shared'))))]
                result['lowering'] = {'artifact_id': artifact.id, 'directory': str(artifact.directory),
                    'survival_certificate': artifact.certificate['passed'], 'final_reference_anchor_matches': survived,
                    'final_global_compute_ownership_matches': ownership_survived,
                    'shared_allocations': allocations(final_catalog), 'shared_bytes': artifact.metadata.get('shared')}
                if candidate_mode:
                    result['lowering']['hsaco'] = str(compiler.finalize_binary(artifact))
                    result['lowering']['kernel_plan'] = asdict(_typed_plan(compiler, spec))
                lowered_names.update(survived)
            except Exception as error:
                result['lowering'] = {'error_type': type(error).__name__, 'reason': str(error)}
        coverage.append(result)
    result = {'schema': 'hcu-domain-reference-coverage.v1', 'gpu_execution': False, 'candidate_mode': candidate_mode,
        'full_target_acceptance': False,
        'abi_root_and_dot_port_matching': bool(trace_references),
        'reference_authority': 'reparsed original TTGIR (saved legacy JSON is diagnostic only)' if trace_references else 'saved physical JSON',
        'reference_bytes_consumed_after_domain_frozen': True,
        'pre_lowering_match_ignores_pipeline_clone_multiplicity': True,
        'pre_lowering_provenance': 'global-address/dot/reduction only; future pipeline LDS anchors are checked in final IR',
        'final_match_requires_full_reference_anchor_multiset': True,
        'shared_allocation_match': 'typed_multiset; declaration order is not ownership', 'id': record['id'],
        'num_warps': planning_compiler.options.num_warps, 'unique_complete_plans': len(specifications),
        'composition_count': domain.composition_count, 'pin_intent_count': domain.pin_intent_count,
        'candidate_policy': 'anchor-frontier.v4' if candidate_mode else 'legacy',
        'source_roots': sum(len(space.roots) for space in spaces) if candidate_mode else None,
        'closure_requests': domain.closure_requests, 'closure_truncated': domain.closure_truncated,
        'candidate_budget_truncated': domain.candidate_budget_truncated,
        'rejected_roots': domain.rejected_roots, 'native_rejections': domain.native_rejections,
        'original_artifact': (next((item.get('lowering') for item in coverage
                                    if item['plan_id'] == original_plan.id), None) if candidate_mode else None),
        'reference_anchor_matches': matches, 'references_lowered_and_preserved': sorted(lowered_names),
        'references_global_compute_ownership_preserved': sorted(ownership_lowered_names),
        'global_compute_match_excludes_pipeline_created_shared_anchors': True,
        'plans': coverage, 'elapsed_seconds': time.monotonic() - begin}
    (output / 'coverage.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key not in ('plans', 'rejected_roots')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--case-json', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-plans', type=int, default=0,
                        help='0 exhausts the constrained candidate set; positive limits are diagnostic prefixes')
    parser.add_argument('--timeout', type=int, default=1800)
    parser.add_argument('--lower-matches', action='store_true')
    parser.add_argument('--candidate-mode', action='store_true')
    parser.add_argument('--require-reference-coverage', action='store_true')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    if args.case_json:
        worker(json.loads(args.case_json.read_text()), args.output, args.max_plans, args.lower_matches, args.candidate_mode)
        return
    records = json.loads(args.request.read_text())['cases']; summary = []
    for index, record in enumerate(records):
        topology_options = source_record_options(record)
        for waves in record.get('topologies', [topology_options.get('num_warps', 4)]):
            work = args.output / ('%02d-w%d' % (index, waves))
            item = dict(record, options=dict(record.get('options', {}), num_warps=waves))
            case_file = work.with_suffix('.input.json'); case_file.write_text(json.dumps(item, indent=2))
            log = work.with_suffix('.log')
            command = [sys.executable, '-B', __file__, '--case-json', str(case_file), '--output', str(work),
                       '--max-plans', str(args.max_plans)]
            if args.lower_matches: command.append('--lower-matches')
            if args.candidate_mode: command.append('--candidate-mode')
            with log.open('wb') as stream:
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                try: status = process.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait(); status = 124
            entry = {'id': record['id'], 'num_warps': waves, 'exit_code': status, 'output': str(work), 'log': str(log)}
            if status == 0:
                result = json.loads((work / 'coverage.json').read_text())
                entry.update({key: result[key] for key in ('unique_complete_plans', 'reference_anchor_matches',
                             'references_lowered_and_preserved', 'references_global_compute_ownership_preserved', 'elapsed_seconds')})
            else:
                print(log.read_bytes()[-2000:].decode(errors='replace'), flush=True)
            summary.append(entry); print(json.dumps(entry), flush=True)
            (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    missing = {}; missing_ownership = {}
    for record in records:
        reached = set()
        for item in summary:
            if item['id'] != record['id'] or item['exit_code']: continue
            reached.update(item['references_lowered_and_preserved'] if args.lower_matches else
                           (name for name, matches in item['reference_anchor_matches'].items() if matches))
        absent = set(record.get('references', {})) - reached
        if absent: missing[record['id']] = sorted(absent)
        ownership = {name for item in summary if item['id'] == record['id'] and not item['exit_code']
                     for name in item.get('references_global_compute_ownership_preserved', ())}
        if set(record.get('references', {})) - ownership:
            missing_ownership[record['id']] = sorted(set(record.get('references', {})) - ownership)
    (args.output / 'missing-references.json').write_text(json.dumps(missing, indent=2))
    (args.output / 'missing-global-compute-references.json').write_text(json.dumps(missing_ownership, indent=2))
    raise SystemExit(1 if any(item['exit_code'] != 0 for item in summary) else
                     2 if args.require_reference_coverage and missing else 0)


if __name__ == '__main__': main()

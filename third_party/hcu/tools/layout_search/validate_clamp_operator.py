#!/usr/bin/env python3
"""Sequential OFFLINE acceptance of one explicitly bounded clamp phase.

The real, unchanged pointwise-generated JIT function and captured launch ABI are
used. This is an explicit phase boundary, not a claim to interpret arbitrary
pointwise_dynamic/autograd Python. No reference layout or timing is read until
whole-operator search has committed. Preparation and reload first execute the
official kernel on real inputs, then reuse the verified search result.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict
import importlib.util
import json
import math
from pathlib import Path
import sys
import traceback


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def phase_boundary(kernel):
    # A real callable, interpreted from source at prepare/reload and replayed
    # with real tensors. No fake-tensor execution or manually fabricated graph.
    def captured_phase(arguments, grid, options):
        kernel[grid](**arguments, **options)
    return captured_phase


def input_specs(case):
    from triton.backends.hcu.layout_search.contracts import TensorSpec
    from triton.backends.hcu.layout_search.host import dtype_name
    result = {}
    for name, value in case['capture']['arguments'].items():
        if type(value) is not dict:
            result[name] = value
            continue
        aliases = value.get('aliases_input_storage', [])
        storage = 'input:' + ','.join(map(str, aliases)) if aliases else 'private:' + name
        dtype = dtype_name(value['dtype']); offset = value.get('storage_offset', 0)
        width = {'fp16': 2, 'bf16': 2, 'fp32': 4}[dtype]
        result[name] = TensorSpec(name, tuple(value['shape']), dtype, tuple(value['stride']), storage,
                                  offset, alignment=math.gcd(16, offset * width))
    return {'arguments': result, 'grid': tuple(case['capture']['grid']),
            'options': dict(case['capture']['options'])}


def cases_and_groups(inputs, include_guards=False):
    from triton.backends.hcu.layout_search.contracts import identity
    rows = json.loads((inputs / 'cases.json').read_text())['cases']
    rows = [dict(row, formal_index=index, acceptance_scope='original_formal') for index, row in enumerate(rows)]
    if include_guards:
        # Test-only metadata changes: retain the exact device function, logical
        # tile, math and original non-search launch options. Not production rules.
        representatives = {}
        for row in rows: representatives.setdefault((row['phase'], row['dtype']), row)
        for (phase, dtype), original in representatives.items():
            if dtype != 'float16': continue
            for shape, step in (((2, 31, 7), 1), ((16, 257, 17), 1), ((3, 35, 9), 2)):
                row = copy.deepcopy(original); capture = row['capture']; row['shape'] = list(shape)
                row['view'] = 'contiguous' if step == 1 else 'strided-step2'
                row['acceptance_scope'] = 'held_out'; row['boundary'] = True
                row['id'] += '-guard-' + 'x'.join(map(str, shape)) + '-s' + str(step)
                row['formal_index'] = len(rows); dense = (shape[1] * shape[2] * step, shape[2] * step, step)
                for name, value in capture['arguments'].items():
                    if type(value) is not dict: continue
                    value['shape'] = list(shape)
                    if any(value['stride']): value['stride'] = list(dense)
                    for axis, stride in enumerate(value['stride']):
                        capture['arguments'][name.removesuffix('_ptr') + '_stride' + str(axis)] = stride
                for axis, extent in enumerate(shape): capture['arguments']['s' + str(axis)] = extent
                capture['arguments']['num_tasks'] = math.prod(shape)
                tiles = [capture['arguments']['tile_size' + str(axis)] for axis in range(3)]
                capture['grid'] = [math.prod(-(-n // tile) for n, tile in zip(shape, tiles)), 1, 1]
                rows.append(row)
    groups = {}
    for row in rows:
        specs = input_specs(row)
        key = row['phase'] + '-' + row['dtype']
        if row['acceptance_scope'] != 'original_formal': key += '-' + identity(specs)[:12]
        group = groups.setdefault(key, {'specs': specs, 'rows': []})
        if identity(group['specs']) != identity(specs): raise ValueError('Unsafe specialization grouping')
        group['rows'].append(row)
    return groups


def device_kernel(inputs, row):
    module = load_file('clamp_frozen_device_source', inputs / 'tle_kernels.py')
    kernel = getattr(module, row['capture']['name'])
    if set(kernel.arg_names) != set(row['capture']['arguments']):
        raise ValueError('Captured argument ABI differs from actual JIT signature')
    return kernel


def actual_inputs(inputs, row):
    oracle = load_file('clamp_original_formal_oracle', inputs / 'oracle.py')
    return {'arguments': oracle.inputs(row), 'grid': tuple(row['capture']['grid']),
            'options': dict(row['capture']['options'])}


def prepare(args, group):
    from triton.backends.hcu.layout_search import prepare_operator, save_prepared_operator
    from triton.backends.hcu.layout_search.search import SearchLimits
    kernel = device_kernel(args.inputs, group['rows'][0])
    prepared = prepare_operator(phase_boundary(kernel), actual_inputs(args.inputs, group['rows'][0]), args.output,
        limits=SearchLimits(topologies=tuple(args.topologies), wall_time_seconds=args.wall_time))
    save_prepared_operator(prepared)
    report = json.loads(prepared.bundle.report_path.read_text())
    result = {'schema': 'hcu-clamp-preparation.v1', 'group': args.group, 'formal_cases': [row['id'] for row in group['rows']],
        'boundary': 'explicit_complete_single_kernel_phase', 'candidate_gpu_execution': False,
        'reference_layouts_read_by_selector': False, 'operator_timings_used': False,
        'graph_id': prepared.extraction.graph.id, 'selection': asdict(prepared.bundle.choice),
        'complete_pool_size': len(report['candidate_pool']['plans']),
        'compiled_variants': len(report['lowering']['compiled_variants']),
        'model_candidate_count': report['lowering']['model_candidate_count'],
        'selected_warps': {call: artifact.metadata['num_warps'] for call, artifact in prepared.bundle.artifacts.items()}}
    (args.output / 'preparation.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


def coverage(args, group):
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from probe_domain_coverage import catalog_anchors, reference_anchors
    report = json.loads((args.output / 'search/report.json').read_text())
    row = group['rows'][0]
    if row['acceptance_scope'] != 'original_formal': return None
    key = row['phase'] + '-' + row['dtype']
    references = json.loads((args.inputs / 'references.json').read_text())[key]
    references = {name: reference_anchors(args.inputs / path) for name, path in references.items()}
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    witnesses = {name: [] for name in references}
    for variant, artifact in report['lowering']['compiled_variants'].items():
        path = Path(artifact['directory']); context = ir.context(); ir.load_dialects(context); backend.load_dialects(context)
        module = ir.parse_mlir_module(str(path / 'final.ttgir'), context); module.context = context
        catalog = json.loads(hcu.layout.analyze(module, 1)); anchors = catalog_anchors(catalog)
        certificate = json.loads((path / 'lowered-certificate.json').read_text())
        waves = json.loads((path / 'compiler-metadata.json').read_text())['num_warps']
        for name, (expected_waves, expected) in references.items():
            if waves != expected_waves or expected - anchors or not certificate['passed']: continue
            plans = [plan['id'] for plan in report['candidate_pool']['plans'] if dict(plan['assignments'])['call0'] == variant]
            witnesses[name].append({'variant_id': variant, 'artifact_id': artifact['artifact_id'],
                'complete_plan_stages': {plan: report['lowering']['complete_plan_stages'][plan] for plan in plans},
                'survival_certificate_passed': True})
    result = {'schema': 'hcu-clamp-coverage.v1', 'group': args.group,
        'reference_bytes_read_only_after_commit': True, 'ordered_bases_and_full_multiset': True,
        'witnesses': witnesses, 'all_references_in_evaluated_pool': all(any(
            any(stage['model_evaluated'] for stage in item['complete_plan_stages'].values()) for item in values)
            for values in witnesses.values())}
    (args.output / 'coverage.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'group': args.group, 'reference_matches': {key: len(value) for key, value in witnesses.items()},
        'all_references_in_evaluated_pool': result['all_references_in_evaluated_pool']}), flush=True)
    return result


def compare_outputs(torch, values, expected):
    errors = {}
    for name, reference in expected.items():
        actual = values[name]
        # Exact original formal checker; never relax dtype-specific tolerances.
        atol = 1e-4 if actual.dtype != torch.float32 else 1e-5
        rtol = 0.016 if actual.dtype == torch.bfloat16 else 0.001
        torch.testing.assert_close(actual, reference, atol=atol, rtol=rtol)
        errors[name] = float((actual.float() - reference.float()).abs().max())
    return errors



def memory_guards(torch, values, outputs):
    """Offline byte-exact input and output-redzone guards, not model evidence."""
    guards = []
    for name, tensor in values.items():
        if not isinstance(tensor, torch.Tensor): continue
        width = tensor.element_size(); count = tensor.untyped_storage().nbytes() // width
        storage = torch.as_strided(tensor, (count,), (1,), 0).view(torch.uint8).reshape(count, width)
        if name in outputs:
            offsets = torch.full(tensor.shape, tensor.storage_offset(), dtype=torch.int64, device=tensor.device)
            for axis, (extent, stride) in enumerate(zip(tensor.shape, tensor.stride())):
                shape = [1] * tensor.ndim; shape[axis] = extent
                offsets += torch.arange(extent, device=tensor.device).reshape(shape) * stride
            protected = torch.ones(count, dtype=torch.bool, device=tensor.device)
            protected[offsets.reshape(-1)] = False
            guards.append((name + ':output-redzone', storage, protected, storage[protected].clone()))
        else:
            guards.append((name + ':input-storage', storage, None, storage.clone()))
    return guards


def check_memory_guards(torch, guards):
    for name, storage, protected, expected in guards:
        actual = storage if protected is None else storage[protected]
        if not torch.equal(actual, expected): raise AssertionError('Unexpected memory mutation: ' + name)


def run(args, group):
    import torch
    from triton.backends.hcu.layout_search import load_prepared_operator
    from triton.backends.hcu.layout_search.runtime import (load_selected_variant, exported_variant_abi,
                                                          bind_exported_arguments)
    kernel = device_kernel(args.inputs, group['rows'][0]); boundary = phase_boundary(kernel)
    prepared = load_prepared_operator(boundary, actual_inputs(args.inputs, group['rows'][0]), args.output)
    oracle = load_file('clamp_original_formal_oracle', args.inputs / 'oracle.py')
    timing = load_file('clamp_original_formal_measurement', args.inputs / 'measurement.py')
    report = json.loads(prepared.bundle.report_path.read_text())
    # Selected replay validates the same ordinary JIT specialization.
    cache_before = len(kernel.device_caches)
    candidate_records = list(report['lowering']['compiled_variants'].values()) if args.all_candidates else []
    candidates = [(record, load_selected_variant(Path(record['directory'])),
                   exported_variant_abi(Path(record['directory']))) for record in candidate_records]
    result = {'schema': 'hcu-clamp-gpu-acceptance.v1', 'group': args.group,
        'candidate_execution': 'explicit_offline_only', 'timings_used_by_selector': False,
        'prepared_reload': 'verified_without_search_or_lowering', 'cases': [],
        'selection': asdict(prepared.bundle.choice), 'selected_warps':
            {call: artifact.metadata['num_warps'] for call, artifact in prepared.bundle.artifacts.items()}}
    for row in group['rows']:
        checks = []; case_result = {'case': row['id'], 'scope': row['acceptance_scope'], 'numeric': checks}
        result['cases'].append(case_result)
        try:
            for seed_offset in range(args.seeds):
                seed = 41000 + row['formal_index'] + seed_offset * 10000; torch.manual_seed(seed)
                values = oracle.inputs(row); expected = oracle.reference(row, values)
                # Include exact endpoints and representable neighbours in guard
                # inputs too, including non-contiguous tensors (reshape may copy).
                if row['acceptance_scope'] == 'held_out':
                    limit = row['limit']
                    for name in ('in0_ptr', 'in1_ptr'):
                        for index, value in enumerate((-limit-1, -limit, 0, limit, limit+1)):
                            values[name][0, 0, index] = value
                    expected = oracle.reference(row, values)
                guards = memory_guards(torch, values, expected)
                for name in expected: values[name].fill_(float('nan'))
                prepared(values, tuple(row['capture']['grid']), row['capture']['options']); torch.cuda.synchronize()
                check_memory_guards(torch, guards)
                checks.append({'seed': seed, 'version': 'selected', 'max_abs_error': compare_outputs(torch, values, expected)})
                for record, candidate, abi in candidates:
                    for name in expected: values[name].fill_(float('nan'))
                    native = bind_exported_arguments(abi, values)
                    candidate[tuple(row['capture']['grid'])](*native); torch.cuda.synchronize()
                    check_memory_guards(torch, guards)
                    checks.append({'seed': seed, 'version': record['artifact_id'],
                                   'max_abs_error': compare_outputs(torch, values, expected)})
            if len(kernel.device_caches) != cache_before:
                raise AssertionError('Selected replay compiled through ordinary JIT')
            if args.measure:
                # Untouched feature-off external control, not a producer seed.
                torch.manual_seed(41000 + row['formal_index']); values = oracle.inputs(row)
                grid = tuple(row['capture']['grid']); options = row['capture']['options']
                boundary(values, grid, options); prepared(values, grid, options); torch.cuda.synchronize()
                workloads = [timing.Workload('original_tle_feature_off', lambda: boundary(values, grid, options)),
                             timing.Workload('model_selected_complete_phase', lambda: prepared(values, grid, options))]
                for record, candidate, abi in candidates:
                    native = bind_exported_arguments(abi, values)
                    workloads.append(timing.Workload('offline_candidate_' + record['artifact_id'][:12],
                        lambda candidate=candidate, native=native: candidate[grid](*native)))
                case_result['performance'] = timing.measure(workloads)
                # The external control legitimately filled normal JIT caches;
                # subsequent selected-only checks must still leave them alone.
                cache_before = len(kernel.device_caches)
            case_result['status'] = 'passed'
        except Exception:
            case_result['status'] = 'failed'; case_result['traceback'] = traceback.format_exc()
        (args.output / 'gpu-result.json').write_text(json.dumps(result, indent=2))
        print(json.dumps({'case': row['id'], 'status': case_result['status'],
                          'numeric_checks': len(checks)}), flush=True)
        if case_result['status'] == 'failed': print(case_result['traceback'], flush=True)
    result['failed_cases'] = sum(row['status'] != 'passed' for row in result['cases'])
    (args.output / 'gpu-result.json').write_text(json.dumps(result, indent=2))
    return bool(result['failed_cases'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--group')
    parser.add_argument('--mode', choices=('list', 'prepare', 'coverage', 'run'), required=True)
    parser.add_argument('--include-guards', action='store_true')
    parser.add_argument('--topologies', nargs='+', type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument('--wall-time', type=int, default=3600)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--all-candidates', action='store_true')
    parser.add_argument('--measure', action='store_true')
    args = parser.parse_args(); args.inputs = args.inputs.resolve()
    groups = cases_and_groups(args.inputs, args.include_guards)
    if args.mode == 'list':
        print(json.dumps({key: {'cases': len(value['rows']), 'scope': value['rows'][0]['acceptance_scope']}
                          for key, value in groups.items()}, indent=2)); return 0
    if args.group not in groups or args.output is None: parser.error('A valid --group and --output are required')
    args.output = args.output.resolve(); group = groups[args.group]
    if args.mode == 'prepare': prepare(args, group)
    elif args.mode == 'coverage': coverage(args, group)
    else: return run(args, group)
    return 0


if __name__ == '__main__': sys.exit(main())

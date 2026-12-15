#!/usr/bin/env python3
"""Real-input official JIT capture -> joint selection -> selected replay.

This test wrapper invokes the original, supplied RMS JIT device function. It is
not imported by compiler policy/model code and contains no candidate layout.
GPU replay is opt-in and must hold the established physical-device lock outside
this process. Preparation itself executes no candidate kernels.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

RMS = None
# These globals are needed by the actual source wrapper and AST interpreter.
import torch
import triton


def rms_operator(x, weight, eps):
    m, n = x.shape
    output = torch.empty_like(x)
    inverse = torch.empty((m,), dtype=torch.float32, device=x.device)
    RMS[(m,)](output, inverse, x, weight,
              output.stride(0), output.stride(1), x.stride(0), x.stride(1), n, eps,
              BLOCK_SIZE=triton.next_power_of_2(n), num_warps=4, num_stages=2, waves_per_eu=1)
    return output, inverse


def main():
    global RMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel-file', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--measurement-module', type=Path)
    parser.add_argument('--measure-all-candidates', action='store_true')
    parser.add_argument('--rows', type=int, default=1)
    parser.add_argument('--columns', type=int, default=128)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kernel_file.parent))
    spec = importlib.util.spec_from_file_location('rms_original_device_source', args.kernel_file)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
    RMS = module.rms_norm_kernel
    from triton.backends.hcu.layout_search import prepare_operator
    from triton.backends.hcu.layout_search.search import SearchLimits
    m, n = args.rows, args.columns
    prepared = prepare_operator(rms_operator, {
        'x': torch.randn((m, n), device='cuda', dtype=torch.bfloat16),
        'weight': torch.randn((n,), device='cuda', dtype=torch.bfloat16), 'eps': 1e-5},
        args.output, limits=SearchLimits())
    result = {'schema': 'hcu-rms-source-probe.v1', 'decision_gpu_execution': False,
        'status': prepared.bundle.choice.status, 'plan': prepared.bundle.choice.plan_id,
        'num_warps': {call: artifact.metadata['num_warps'] for call, artifact in prepared.bundle.artifacts.items()},
        'schedule': list(prepared.extraction.graph.schedule), 'checks': []}
    if args.measurement_module and not args.run:
        raise ValueError('Offline performance measurement requires explicit --run')
    if args.measure_all_candidates and not args.measurement_module:
        raise ValueError('Candidate execution is permitted only in explicit offline measurement mode')
    if args.run:
        result['jit_cache_entries_before_replay'] = len(RMS.device_caches)
        for seed in (17130, 17131, 17132):
            torch.manual_seed(seed)
            x = torch.randn((m, n), device='cuda', dtype=torch.bfloat16)
            weight = torch.randn((n,), device='cuda', dtype=torch.bfloat16)
            expected_inverse = torch.rsqrt(x.float().square().mean(-1) + 1e-5)
            expected = (x.float() * expected_inverse[:, None]).to(x.dtype) * weight
            output, inverse = prepared(x, weight, 1e-5)
            torch.cuda.synchronize()
            torch.testing.assert_close(output, expected, atol=0.03, rtol=0.03)
            torch.testing.assert_close(inverse, expected_inverse, atol=0.03, rtol=0.03)
            result['checks'].append({'seed': seed, 'passed': True, 'scope': 'selected_source_wrapper'})
    if args.run:
        result['jit_cache_entries_after_replay'] = len(RMS.device_caches)
        if result['jit_cache_entries_after_replay'] != result['jit_cache_entries_before_replay']:
            raise AssertionError('Selected replay entered the ordinary per-kernel JIT compilation/cache path')
    if args.measurement_module:
        from triton.backends.hcu.layout_search.runtime import load_selected_variant, exported_variant_abi, bind_exported_arguments
        timing_spec = importlib.util.spec_from_file_location('frozen_formal_measurement', args.measurement_module)
        timing = importlib.util.module_from_spec(timing_spec); sys.modules[timing_spec.name] = timing; timing_spec.loader.exec_module(timing)
        x = torch.randn((m, n), device='cuda', dtype=torch.bfloat16)
        weight = torch.randn((n,), device='cuda', dtype=torch.bfloat16)
        output = torch.empty_like(x); inverse = torch.empty((m,), device='cuda', dtype=torch.float32)
        # Precompile the untouched feature-off path before graph capture. No
        # original-layout or measured-winner policy enters the new selector.
        rms_operator(x, weight, 1e-5); prepared(x, weight, 1e-5); torch.cuda.synchronize()
        workloads = [timing.Workload('original_tle_feature_off', lambda: rms_operator(x, weight, 1e-5)),
                     timing.Workload('model_selected_operator_source', lambda: prepared(x, weight, 1e-5))]
        if args.measure_all_candidates:
            search_report = json.loads(prepared.bundle.report_path.read_text())
            values = {'out_ptr': output, 'INV_RMS': inverse, 'in_ptr': x, 'w_ptr': weight,
                      'y_stride_r': output.stride(0), 'y_stride_c': output.stride(1),
                      'x_stride_r': x.stride(0), 'x_stride_c': x.stride(1), 'N': n, 'eps': 1e-5}
            result['offline_candidate_checks'] = []
            expected_inverse = torch.rsqrt(x.float().square().mean(-1) + 1e-5)
            expected = (x.float() * expected_inverse[:, None]).to(x.dtype) * weight
            for record in search_report['lowering']['compiled_variants'].values():
                path = Path(record['directory']); candidate = load_selected_variant(path)
                native = bind_exported_arguments(exported_variant_abi(path), values)
                candidate[(m, 1, 1)](*native); torch.cuda.synchronize()
                torch.testing.assert_close(output, expected, atol=0.03, rtol=0.03)
                torch.testing.assert_close(inverse, expected_inverse, atol=0.03, rtol=0.03)
                label = 'offline_candidate_' + record['artifact_id'][:12]
                result['offline_candidate_checks'].append({'id': record['artifact_id'], 'label': label, 'passed': True})
                workloads.append(timing.Workload(label, lambda candidate=candidate, native=native: candidate[(m, 1, 1)](*native)))
        result['performance'] = timing.measure(workloads)
        result['timing_labels_used_by_selector'] = False
    (args.output / 'source-probe-result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != 'performance'}))
    if 'performance' in result:
        print(json.dumps({'pooled_medians_us': {key: record['pooled']['median_us'] for key, record in result['performance'].items()}}))


if __name__ == '__main__': main()

#!/usr/bin/env python3
"""Real-source RMS test of model-free generation, lowering and offline replay.

No layout literals or preferred plan are supplied. GPU execution requires an
explicit --run, with the established physical-device lock held by the caller.
This is a test adapter, not a production shape/kernel policy.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import torch
import triton

RMS = None


def rms_operator(x, weight, eps):
    m, n = x.shape
    output = torch.empty_like(x)
    inverse = torch.empty((m,), dtype=torch.float32, device=x.device)
    RMS[(m,)](output, inverse, x, weight, output.stride(0), output.stride(1),
              x.stride(0), x.stride(1), n, eps,
              BLOCK_SIZE=triton.next_power_of_2(n), num_warps=4, num_stages=2, waves_per_eu=1)
    return output, inverse


def main():
    global RMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kernel-file', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--rows', type=int, default=1)
    parser.add_argument('--columns', type=int, default=128)
    parser.add_argument('--plans', type=int, default=12)
    parser.add_argument('--topologies', default='1,4')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.plans < 1: raise ValueError('plans must be positive')
    spec = importlib.util.spec_from_file_location('original_rms_candidate_device', args.kernel_file)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    sys.path.insert(0, str(args.kernel_file.parent)); spec.loader.exec_module(module)
    RMS = module.rms_norm_kernel
    from triton.backends.hcu.layout_search import generate_layout_candidates, CandidateLimits
    from triton.backends.hcu.layout_search.contracts import TensorSpec
    from triton.backends.hcu.layout_search.host import MetadataHostExtractor
    from triton.backends.hcu.layout_search.runtime import read_verified_variant
    m, n = args.rows, args.columns
    inputs = {'x': TensorSpec('x', (m, n), 'bf16', (n, 1), 'x-storage'),
              'weight': TensorSpec('weight', (n,), 'bf16', (1,), 'weight-storage'), 'eps': 1e-5}
    extraction = MetadataHostExtractor(args.output / 'frontend').extract(rms_operator, inputs)
    collection = generate_layout_candidates(extraction.graph, extraction.sources, args.output / 'candidates',
        CandidateLimits(topologies=tuple(map(int, args.topologies.split(',')))))
    checks = []; iterator = collection.iter_operator_plans()
    for ordinal in range(args.plans):
        try: plan = next(iterator)
        except StopIteration: break
        result = collection.lower(plan)
        record = {'ordinal': ordinal, 'plan_id': plan.id, 'lowering': result, 'checks': []}
        if args.run and result['status'] == 'accepted':
            from triton.backends.hcu.layout_search.operator import PreparedOperator
            # Explicit offline choice, never a model winner or hidden benchmark.
            artifacts = {call: read_verified_variant(result['variants'][variant]['artifact_directory'])
                         for call, variant in plan.assignments}
            replay = PreparedOperator(rms_operator, inputs, extraction, SimpleNamespace(artifacts=artifacts))
            try:
                for seed in (17130, 17131, 17132):
                    torch.manual_seed(seed)
                    x = torch.randn((m, n), device='cuda', dtype=torch.bfloat16)
                    weight = torch.randn((n,), device='cuda', dtype=torch.bfloat16)
                    expected_inverse = torch.rsqrt(x.float().square().mean(-1) + 1e-5)
                    expected = (x.float() * expected_inverse[:, None]).to(x.dtype) * weight
                    output, inverse = replay(x, weight, 1e-5)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(output, expected, atol=.03, rtol=.03)
                    torch.testing.assert_close(inverse, expected_inverse, atol=.03, rtol=.03)
                    record['checks'].append({'seed': seed, 'passed': True})
            except Exception as error:
                record['checks'].append({'passed': False, 'error_type': type(error).__name__, 'reason': str(error)})
        checks.append(record)
        (args.output / 'checks.json').write_text(json.dumps(checks, indent=2))
    iterator.close()
    unexpected = [name for name in sys.modules if 'cost_model_ttgir' in name or name.endswith('.model_adapter')]
    if unexpected: raise AssertionError('Model was imported: ' + repr(unexpected))
    summary = {'model_called': False, 'gpu_execution': args.run, 'generated_and_tested': len(checks),
               'lowered': sum(item['lowering']['status'] == 'accepted' for item in checks),
               'failed': sum(item['lowering']['status'] != 'accepted' or any(not v['passed'] for v in item['checks'])
                             for item in checks), 'full_target_acceptance': False}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))
    return bool(summary['failed'])


if __name__ == '__main__':
    raise SystemExit(main())

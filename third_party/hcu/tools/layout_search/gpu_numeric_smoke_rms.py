#!/usr/bin/env python3
"""Offline numerical validation of supplied RMS-forward native artifacts.

This operator-specific *test* is not imported by the compiler or predictor and
contains no layout/winner policy. Runtime argument origins come from the native
ABI exporter. Run only while holding the established physical-GPU lock.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variants', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    from triton.backends.hcu.layout_search.runtime import (
        load_selected_variant, exported_variant_abi, bind_exported_arguments)
    records = json.loads(args.variants.read_text())['variants']
    records = [record for record in records if record['status'] == 'gcn_lowered']
    if not records: raise RuntimeError('No compiler-lowered artifacts to validate')
    results = []
    for record in records:
        directory = Path(record['directory'])
        kernel = load_selected_variant(directory)
        abi = exported_variant_abi(directory)
        for seed in (17130, 17131, 17132):
            torch.manual_seed(seed)
            m, n = 1, 128
            x = torch.randn((m, n), device='cuda', dtype=torch.bfloat16)
            weight = torch.randn((n,), device='cuda', dtype=torch.bfloat16)
            output = torch.empty_like(x)
            inv = torch.empty((m,), device='cuda', dtype=torch.float32)
            expected_inv = torch.rsqrt(x.float().square().mean(-1) + 1e-5)
            expected = (x.float() * expected_inv[:, None]).to(x.dtype) * weight
            values = {'out_ptr': output, 'INV_RMS': inv, 'in_ptr': x, 'w_ptr': weight,
                      'y_stride_r': output.stride(0), 'y_stride_c': output.stride(1),
                      'x_stride_r': x.stride(0), 'x_stride_c': x.stride(1),
                      'N': n, 'eps': 1e-5, 'BLOCK_SIZE': 128}
            bound = bind_exported_arguments(abi, values)
            kernel[(m, 1, 1)](*bound)
            torch.cuda.synchronize()
            # Same BF16 forward tolerances as the preserved formal checker.
            torch.testing.assert_close(output, expected, atol=3e-2, rtol=3e-2)
            torch.testing.assert_close(inv, expected_inv, atol=3e-2, rtol=3e-2)
            results.append({'kind': record['kind'], 'variant_id': record['variant_id'], 'seed': seed,
                            'max_abs_error': float((output.float() - expected.float()).abs().max()),
                            'inv_max_abs_error': float((inv - expected_inv).abs().max()),
                            'num_warps': kernel.metadata.num_warps, 'shared': kernel.metadata.shared,
                            'passed': True})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'schema': 'hcu-rms-numerical-smoke.v1',
                                      'model_selection_performed': False,
                                      'offline_candidate_validation': True, 'tests': results}, indent=2))
    print(json.dumps({'passed': len(results), 'variants': len(records), 'output': str(args.output)}))


if __name__ == '__main__': main()

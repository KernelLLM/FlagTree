#!/usr/bin/env python3
"""Serial GPU regressions of the formal operator evaluation path.

Run under the GPU coordination lock. Real model selection is used for each
operator. Corruption tests execute device kernels but never influence search.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.compiler.compiler import CompiledKernel

from evaluate_operator import StorageSnapshot, NumericalError, evaluate, check_topk
from triton.backends.hcu.layout_search.search import OperatorSearch, SearchLimits
from triton.backends.hcu.layout_search.operator import PreparedOperator


@triton.jit
def copy_view(x, y, rows, cols, xs0, xs1, ys0, ys1, SCALE: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = index // cols
    c = index % cols
    value = tl.load(x + r * xs0 + c * xs1, r < rows, 0)
    tl.store(y + r * ys0 + c * ys1, value * SCALE, r < rows)


@triton.jit
def two_outputs(x, y, ids, rows, cols, ys0, ys1, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    r = index // cols
    c = index % cols
    value = tl.load(x + index, r < rows, 0)
    tl.store(y + r * ys0 + c * ys1, value * 0.5, r < rows)
    tl.store(ids + index, index, r < rows)


SOURCE_COPY_ALIAS = copy_view


def multioutput_host(x, temporary, y, ids):
    grid = lambda meta: (triton.cdiv(x.numel(), meta['BLOCK']),)
    SOURCE_COPY_ALIAS[grid](x, temporary, *x.shape, *x.stride(), *temporary.stride(), SCALE=2., BLOCK=128)
    two_outputs[grid](temporary, y, ids, *x.shape, *y.stride(), BLOCK=128)
    return y, ids


@triton.jit
def rms_kernel(x, y, cols, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, BLOCK)
    values = tl.load(x + row * STRIDE + column, column < cols, 0)
    inverse = tl.rsqrt(tl.sum(values * values, 0) / cols + 1e-5)
    tl.store(y + row * cols + column, values * inverse, column < cols)


def rms_host(x, y):
    rms_kernel[(x.shape[0],)](x, y, x.shape[1], STRIDE=x.stride(0), BLOCK=triton.next_power_of_2(x.shape[1]))
    return y


@triton.jit
def topk_kernel(x, y, cols, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    values = tl.load(x + row * cols + index, index < cols, float('-inf'))
    for slot in range(K):
        maximum = tl.max(values, 0)
        selected = tl.min(tl.where((values == maximum) & (index < cols), index, 2147483647), 0)
        tl.store(y + row * K + slot, selected)
        values = tl.where(index == selected, float('-inf'), values)


def topk_host(x, y):
    topk_kernel[(x.shape[0],)](x, y, x.shape[1], K=y.shape[1], BLOCK=triton.next_power_of_2(x.shape[1]))
    return y


@triton.jit
def corrupt(y, INDEX: tl.constexpr):
    tl.store(y + INDEX, 123.)


@triton.jit
def invalid_source_kernel(y):
    tl.static_assert(False, 'intentional compiler failure')


@triton.jit
def unbound_source_kernel(y):
    tl.store(y, MISSING_ADAPTER_SOURCE_SYMBOL)


def invalid_source_host(y):
    invalid_source_kernel[(1,)](y)


def unbound_source_host(y):
    unbound_source_kernel[(1,)](y)


def make(case):
    if case == 'official_topk':
        source = Path(os.environ['HCU_EVALUATION_TOPK_SOURCE'])
        spec = importlib.util.spec_from_file_location('original_topk_tutorial', source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        x = torch.arange(64, device='cuda', dtype=torch.float32).remainder(11).expand(3, 64).contiguous()
        values_base = torch.full((3 * 4 + 8,), -77., device='cuda')
        indices_base = torch.full((3 * 4 + 8,), -1, device='cuda', dtype=torch.int32)
        values = values_base[4:-4].reshape(3, 4)
        indices = indices_base[4:-4].reshape(3, 4)
        def compare(actual, expected):
            for outputs in (actual, expected):
                # Same value-sort/gather tolerance as tutorial run_correctness;
                # add explicit index bounds/uniqueness and storage protection.
                check_topk(x.cpu(), outputs['indices'], selected_values=outputs['values'],
                           rtol=1e-3, atol=1e-3)
        return dict(function=module.triton_topk,
            inputs=dict(x=x, k=4, out_vals=values, out_idx=indices),
            outputs=dict(values=values, indices=indices), compare=compare,
            check=lambda: check_topk(x, indices, selected_values=values, rtol=1e-3, atol=1e-3))
    if case in ('multioutput', 'multioutput_second'):
        rows, columns = (3, 64) if case == 'multioutput' else (9, 37)
        base = torch.arange(columns, device='cuda', dtype=torch.float32)
        x = base.expand(rows, columns)  # The old uint8 view reset failed here.
        temporary_base = torch.full((rows * columns + 16,), -7., device='cuda')
        temporary = temporary_base[8:-8].reshape(rows, columns)
        output_base = torch.full((rows, 2 * columns + 12), -9., device='cuda')
        y = output_base[:, 6:-6:2]
        ids_base = torch.full((rows * columns + 8,), -1, device='cuda', dtype=torch.int32)
        ids = ids_base[4:-4].reshape(rows, columns)
        def check():
            torch.testing.assert_close(y, x, rtol=0, atol=0)
            torch.testing.assert_close(ids, torch.arange(x.numel(), device='cuda', dtype=torch.int32).reshape(x.shape))
        return dict(function=multioutput_host, inputs=dict(x=x, temporary=temporary, y=y, ids=ids),
                    outputs=dict(values=y, indices=ids), writable=dict(temporary=temporary), check=check)
    if case == 'rms':
        torch.manual_seed(7113)
        x = torch.randn((3, 91), device='cuda')[:, :83]
        base = torch.full((3 * 83 + 8,), -17., device='cuda')
        y = base[4:-4].reshape(3, 83)
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)
        return dict(function=rms_host, inputs=dict(x=x, y=y), outputs=dict(y=y),
                    tolerances=dict(y=dict(rtol=1e-4, atol=1e-5)),
                    check=lambda: torch.testing.assert_close(y, expected, rtol=1e-4, atol=1e-5))
    if case == 'topk':
        x = torch.tensor([[0., 5., 5., 3., 5., 2., 1.]] * 3, device='cuda')
        base = torch.full((3 * 3 + 8,), -1, dtype=torch.int32, device='cuda')
        y = base[4:-4].reshape(3, 3)
        def compare(actual, expected):
            scores = x.cpu()
            check_topk(scores, actual['indices'], sorted=True)
            check_topk(scores, expected['indices'], sorted=True)
        return dict(function=topk_host, inputs=dict(x=x, y=y), outputs=dict(indices=y),
                    compare=compare, check=lambda: check_topk(x, y, sorted=True))
    raise ValueError('Unknown representative case: ' + case)


class EvaluationGPUChecks(unittest.TestCase):
    output = None
    search_seconds = 300

    def test_01_model_selected_multioutput_operator(self):
        self.evaluate_case('multioutput')

    def test_02_model_selected_reduction(self):
        self.evaluate_case('rms')

    def test_03_model_selected_topk_with_ties(self):
        self.evaluate_case('topk')

    def test_03b_same_source_different_shape_and_grid(self):
        self.evaluate_case('multioutput_second')

    @unittest.skipUnless(os.environ.get('HCU_EVALUATION_TOPK_SOURCE'), 'Pass the original Top-K tutorial path')
    def test_03c_unmodified_official_topk_host_and_device(self):
        self.evaluate_case('official_topk', search_seconds=1200)

    def evaluate_case(self, case, *, search_seconds=None):
        original = OperatorSearch.prepare
        searches = []
        def guarded_search(*args, **kwargs):
            searches.append(True)
            with patch.object(torch.cuda, 'synchronize', side_effect=AssertionError('GPU synchronization during search')), \
                 patch.object(triton.runtime.jit.JITFunction, 'run', side_effect=AssertionError('JIT/GPU launch during search')), \
                 patch.object(CompiledKernel, '__getitem__', side_effect=AssertionError('Compiled GPU launch during search')):
                return original(*args, **kwargs)
        with patch.object(OperatorSearch, 'prepare', guarded_search):
            result = evaluate(**make(case), directory=self.output / case,
                              limits=SearchLimits(wall_time_seconds=search_seconds or self.search_seconds))
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['validation'], 'passed')
        self.assertEqual(result['graph_validation'], 'passed')
        self.assertEqual(len(searches), 1)
        self.assertEqual(len(result['timing']['samples_us']), 5)
        report = json.loads((self.output / case / 'search/report.json').read_text())
        self.assertFalse(report['candidate_gpu_execution'])
        # A fallback is not evidence of cost-model winner validation.
        self.assertFalse(result['selection']['status'].startswith('fallback'), result['selection'])

    def test_04_device_numeric_and_illegal_write_sensors(self):
        x = (torch.arange(32, device='cuda', dtype=torch.float32) - 7).reshape(1, 32)
        base = torch.full((40,), -7., device='cuda')
        y = base[4:-4].reshape(1, 32)
        state = StorageSnapshot(dict(x=x, y=y), dict(y=y))
        def correct():
            copy_view[(1,)](x, y, 1, 32, *x.stride(), *y.stride(), SCALE=1., BLOCK=64)
            torch.cuda.synchronize()
        correct()
        state.reference()
        state.restore()
        correct()
        state.compare()
        corrupt[(1,)](y, INDEX=0)  # Official value equals the initial sentinel.
        torch.cuda.synchronize()
        with self.assertRaisesRegex(NumericalError, 'Output comparison'):
            state.compare()
        state.restore()
        correct()
        corrupt[(1,)](base, INDEX=39)
        torch.cuda.synchronize()
        with self.assertRaisesRegex(NumericalError, 'Illegal write'):
            state.compare()
        state.restore()
        correct()
        corrupt[(1,)](x, INDEX=0)
        torch.cuda.synchronize()
        with self.assertRaisesRegex(NumericalError, 'Illegal write'):
            state.compare()

    def test_05_real_compiler_failure_is_not_numerical(self):
        self.failed_capture('invalid-source', invalid_source_host, 'compile_error')

    def test_06_unbound_source_is_an_adapter_failure(self):
        self.failed_capture('unbound-source', unbound_source_host, 'adapter_error')

    def failed_capture(self, name, function, category):
        y = torch.zeros(4, device='cuda')
        output = self.output / name
        with self.assertRaises(Exception):
            evaluate(function, dict(y=y), dict(y=y), output, timing=False)
        result = json.loads((output / 'result.json').read_text())
        self.assertEqual(result['failures'][0]['category'], category, result['failures'][0])
        self.assertEqual(result['validation'], 'not_run')
        self.assertFalse((output / 'search').exists())

    def test_07_real_fixture_cli_uses_selected_only_path(self):
        output = self.output / 'cli'
        log = self.output / 'cli.log'
        with log.open('wb') as stream:
            process = subprocess.run([sys.executable, '-B', str(Path(__file__).with_name('benchmark_tle.py')),
                '--fixture', str(Path(__file__).resolve()), '--case', 'multioutput', '--output', str(output),
                '--search-seconds', str(self.search_seconds), '--timeout', str(self.search_seconds + 120),
                '--no-timing'], stdout=stream, stderr=subprocess.STDOUT)
        self.assertEqual(process.returncode, 0, str(log))
        result = json.loads((output / 'summary.json').read_text())[0]
        self.assertEqual(result['validation'], 'passed')
        self.assertEqual(result['termination']['exit_code'], 0)
        self.assertFalse(result['selection']['status'].startswith('fallback'), result['selection'])

    def test_08_formal_validation_rejects_bad_selected_outputs_and_writes(self):
        original = PreparedOperator.__call__
        for name, index in (('wrong-output', 0), ('illegal-write', 1)):
            with self.subTest(corruption=name):
                def bad_selected(prepared, *args, **kwargs):
                    result = original(prepared, *args, **kwargs)
                    # y has stride 2: index 1 is a protected storage hole.
                    corrupt[(1,)](kwargs['y'], INDEX=index)
                    return result
                output = self.output / name
                with patch.object(PreparedOperator, '__call__', bad_selected):
                    with self.assertRaises(NumericalError):
                        evaluate(**make('multioutput'), directory=output, timing=False,
                                 limits=SearchLimits(wall_time_seconds=self.search_seconds))
                result = json.loads((output / 'result.json').read_text())
                self.assertEqual(result['selection']['status'], 'selected')
                self.assertEqual(result['validation'], 'failed')
                self.assertEqual(result['failures'][0]['category'], 'numerical_error')
                evidence = torch.load(output / 'numerical-failure.pt', weights_only=True)
                if name == 'wrong-output':
                    self.assertEqual(float(evidence['outputs']['values'][0, 0]), 123.)
                else:
                    self.assertTrue(evidence['corrupted_storage'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--search-seconds', type=int, default=300)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    EvaluationGPUChecks.output = args.output
    EvaluationGPUChecks.search_seconds = args.search_seconds
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EvaluationGPUChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    summary = dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                   passed=result.wasSuccessful())
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2))
    return int(not result.wasSuccessful())


if __name__ == '__main__':
    raise SystemExit(main())

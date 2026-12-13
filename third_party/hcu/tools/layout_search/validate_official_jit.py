"""Real-device regressions for official JIT specialization and layout search.

Run under the project's GPU coordination lock. Tests run sequentially and keep
going after a failure. Each test stores its official and exported artifacts.
"""
import argparse
import json
import os
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.backends.hcu.layout_search import prepare_operator, save_prepared_operator, load_prepared_operator
from triton.backends.hcu.layout_search.compiler import KernelCompiler
from triton.backends.hcu.layout_search.contracts import ContractError, TensorSpec, UnsupportedScope
from triton.backends.hcu.layout_search.frontend import export_jit_specialization, official_specialization
from triton.backends.hcu.layout_search.native import baseline_materialization
from triton.backends.hcu.layout_search.candidates import CandidateLimits


@triton.jit
def scaled_copy(x, y, n, scale, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x + offsets, offsets < n, 0)
    tl.store(y + offsets, values * scale, offsets < n)


@triton.jit(do_not_specialize=['n'], do_not_specialize_on_alignment=['x'])
def unspecialized_copy(x, y, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    tl.store(y + offsets, tl.load(x + offsets, offsets < n, 0), offsets < n)


@triton.jit
def nullable_copy(x, y, optional, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(x + offsets, offsets < n, 0)
    if optional is not None:
        values += tl.load(optional + offsets, offsets < n, 0)
    tl.store(y + offsets, values, offsets < n)


@triton.jit
def invalid_kernel(x):
    tl.static_assert(False, 'intentional official compilation failure')


@triton.jit
def descriptor_copy(source, target):
    target.store([0, 0], source.load([0, 0]))


def two_calls(x, y):
    scaled_copy[lambda meta: (triton.cdiv(meta['n'], meta['BLOCK']),)](x, y, x.numel(), 2, BLOCK=256)
    scaled_copy[(1,)](y, x, x.numel(), 1, BLOCK=256)
    return x


def failed_host(x, y):
    scaled_copy[(1,)](x, y, x.numel(), 1, BLOCK=256)
    raise RuntimeError('intentional official host failure')


def assembly_instructions(text):
    return [line.split(';', 1)[0].strip() for line in text.splitlines()
            if re.match(r'\s*(?:s_|v_|ds_|buffer_|flat_|global_|scratch_)\w+', line)]


class OfficialJITTests(unittest.TestCase):
    output = None

    def export(self, name, function, values, **options):
        options = dict(num_warps=4, **options)
        kernel = function.run(grid=(1,), warmup=False, **values, **options)
        torch.cuda.synchronize()
        exported = export_jit_specialization(function, values, (1,), self.output / name,
            callsite='call0', options=options, compiled_kernel=kernel)
        self.assertEqual(exported.source.ttir.read_text(), kernel.asm['ttir'])
        self.assertEqual(exported.jit_identity, official_specialization(kernel)[0])
        (self.output / name / 'official.amdgcn').write_text(kernel.asm['amdgcn'])
        (self.output / name / 'official.ttgir').write_text(kernel.asm['ttgir'])
        compiler = KernelCompiler(exported.source.ttir, exported.source.options, original_pipeline=True)
        lowered = compiler.lower(baseline_materialization(compiler.catalog), self.output / name / 'b0')
        self.assertEqual(assembly_instructions(kernel.asm['amdgcn']),
                         assembly_instructions((lowered.directory / 'kernel.amdgcn').read_text()))
        return kernel, exported

    def test_01_small_storage_and_warm_jit(self):
        x = torch.arange(256, device='cuda', dtype=torch.float32); y = torch.zeros_like(x)
        values = dict(x=x, y=y, n=256, scale=1, BLOCK=256)
        first, export = self.export('small', scaled_copy, values)
        self.assertIn('tt.pointer_range = 32', export.source.ttir.read_text())
        second, _ = self.export('warm', scaled_copy, values)
        self.assertIs(first, second)
        torch.testing.assert_close(y, x, rtol=0, atol=0)

    def test_02_large_storage_small_view(self):
        # Logical shape equals the small input; only its underlying allocation differs.
        base = torch.empty((2**31 + 4096,), device='cuda', dtype=torch.uint8)
        x = base[:1024].view(torch.float32); x.fill_(3)
        y = torch.empty_like(x)
        _, export = self.export('large-view', scaled_copy, dict(x=x, y=y, n=256, scale=1, BLOCK=256))
        attrs = list(export.jit_identity.items())
        self.assertTrue(attrs)
        # The source pointer loses the hint; the separately allocated output keeps it.
        text = export.source.ttir.read_text()
        self.assertEqual(len(re.findall(r'tt.pointer_range\s*=\s*32', text)), 1)
        torch.testing.assert_close(y, x, rtol=0, atol=0)

    def test_03_unaligned_and_do_not_specialize(self):
        x = torch.arange(257, device='cuda', dtype=torch.float32)[1:]
        y = torch.empty_like(x)
        self.export('unaligned', unspecialized_copy, dict(x=x, y=y, n=256, BLOCK=256))
        torch.testing.assert_close(y, x, rtol=0, atol=0)

    def test_04_none_and_specialized_scalar(self):
        x = torch.arange(256, device='cuda', dtype=torch.float32); y = torch.empty_like(x)
        self.export('nullable', nullable_copy, dict(x=x, y=y, optional=None, n=256, BLOCK=256))
        torch.testing.assert_close(y, x, rtol=0, atol=0)

    def test_05_official_failure_prevents_search(self):
        x = torch.empty(256, device='cuda'); y = torch.empty_like(x)
        with patch('triton.backends.hcu.layout_search.operator.OperatorSearch.prepare') as search:
            with self.assertRaisesRegex(RuntimeError, 'intentional official host failure'):
                prepare_operator(failed_host, dict(x=x, y=y), self.output / 'failed-host')
            search.assert_not_called()
        with self.assertRaisesRegex(Exception, 'intentional official compilation failure'):
            export_jit_specialization(invalid_kernel, dict(x=x), (1,), self.output / 'failed-compile', callsite='call0')
        self.assertFalse((self.output / 'failed-compile/frontend.json').exists())
        with self.assertRaisesRegex(UnsupportedScope, 'real inputs'):
            export_jit_specialization(scaled_copy,
                dict(x=TensorSpec('x', (256,), 'f32', (1,), 's'), y=y, n=256, scale=1, BLOCK=256),
                (1,), self.output / 'metadata', callsite='call0')

    def test_06_joint_search_reload_and_specialization_guard(self):
        from triton.backends.hcu.layout_search.model_adapter import OperatorModelAdapter
        original = torch.arange(256, device='cuda', dtype=torch.float32)
        x = original.clone(); y = torch.empty_like(x)
        prepared = prepare_operator(two_calls, dict(x=x, y=y), self.output / 'operator',
            limits=CandidateLimits(topologies=(4,), wall_time_seconds=300),
            model=OperatorModelAdapter(output_mode='fast'))
        self.assertIn(prepared.bundle.choice.status, ('selected', 'equivalent_baseline'))
        torch.testing.assert_close(x, original * 2, rtol=0, atol=0)
        self.assertEqual(len(prepared.extraction.exports), 2)
        self.assertTrue(all(export.jit_identity for export in prepared.extraction.exports))
        x.copy_(original); prepared(x, y); torch.cuda.synchronize()
        torch.testing.assert_close(x, original * 2, rtol=0, atol=0)
        save_prepared_operator(prepared)
        fresh_x = original.clone(); fresh_y = torch.empty_like(y)
        with patch('triton.backends.hcu.layout_search.operator.OperatorSearch.prepare', side_effect=AssertionError('no search')):
            loaded = load_prepared_operator(two_calls, dict(x=fresh_x, y=fresh_y), self.output / 'operator')
        fresh_x.copy_(original); loaded(fresh_x, fresh_y); torch.cuda.synchronize()
        torch.testing.assert_close(fresh_x, original * 2, rtol=0, atol=0)
        large = torch.empty((2**31 + 4096,), device='cuda', dtype=torch.uint8)
        different_storage = large[:1024].view(torch.float32)
        with self.assertRaisesRegex(ContractError, 'specialization changed'):
            loaded(different_storage, fresh_y)
        with self.assertRaisesRegex(ContractError, 'source/dependencies or invocation metadata changed'):
            load_prepared_operator(two_calls, dict(x=different_storage, y=fresh_y), self.output / 'operator')
        with patch.dict(os.environ, {'TRITON_DISABLE_LINE_INFO': '1'}):
            with self.assertRaisesRegex(ContractError, 'environment changed'):
                loaded(fresh_x, fresh_y)

    def test_07_real_descriptor_codec(self):
        from triton.tools.tensor_descriptor import TensorDescriptor
        x = torch.arange(256, device='cuda', dtype=torch.float32).reshape(16, 16)
        y = torch.empty_like(x)
        self.export('descriptor', descriptor_copy,
            dict(source=TensorDescriptor.from_tensor(x, [16, 16]),
                 target=TensorDescriptor.from_tensor(y, [16, 16])))
        torch.testing.assert_close(y, x, rtol=0, atol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    OfficialJITTests.output = args.output
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(OfficialJITTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    (args.output / 'result.json').write_text(json.dumps({'tests': result.testsRun,
        'failures': len(result.failures), 'errors': len(result.errors), 'passed': result.wasSuccessful()}, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()

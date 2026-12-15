"""CPU regressions for the storage/semantic contract, without loading a GPU."""
import importlib.util
from concurrent.futures import TimeoutError as FuturesTimeoutError
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

TOOLS = Path(__file__).resolve().parents[3] / 'tools/layout_search'
spec = importlib.util.spec_from_file_location('operator_evaluation_under_test', TOOLS / 'evaluate_operator.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class OperatorEvaluationTests(unittest.TestCase):
    def snapshot(self, inputs, outputs, **kwargs):
        return evaluation.StorageSnapshot(inputs, outputs, device_type=None, **kwargs)

    def test_expanded_reset_keeps_aliases_offsets_and_storage(self):
        base = torch.arange(40, dtype=torch.float32)
        x = base[4:12].expand(5, 8)
        y = base[16:24:2]
        initial = base.clone()
        snapshot = self.snapshot(dict(x=x, repeated=x, y=y), dict(y=y))
        self.assertEqual(len(snapshot.storages), 1)
        y.add_(10)
        snapshot.restore()
        torch.testing.assert_close(base, initial, rtol=0, atol=0)
        self.assertEqual(x.stride(), (0, 1))
        self.assertEqual(x.storage_offset(), 4)
        self.assertEqual(x.untyped_storage()._cdata, y.untyped_storage()._cdata)

    def test_output_equal_to_initial_is_still_checked(self):
        y = torch.zeros(8)
        snapshot = self.snapshot(dict(y=y), dict(y=y))
        snapshot.reference()  # Official writes zero, equal to the initial value.
        y[6] = 9
        with self.assertRaises(evaluation.NumericalError):
            snapshot.compare()
        self.assertEqual(float(snapshot.actual['y'][6]), 9.)

    def test_all_storage_padding_and_readonly_inputs_are_protected(self):
        base = torch.full((32,), 7, dtype=torch.int16)
        y = base[4:20:2]
        readonly = torch.arange(4, dtype=torch.float32)
        snapshot = self.snapshot(dict(base=base, readonly=readonly), dict(y=y))
        y.fill_(13)
        snapshot.reference()
        snapshot.restore()
        y.fill_(13)
        base[5] = 1  # A stride hole in the same allocation, outside the output.
        with self.assertRaisesRegex(evaluation.NumericalError, 'Illegal write.*byte'):
            snapshot.compare()
        self.assertTrue(snapshot.corrupted_storage)
        snapshot.restore()
        y.fill_(13)
        readonly.view(torch.uint8)[3] ^= 1
        with self.assertRaises(evaluation.NumericalError):
            snapshot.compare()

    def test_mask_is_a_declared_region_not_an_observed_write_set(self):
        y = torch.full((8,), -1.)
        mask = torch.arange(8) < 5
        snapshot = self.snapshot(dict(y=y), dict(y=(y, mask)))
        y[:5].fill_(0)
        snapshot.reference()
        snapshot.restore()
        y[:5].fill_(0)
        y[7] = 0
        with self.assertRaises(evaluation.NumericalError):
            snapshot.compare()

    def test_compact_snapshot_only_copies_merged_view_spans_for_reset(self):
        base = torch.zeros(4 * 1024 * 1024, dtype=torch.uint8)
        # The declared slices overlap and span just 80 bytes in a large storage.
        y = base[16:80]
        alias = base[32:96].expand(4, 64)
        readonly = torch.ones(20)
        snapshot = self.snapshot(dict(y=y, alias=alias, readonly=readonly), dict(y=y),
                                 writable=dict(alias=alias), compact=True)
        entry = snapshot.storages[base.untyped_storage()._cdata]
        self.assertIsNone(entry.initial)
        self.assertEqual([(span.start, span.end, span.initial.numel()) for span in entry.spans], [(16, 96, 80)])
        self.assertIsNone(entry.spans[0].allowed)
        read_entry = snapshot.storages[readonly.untyped_storage()._cdata]
        self.assertFalse(read_entry.spans)
        self.assertIsNone(read_entry.initial)
        y.fill_(7)
        snapshot.reference()
        snapshot.restore()
        self.assertFalse(y.any())
        y.fill_(7)
        snapshot.compare()
        base[-1] = 2
        with self.assertRaisesRegex(evaluation.NumericalError, 'Illegal write.*discard the private fixture'):
            snapshot.compare()
        snapshot.restore()
        self.assertEqual(int(base[-1]), 2)  # Protected bytes were not saved or copied back.

    def test_compact_mask_detects_holes_and_restores_overlapping_views(self):
        base = torch.zeros(512, dtype=torch.int32)
        out = base[20:30:2].expand(3, 5)
        mask = torch.zeros_like(out, dtype=torch.bool)
        mask[1, 1:3] = True
        scalar = base[28]
        snapshot = self.snapshot(dict(base=base), dict(out=(out, mask)),
            writable=dict(scalar=(scalar, torch.tensor(True))), compact=True)
        base[22] = base[24] = base[28] = 5
        snapshot.reference()
        base[23] = 6  # A hole inside the same captured span.
        with self.assertRaisesRegex(evaluation.NumericalError, 'at byte 92'):
            snapshot.compare()
        snapshot.restore()
        self.assertFalse(base.any())

    def test_replay_restorer_checks_metadata_once_and_reuses_copy_plan(self):
        base = torch.zeros(64, dtype=torch.uint8)
        output = base[16:48]
        readonly = torch.zeros(32, dtype=torch.uint8)
        snapshot = self.snapshot(dict(output=output, readonly=readonly), dict(output=output), compact=True)
        with patch.object(snapshot, 'validate_metadata', wraps=snapshot.validate_metadata) as validate:
            reset = snapshot.replay_restorer()
            readonly[0] = 5
            for _ in range(4):
                output.fill_(7)
                reset()
                self.assertFalse(output.any())
            validate.assert_called_once()
        with self.assertRaisesRegex(evaluation.NumericalError, 'Illegal write'):
            snapshot.unchanged()
        self.assertEqual(readonly[0].item(), 5)
        self.assertIs(snapshot.replay_restorer(), reset)
        output.as_strided_((16,), (2,))
        with self.assertRaisesRegex(evaluation.AdapterError, 'storage/view identity changed'):
            snapshot.replay_restorer()

    def test_evidence_omits_mask_allocation_until_needed(self):
        x = torch.zeros(32)
        y = torch.ones(32)
        snapshot = self.snapshot(dict(x=x, y=y), dict(y=y))
        self.assertFalse(snapshot.storages[x.untyped_storage()._cdata].spans)
        span, = snapshot.storages[y.untyped_storage()._cdata].spans
        self.assertIsNone(span.allowed)

    def test_multioutput_matching_uses_names_and_full_shapes(self):
        base = torch.zeros(64)
        outputs = dict(scale=base[:16].reshape(4, 4), payload=base[16:].reshape(3, 2, 8))
        snapshot = self.snapshot(dict(base=base), outputs)
        outputs['scale'].fill_(2)
        outputs['payload'].fill_(3)
        snapshot.reference()
        snapshot.expected = dict(reversed(list(snapshot.expected.items())))
        snapshot.compare()
        outputs['payload'][2, 1, 7] = 99
        with self.assertRaises(evaluation.NumericalError):
            snapshot.compare()
        snapshot.expected.pop('scale')
        with self.assertRaises(evaluation.AdapterError):
            snapshot.compare()

    def test_view_rebinding_is_an_adapter_failure(self):
        x = torch.arange(8.)
        inputs = dict(x=x)
        snapshot = self.snapshot(inputs, dict(y=x))
        inputs['x'] = x.clone()
        with self.assertRaises(evaluation.AdapterError):
            snapshot.restore()

    def test_integer_and_float_rules_are_not_a_universal_loose_tolerance(self):
        y = torch.zeros(4, dtype=torch.int32)
        snapshot = self.snapshot(dict(y=y), dict(y=y))
        snapshot.reference()
        y[-1] = 1
        with self.assertRaises(evaluation.NumericalError):
            snapshot.compare(tolerances=dict(y=dict(rtol=0, atol=0)))
        f = torch.ones(4)
        snapshot = self.snapshot(dict(f=f), dict(f=f))
        snapshot.reference()
        f.add_(.001)
        with self.assertRaises(evaluation.NumericalError):
            snapshot.compare()
        snapshot.compare(tolerances=dict(f=dict(rtol=.002, atol=0)))

    def test_cpu_pointer_and_invalid_mask_are_adapter_failures(self):
        with self.assertRaises(evaluation.AdapterError):
            evaluation.StorageSnapshot(dict(x=torch.ones(4)), dict(y=torch.zeros(4)))
        with self.assertRaises(evaluation.AdapterError):
            self.snapshot({}, dict(y=(torch.ones(4), torch.ones(5, dtype=torch.bool))))

    def test_topk_ties_and_atomic_order_without_losing_uniqueness_or_bounds(self):
        scores = torch.tensor([[1., 5., 5., 5., 0.]])
        evaluation.check_topk(scores, torch.tensor([[3, 1]]), k=2)
        evaluation.check_topk(scores, torch.tensor([[2, 1]]), k=2)
        for wrong in ([[1, 1]], [[1, 7]], [[0, 1]]):
            with self.assertRaises(evaluation.NumericalError):
                evaluation.check_topk(scores, torch.tensor(wrong), k=2)
        scores = torch.tensor([[99., 3., 6., 4., -99.]])
        evaluation.check_topk(scores, torch.tensor([[2, 1]]), start=1, end=4)
        with self.assertRaises(evaluation.NumericalError):
            evaluation.check_topk(scores, torch.tensor([[2, 1]]), start=1, end=4, sorted=True)
        evaluation.check_topk(scores, torch.tensor([[1, 2]]), start=1, end=4, sorted=True,
                              selected_values=torch.tensor([[6., 4.]]))
        with self.assertRaises(evaluation.NumericalError):
            evaluation.check_topk(scores, torch.tensor([[1, 2]]), start=1, end=4,
                                  selected_values=torch.tensor([[4., 6.]]))

    def test_failure_categories_preserve_root_causes(self):
        class CompilationError(Exception):
            pass
        cases = [(evaluation.AdapterError('shape'), 'selected_execution', 'adapter_error'),
                 (NameError('missing source symbol'), 'official_capture', 'adapter_error'),
                 (CompilationError('lowering'), 'official_capture', 'compile_error'),
                 (RuntimeError('HIP illegal memory access'), 'selected_execution', 'gpu_runtime_error'),
                 (evaluation.NumericalError('wrong output'), 'selected_validation', 'numerical_error'),
                 (FuturesTimeoutError('native futures unfinished'), 'search', 'timeout'),
                 (subprocess.TimeoutExpired('compiler', 1), 'search', 'timeout')]
        for error, stage, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(evaluation.failure_category(error, stage), expected)
        error = CompilationError('frontend wrapper')
        error.__cause__ = NameError('FP8_KV_CACHE_DATA_TYPE_AUTO')
        self.assertEqual(evaluation.failure_category(error, 'official_capture'), 'adapter_error')

    def test_snapshot_evidence_contains_full_bytes_and_write_contract(self):
        y = torch.arange(12.).reshape(3, 4)
        snapshot = self.snapshot(dict(y=y), dict(y=y[:, ::2]))
        snapshot.reference()
        with tempfile.TemporaryDirectory() as directory:
            snapshot.save(directory)
            saved = torch.load(Path(directory) / 'initial-storage.pt', weights_only=True)
            self.assertEqual(saved['storage0']['initial'].numel(), y.untyped_storage().nbytes())
            self.assertEqual(int(saved['storage0']['allowed'].sum()), 6 * y.element_size())

    def test_serial_receipts_keep_numeric_failure_timeout_and_crash_separate(self):
        # Exercise real child termination, with no CUDA context or device work.
        source = '''import json,os,signal,sys,time
from pathlib import Path
import evaluate_operator
assert evaluate_operator is sys.modules['__main__']
def make(case):
    output=Path(sys.argv[sys.argv.index('--output')+1]);output.mkdir(parents=True)
    if case=='adapter':raise evaluate_operator.AdapterError('invalid fixture binding')
    result=dict(status='failed',stage='selected_validation' if case=='timeout' else 'selected_execution',
        validation='failed' if case=='timeout' else 'not_run',selection=dict(status='selected'),
        failures=[dict(category='numerical_error',stage='selected_validation')] if case=='timeout' else [])
    (output/'result.json').write_text(json.dumps(result))
    if case=='timeout':time.sleep(30)
    os.kill(os.getpid(),signal.SIGKILL)
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture = root / 'fixture.py'
            fixture.write_text(source)
            argv = ['evaluate_operator.py', '--fixture', str(fixture), '--case', 'timeout',
                    '--case', 'crash', '--case', 'adapter', '--output', str(root / 'run'),
                    '--timeout', '5', '--no-timing']
            with patch.object(sys, 'argv', argv):
                self.assertEqual(evaluation.main(), 1)
            rows = json.loads((root / 'run/summary.json').read_text())
            self.assertEqual(len(rows), 3)
            self.assertEqual([failure['category'] for failure in rows[0]['failures']],
                             ['numerical_error', 'timeout'])
            self.assertTrue(rows[0]['termination']['timed_out'])
            self.assertEqual(rows[0]['validation'], 'failed')
            self.assertEqual(rows[0]['selection']['status'], 'selected')
            self.assertEqual(rows[1]['failures'][0]['category'], 'gpu_runtime_error')
            self.assertEqual(rows[1]['termination']['signal'], 9)
            self.assertEqual(rows[2]['failures'][0]['category'], 'adapter_error')
            self.assertTrue(all(Path(row['termination']['log']).exists() for row in rows))


if __name__ == '__main__':
    unittest.main()

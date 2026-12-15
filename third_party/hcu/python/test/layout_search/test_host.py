import importlib
import inspect
from pathlib import Path
from types import ModuleType, SimpleNamespace
import tempfile
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
h = importlib.import_module(PACKAGE_NAME + '.host')
s = importlib.import_module(PACKAGE_NAME + '.search')


class Kernel:
    def signature_fn(x, y, N, BLOCK=128): pass
    signature = inspect.signature(signature_fn)
    def __getitem__(self, grid): raise AssertionError('Python host body/JIT launcher was executed')


kernel = Kernel()
torch = ModuleType('torch')
triton = ModuleType('triton')
side_effects = []


def two_kernel_region(x, repeats):
    n = x.shape[0]
    y = torch.empty_like(x)
    for occurrence in range(repeats):
        kernel[(triton.cdiv(n, 128),)](x, y, n, BLOCK=128, num_warps=4)
    return y


def metadata_grid_region(x):
    out = torch.empty_like(x)
    kernel[lambda meta: (triton.cdiv(meta['N'], meta['BLOCK']),)](x, out, x.shape[0], BLOCK=128)
    return out


def untrusted_effect():
    side_effects.append('must never run')


def opaque_region(x):
    untrusted_effect()
    kernel[(1,)](x, x, x.shape[0])


def data_dependent_region(x):
    n = x.max().item()
    kernel[(n,)](x, x, n)


def source_prefix_control_region(x, n):
    kernel[(1,)](x, x, n, BLOCK=n)


def expanded_region(arguments, grid, options):
    kernel[grid](*arguments, **options)


def duplicate_expanded_region(x):
    kernel[(1,)](x, x, 256, **{'num_warps': 4}, **{'num_warps': 8})


def invalid_keyword_region(x):
    kernel[(1,)](x, x, 256, **{1: 4})


def invalid_star_region(x):
    kernel[(1,)](*{'x': x, 'y': x, 'N': 256})


class HostTests(unittest.TestCase):
    def exporter(self, kernel, values, grid, directory, *, callsite, options):
        tensors = {value.name: value for value in values.values() if isinstance(value, c.TensorSpec)}
        controls = tuple(value for value in values.values() if isinstance(value, c.ControlBinding))
        args = tuple(c.ArgumentBinding(i, tensor=value.name) if isinstance(value, c.TensorSpec)
                     else c.ArgumentBinding(i, scalar=value.name)
                     for i, value in enumerate(value for value in values.values()
                         if isinstance(value, (c.TensorSpec, c.ControlBinding))))
        call = c.KernelCall(callsite, 'actual-source', tuple(tensors), tuple(grid) + (1,) * (3 - len(grid)),
                            'source-metadata', arguments=args)
        return SimpleNamespace(call=call, source=s.KernelSource(Path('actual.ttir'), options),
                               controls=controls, tensors=tuple(tensors.values()))

    def extractor(self, root):
        return h.MetadataHostExtractor(root, exporter=self.exporter, kernel_types=(Kernel,))

    def tensor(self): return c.TensorSpec('x', (256,), 'bf16', (1,), 'entry-x')

    def test_expanded_capture_boundary_is_interpreted_without_execution(self):
        tensor = self.tensor()
        with tempfile.TemporaryDirectory() as root:
            result = self.extractor(root).extract(expanded_region,
                {'arguments': (tensor, tensor, 256), 'grid': (2,), 'options': {'num_warps': 4}})
        self.assertEqual(result.graph.calls[0].grid, (2, 1, 1))
        self.assertEqual(result.sources['call0'].options, {'num_warps': 4})

    def test_duplicate_keyword_expansions_reject_before_export(self):
        with tempfile.TemporaryDirectory() as root:
            extractor = self.extractor(root)
            with self.assertRaisesRegex(c.ContractError, 'Duplicate expanded'):
                extractor.extract(duplicate_expanded_region, {'x': self.tensor()})
            self.assertEqual(extractor.calls, [])

    def test_invalid_star_and_keyword_mappings_are_not_silently_reinterpreted(self):
        for function in (invalid_keyword_region, invalid_star_region):
            with self.subTest(function=function.__name__), tempfile.TemporaryDirectory() as root:
                extractor = self.extractor(root)
                with self.assertRaises(c.UnsupportedScope):
                    extractor.extract(function, {'x': self.tensor()})
                self.assertEqual(extractor.calls, [])

    def test_metadata_loop_is_unrolled_without_executing_host_or_jit(self):
        with tempfile.TemporaryDirectory() as root:
            result = self.extractor(root).extract(two_kernel_region, {'x': self.tensor(), 'repeats': 2})
        self.assertEqual(result.graph.schedule, ('call0', 'call1'))
        self.assertEqual([call.grid for call in result.graph.calls], [(2, 1, 1)] * 2)
        self.assertIsInstance(result.result, c.TensorSpec)
        self.assertEqual(len(result.graph.tensors), 2)
        self.assertEqual(result.graph.tensors[0].storage, 'entry-x')
        self.assertTrue(all(control.origin is not c.ControlOrigin.COMMON_PREFIX for control in result.graph.controls))

    def test_grid_lambda_uses_frozen_specialization_metadata(self):
        with tempfile.TemporaryDirectory() as root:
            result = self.extractor(root).extract(metadata_grid_region, {'x': self.tensor()})
        self.assertEqual(result.graph.calls[0].grid, (2, 1, 1))

    def test_opaque_side_effect_rejected_before_execution(self):
        before = list(side_effects)
        with tempfile.TemporaryDirectory() as root, self.assertRaises(c.UnsupportedScope):
            self.extractor(root).extract(opaque_region, {'x': self.tensor()})
        self.assertEqual(side_effects, before)

    def test_item_is_not_disguised_as_compile_time_metadata(self):
        with tempfile.TemporaryDirectory() as root, self.assertRaisesRegex(c.UnsupportedScope, 'common prefix'):
            self.extractor(root).extract(data_dependent_region, {'x': self.tensor()})

    def test_prefix_controls_retained_even_if_frontend_specializes_them_away(self):
        def dropping_frontend(*args, **kwargs):
            result = self.exporter(*args, **kwargs)
            result.controls = (); result.call = c.KernelCall('call0', 'actual-source', ('x',), (1, 1, 1), 'metadata')
            return result
        with tempfile.TemporaryDirectory() as root:
            extractor = h.MetadataHostExtractor(root, exporter=dropping_frontend, kernel_types=(Kernel,))
            control = c.ControlBinding('max', 128, c.ControlOrigin.COMMON_PREFIX, 'prefix-reduce')
            result = extractor.extract(source_prefix_control_region, {'x': self.tensor(), 'n': control})
        self.assertTrue(result.graph.requires_common_prefix)


if __name__ == '__main__': unittest.main()

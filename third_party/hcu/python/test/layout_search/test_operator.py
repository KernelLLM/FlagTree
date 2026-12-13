import importlib
import inspect
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package
import test_host as fixtures
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
h = importlib.import_module(PACKAGE_NAME + '.host')
o = importlib.import_module(PACKAGE_NAME + '.operator')


class Tensor:
    def __init__(self, storage, *, pointer=None, shape=(256,), stride=(1,), offset=0):
        self.storage = storage; self.pointer = storage if pointer is None else pointer
        self.shape = shape; self.strides = stride; self.offset = offset
        self.dtype = 'torch.bfloat16'
    def stride(self): return self.strides
    def data_ptr(self): return self.pointer
    def untyped_storage(self): return SimpleNamespace(data_ptr=lambda: self.storage)
    def storage_offset(self): return self.offset
    def __eq__(self, other): raise AssertionError('Tensor payload equality must not be used')


class Native:
    def __init__(self, records): self.records = records
    def __getitem__(self, grid): return lambda *args: self.records.append((grid, args))


class OperatorTests(unittest.TestCase):
    def test_jit_constexpr_globals_use_the_official_value_comparison(self):
        import copy
        import triton.language as tl
        namespace={'ENUM':tl.constexpr(0)}
        expected=copy.deepcopy(namespace['ENUM'])
        self.assertIsNot(expected,namespace['ENUM'])
        function=SimpleNamespace(used_global_vals={('ENUM',id(namespace)):(expected,namespace)})
        extraction=SimpleNamespace(guards=(),jit_functions=(function,))
        o.check_source_guards(extraction)
        namespace['ENUM']=tl.constexpr(1)
        with self.assertRaisesRegex(RuntimeError,'Global variable ENUM has changed'):
            o.check_source_guards(extraction)

    def test_official_capture_and_search_share_the_entry_deadline(self):
        limits = importlib.import_module(PACKAGE_NAME + '.candidates').CandidateLimits(wall_time_seconds=10)
        extraction = SimpleNamespace(graph=object(), sources={})
        with tempfile.TemporaryDirectory() as root, \
                patch.object(o.time, 'monotonic', return_value=100), \
                patch.object(o, 'JITHostExtractor') as extractor, \
                patch.object(o, 'OperatorSearch') as search, \
                patch.object(o, 'PreparedOperator') as prepared:
            extractor.return_value.extract.return_value = extraction
            search.return_value.compile.return_value = o.WinnerBundle(
                None, o.Choice('baseline', 'all_candidates', 'exhaustive'), {}, Path(root) / 'report.json', {})
            result = o.prepare_operator(lambda: None, {}, root, limits=limits, compile_mode='all-candidates')
            self.assertEqual(extractor.call_args.kwargs['deadline'], 110)
            self.assertEqual(search.return_value.compile.call_args.kwargs['deadline'], 110)
            self.assertIs(result, prepared.return_value)

    def test_capture_exhaustion_cannot_start_a_fresh_search_budget(self):
        limits = importlib.import_module(PACKAGE_NAME + '.candidates').CandidateLimits(wall_time_seconds=10)
        with tempfile.TemporaryDirectory() as root, \
                patch.object(o.time, 'monotonic', side_effect=[100, 111]), \
                patch.object(o, 'JITHostExtractor'), \
                patch.object(o, 'OperatorSearch') as search:
            with self.assertRaises(TimeoutError):
                o.prepare_operator(lambda: None, {}, root, limits=limits, compile_mode='all-candidates')
            search.assert_not_called()

    def test_tensor_guards_check_metadata_and_alias_without_payloads(self):
        spec = c.TensorSpec('x', (256,), 'bf16', (1,), 's0')
        storage = o.StorageBindings()
        o.validate_metadata(spec, Tensor(4096), storage)
        o.validate_metadata(spec, Tensor(4096), storage)
        with self.assertRaisesRegex(c.ContractError, 'alias'):
            o.validate_metadata(spec, Tensor(8192), storage)
        from dataclasses import replace
        view = replace(spec, name='view', strides=(2,), offset=8)
        o.validate_metadata(view, Tensor(4096, pointer=4112, stride=(2,), offset=8), storage)
        with self.assertRaisesRegex(c.ContractError, 'metadata'):
            o.validate_metadata(view, Tensor(4096, pointer=4112, stride=(2,), offset=0), storage)
        independent = replace(spec, name='y', storage='s1')
        with self.assertRaisesRegex(c.ContractError, 'alias'):
            o.validate_metadata(independent, Tensor(4096), storage)
        o.validate_metadata(independent, Tensor(8192), storage)
        with self.assertRaisesRegex(c.ContractError, 'alignment'):
            o.validate_metadata(spec, Tensor(4096, pointer=4100), o.StorageBindings())
        with self.assertRaisesRegex(c.ContractError, 'metadata'):
            o.validate_metadata(spec, Tensor(4096, shape=(128,)), o.StorageBindings())

    def test_mutable_captured_metadata_does_not_guard_against_itself(self):
        config = {'num_warps': 4, 'nested': [1, 2]}
        namespace = {'config': config}
        extraction = SimpleNamespace(guards=(('mapping', namespace, 'config', h.binding_snapshot(config)),), jit_functions=())
        o.check_source_guards(extraction)
        config['nested'].append(3)
        with self.assertRaises(c.ContractError): o.check_source_guards(extraction)

    def test_replay_uses_selected_kernel_for_each_occurrence_and_rejects_extra_calls(self):
        helper = fixtures.HostTests()
        with tempfile.TemporaryDirectory() as root:
            extraction = helper.extractor(root).extract(fixtures.two_kernel_region, {'x': helper.tensor(), 'repeats': 2})
        artifacts = {call.id: SimpleNamespace(metadata={'num_warps': 2}) for call in extraction.graph.calls}
        prepared = SimpleNamespace(extraction=extraction, bundle=SimpleNamespace(artifacts=artifacts))
        records = []; kernels = {call.id: Native(records) for call in extraction.graph.calls}
        abi = [{'index': index, 'type': '!tt.ptr<bf16>' if index < 2 else 'i32', 'source_names': [name]}
               for index, name in enumerate(('x', 'y', 'N'))]
        invocation = o.PreparedInvocation(prepared, kernels, {call.id: abi for call in extraction.graph.calls}, o.StorageBindings())
        x, y = Tensor(4096), Tensor(8192)
        for _ in range(2): invocation.run_jit(fixtures.kernel, (x, y, 256), (2,), False, {'BLOCK': 128, 'num_warps': 4})
        self.assertEqual(invocation.position, 2)
        self.assertEqual(len(records), 2)
        self.assertTrue(all(record[0] == (2, 1, 1) for record in records))
        with self.assertRaisesRegex(c.ContractError, 'extra'):
            invocation.run_jit(fixtures.kernel, (x, y, 256), (2,), False, {'BLOCK': 128, 'num_warps': 4})

    def test_replay_reuses_verified_grid_binding_and_original_descriptor_launcher(self):
        import triton
        import triton.language as tl
        from triton.tools.tensor_descriptor import TensorDescriptor

        @triton.jit
        def descriptor_kernel(desc, BLOCK: tl.constexpr = 128):
            pass

        base = Tensor(4096)
        base.dtype = type('DType', (str,), {'itemsize': 2})('torch.bfloat16')
        desc = TensorDescriptor(base, [256], [1], [128])
        abi = [{'index': i, 'source_names': ['desc']} for i in range(6)]
        spec = c.TensorSpec('base', (256,), 'bf16', (1,), 's0')
        calls = tuple(c.KernelCall(f'call{i}', 'desc', ('base',), (1, 1, 1), 'grid',
                                  arguments=(c.ArgumentBinding(0, tensor='base'),)) for i in range(2))
        specialization_id = {'compile_hash': 'descriptor'}
        extraction = SimpleNamespace(
            graph=SimpleNamespace(calls=calls, controls=(), tensors=(spec,)),
            jit_functions=(descriptor_kernel,) * 2,
            exports=(SimpleNamespace(jit_identity=specialization_id),) * 2,
            sources={call.id: SimpleNamespace(options={}) for call in calls})
        metadata = {'num_warps': 4}
        prepared = SimpleNamespace(extraction=extraction, bundle=SimpleNamespace(
            artifacts={call.id: SimpleNamespace(metadata=metadata) for call in calls}))
        official_launches, selected_launches, bound_calls, hook_calls, grid_calls = [], [], [], [], []
        launch_grids = []
        compiled = SimpleNamespace(
            function=123, packed_metadata=(), metadata=SimpleNamespace(),
            launch_metadata=lambda grid, *_: launch_grids.append(grid),
            run=lambda *args: official_launches.append(args))

        def binder(*args, **kwargs):
            bound_calls.append((args, kwargs))
            return {'desc': args[0], 'BLOCK': 128}, [('descriptor', ''), ('constexpr', 128)], {}

        def grid(values):
            self.assertIs(values['desc'], desc)
            self.assertEqual(values['BLOCK'], 128)
            grid_calls.append(values)
            return (len(grid_calls),)

        descriptor_kernel.add_pre_run_hook(lambda *a, **kw: hook_calls.append((a, kw)))
        kernel_cache = {}
        descriptor_kernel.device_caches = {0: (kernel_cache, {}, None, None, binder)}
        jit = importlib.import_module('triton.runtime.jit')
        driver = SimpleNamespace(active=SimpleNamespace(get_current_device=lambda: 0, get_current_stream=lambda _: 42))
        kernels = {calls[0].id: None, calls[1].id: Native(selected_launches)}
        invocation = o.PreparedInvocation(prepared, kernels, {call.id: abi for call in calls}, o.StorageBindings())
        with patch.object(jit, 'driver', driver), \
                patch.object(jit, 'compute_cache_key', return_value='k'), \
                patch.object(descriptor_kernel, '_pack_args', return_value=(None, None, None, None)), \
                patch.object(descriptor_kernel, '_do_compile', return_value=compiled) as compile_, \
                patch.object(o, 'official_specialization', return_value=(specialization_id, {})) as identity:
            self.assertIs(invocation.run_jit(descriptor_kernel, (desc,), grid, False, {}), compiled)
            self.assertIs(compile_.call_args.args[-1], False)  # Real launch, not warmup compilation.
            kernel_cache['k'] = compiled
            with self.assertRaisesRegex(c.ContractError, 'grid differs'):
                invocation.run_jit(descriptor_kernel, (desc,), grid, False, {})
            identity.assert_called_once_with(compiled)
        self.assertEqual(invocation.position, 1)
        self.assertEqual((len(bound_calls), len(hook_calls), len(grid_calls)), (2, 2, 2))
        self.assertEqual(launch_grids, [(1,)])
        self.assertEqual(len(official_launches), 1)
        self.assertEqual(official_launches[0][:4], (1, 1, 1, 42))
        self.assertIs(official_launches[0][-2], desc)
        self.assertEqual(official_launches[0][-1], 128)
        self.assertEqual(selected_launches, [])

    def test_source_guard_drift_is_rejected_before_native_launch(self):
        extraction = SimpleNamespace(guards=(('jit-source', SimpleNamespace(src='new'), None, 'old'),), jit_functions=())
        with self.assertRaisesRegex(c.ContractError, 'JIT source'):
            o.check_source_guards(extraction)


    def test_wrong_device_rejected_from_metadata_before_any_launch(self):
        tensor = Tensor(4096)
        spec = c.TensorSpec('x', (256,), 'bf16', (1,), 's0')
        tensor.device = SimpleNamespace(type='cuda', index=1)
        with self.assertRaisesRegex(c.ContractError, 'device'):
            o.validate_metadata(spec, tensor, o.StorageBindings(), expected_device=0)
        tensor.device = SimpleNamespace(type='cpu', index=None)
        with self.assertRaisesRegex(c.ContractError, 'device'):
            o.validate_metadata(spec, tensor, o.StorageBindings(), expected_device=0)
        tensor.device = SimpleNamespace(type='cuda', index=0)
        o.validate_metadata(spec, tensor, o.StorageBindings(), expected_device=0)


if __name__ == '__main__': unittest.main()

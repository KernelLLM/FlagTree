"""Exercise the real registration functions without compiling 64 binaries."""
import ast
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import unittest


class Recorder:
    def __init__(self, trace, prefix=''):
        self.trace = trace
        self.prefix = prefix

    def __getattr__(self, key):
        if key == 'add_stream_pipeline':
            raise AttributeError(key)
        return Recorder(self.trace, self.prefix + '.' + key)

    def __call__(self, *args):
        if self.prefix == 'ir.pass_manager':
            self.trace.append(('manager',))
            return Recorder(self.trace, 'pm')
        self.trace.append((self.prefix, *args[1:]))
        if self.prefix == 'hcu.layout.prepare':
            return args[0]


def registrations(path, flags, *, planned=False, candidate_mode=True):
    buffer, asynchronous, epilogue, pingpong, transpose, lite = flags
    trace = []
    module = ast.parse(Path(path).read_text())
    backend = next(c for c in module.body if isinstance(c, ast.ClassDef) and c.name == 'HIPBackend')
    backend.bases.clear()
    backend.body = [fn for fn in backend.body if isinstance(fn, ast.FunctionDef)
                    and fn.name in ('make_ttgir', '_ttgir_prefix', '_ttgir_suffix', '_ttgir_metadata',
                                    'validate_layout_search_options', 'make_layout_planning_ttgir', 'make_layout_suffix')]
    cfg = SimpleNamespace(use_async_copy=asynchronous, use_buffer_ops=buffer, use_buffer_atomics=True,
                          buffer_ops_analyze_small_tensor_range=False)
    env = {key: Recorder(trace, key) for key in ('ir', 'tle', 'passes', 'hcu')}
    env.update(knobs=SimpleNamespace(hcu=cfg), COMMON_IR_ENABLED=False, os=SimpleNamespace(getenv=lambda _: None),
               DistributedRtContext=lambda: SimpleNamespace(is_lite_mode=lite),
               is_pingpong_schedule_enabled=lambda *_: pingpong, is_in_thread_transpose_enabled=lambda _: transpose)
    exec(compile(ast.Module(body=[backend], type_ignores=[]), str(path), 'exec'), env)
    options = SimpleNamespace(arch='gfx936', num_warps=4, warp_size=64, num_ctas=1, optimize_epilogue=epilogue,
                              matrix_instr_nonkdim=0, kpack=1, mmac_layout_force=0, num_stages=2,
                              async_copy_use_single_buffer=False, schedule_hint='none', wasp_enabled=False,
                              wdra_enabled=False)
    mod = SimpleNamespace(context=None, get_operation=lambda: SimpleNamespace(get_str_attr=lambda _: ''),
                          get_tensordesc_metadata=lambda: [])
    cls = env['HIPBackend']
    if planned:
        snapshot = cls.make_layout_planning_ttgir(mod, {}, options, candidate_mode=candidate_mode)
        cls.make_layout_suffix(snapshot, {}, options)
    else:
        cls.make_ttgir(mod, {}, options)
    return trace


BACKEND = Path(__file__).resolve().parents[3] / 'backend/compiler_hcu.py'


class PipelineTests(unittest.TestCase):
    def test_planning_snapshot_follows_mma_and_precedes_dot_optimizations(self):
        flags = (True, False, True, False, False, False)
        for mode in (True, False):
            with self.subTest(candidate_mode=mode):
                trace = registrations(BACKEND, flags, planned=True, candidate_mode=mode)
                names = [entry[0].split('.')[-1] for entry in trace]
                point = trace.index(('pm.run', 'hcu_layout_planning_snapshot'))
                self.assertEqual(names[point - 2:point], ['add_accelerate_matmul', 'add_canonicalizer'])
                official = registrations(BACKEND, flags)
                self.assertEqual(trace[:point - 1], official[:point - 1])
                self.assertEqual(names[point + 1:point + 3], ['prepare', 'prepare_in_place'])
                start = names.index('add_optimize_dot_operands')
                self.assertGreater(start, point)
                self.assertEqual(names[start:start + 5], [
                    'add_optimize_dot_operands', 'add_mls_encoding_insertion', 'add_canonicalizer',
                    'add_hoist_layout_conversions', 'add_fuse_nested_loops'])
                self.assertLess(names.index('add_cse_with_origins'), names.index('add_update_async_wait_count'))

    def test_registration_matrix(self):
        for flags in product((False, True), repeat=6):
            with self.subTest(flags=flags):
                trace = registrations(BACKEND, flags)
                names = [entry[0].split('.')[-1] for entry in trace]
                self.assertEqual(names.count('manager'), 2)
                self.assertEqual(names.count('add_cse'), 1)
                self.assertNotIn('add_cse_with_origins', names)
                self.assertEqual(names.count('add_remove_layout_conversions'), 4 + int(flags[4]))
                self.assertEqual(names.count('add_optimize_epilogue'), int(flags[2]))
                self.assertEqual(names[names.index('add_hoist_layout_conversions') + 1], 'add_fuse_nested_loops')
                self.assertEqual(names[names.index('add_mls_lowering_pass') - 1], 'add_remove_layout_conversions')
                self.assertEqual(names.count('add_canonicalizer'), 4 + int(flags[0]))
                if flags[4] or flags[5]:
                    with self.assertRaisesRegex(ValueError, 'Unsupported HCU layout search configuration'):
                        registrations(BACKEND, flags, planned=True)
                    continue
                candidate = registrations(BACKEND, flags, planned=True)
                selected = [entry[0].split('.')[-1] for entry in candidate]
                self.assertNotIn('add_optimize_epilogue', selected)
                self.assertNotIn('add_cse', selected)
                self.assertEqual(selected.count('add_canonicalizer'), names.count('add_canonicalizer') + 2)
                for name in ('add_accelerate_matmul', 'add_remove_layout_conversions',
                             'add_optimize_dot_operands', 'add_mls_encoding_insertion', 'add_hoist_layout_conversions',
                             'add_schedule_loops', 'add_mls_lowering_pass', 'add_cse_with_origins'):
                    self.assertEqual(selected.count(name), 1, name)
                self.assertEqual(selected.index('add_remove_layout_conversions'), selected.index('add_f32_dot_tc') + 1)
                end = selected.index('add_accelerate_matmul') + 1
                self.assertEqual(candidate[:end], trace[:end])


class ContinuationTests(unittest.TestCase):
    def test_must_compile_the_scored_bytes(self):
        import importlib
        import json
        import tempfile
        from _support import PACKAGE_NAME, load_package
        load_package()
        search = importlib.import_module(PACKAGE_NAME + '.search')
        with tempfile.TemporaryDirectory() as work:
            directory = Path(work)
            final = directory / 'final.ttgir'
            final.write_text('verified')
            upper = directory / 'upper.json'
            upper.write_text(json.dumps({'operations': [{'callsite': 'k0'}]}))
            contract = {str(path): search.file_sha256(path) for path in [final, upper]}
            request = {'read_contract': contract, 'candidates': [
                {'id': 'selected', 'ttgir': {'upper_ir': str(upper), 'kernels': [{'ttgir': str(final)}]}}]}
            graph = SimpleNamespace(calls=('k0',))
            mapping = {'k0': SimpleNamespace(directory=directory)}
            self.assertEqual(search.verify_scored_files(request, 'selected', graph, mapping),
                             {'k0': contract[str(final)]})
            final.write_text('different')
            with self.assertRaisesRegex(search.ContractError, 'final.ttgir'):
                search.verify_scored_files(request, 'selected', graph, mapping)
            final.write_text('verified')
            upper.write_text('{}')
            with self.assertRaisesRegex(search.ContractError, 'caller'):
                search.verify_scored_files(request, 'selected', graph, mapping)

    def test_codegen_cache_preserves_descriptor_types(self):
        import importlib
        import tempfile
        from _support import PACKAGE_NAME, load_package
        load_package()
        engine = importlib.import_module(PACKAGE_NAME + '.compiler')
        cache = importlib.import_module(PACKAGE_NAME + '.stage_cache')
        with tempfile.TemporaryDirectory() as work:
            stages = cache.StageCache(work)
            for value in ((1, 2), [1, 2]):
                for first in (True, False):
                    meta = {'tensordesc_meta': value}
                    def compute():
                        self.assertTrue(first)
                        meta['added'] = (0.25, [True])
                        return 'module'
                    engine.cached_codegen_stage(stages, 'toolchain', 'llvm', 'source', meta, compute)
                    self.assertEqual(meta, {'tensordesc_meta': value, 'added': (0.25, [True])})

    def test_unsupported_explicit_boundaries(self):
        import importlib
        from _support import PACKAGE_NAME, load_package
        load_package()
        engine = importlib.import_module(PACKAGE_NAME + '.compiler')
        contracts = importlib.import_module(PACKAGE_NAME + '.contracts')
        for text in ('tle.gpu.set_layout', 'tle.explicit_memory_encoding', 'tle.explicit_encoding.0'):
            with self.assertRaises(contracts.UnsupportedScope):
                engine.check_search_scope(text)
        engine.check_search_scope('tt.load %p : tensor<256x!tt.ptr<f32>>')

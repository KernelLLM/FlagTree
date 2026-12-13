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


def registrations(path, flags, candidate=False):
    buffer, asynchronous, epilogue, pingpong, transpose, lite = flags
    trace = []
    module = ast.parse(Path(path).read_text())
    backend = next(c for c in module.body if isinstance(c, ast.ClassDef) and c.name == 'HIPBackend')
    backend.bases.clear()
    backend.body = [fn for fn in backend.body if isinstance(fn, ast.FunctionDef)
                    and fn.name in ('make_ttgir', '_ttgir_prefix', '_ttgir_remaining', '_ttgir_metadata')]
    cfg = SimpleNamespace(use_async_copy=asynchronous, use_buffer_ops=buffer, use_buffer_atomics=True,
                          buffer_ops_analyze_small_tensor_range=False)
    env = {key: Recorder(trace, key) for key in ('ir', 'tle', 'passes', 'hcu')}
    env.update(knobs=SimpleNamespace(hcu=cfg), DistributedRtContext=lambda: SimpleNamespace(is_lite_mode=lite),
               is_pingpong_schedule_enabled=lambda *_: pingpong, is_in_thread_transpose_enabled=lambda _: transpose)
    exec(compile(ast.Module(body=[backend], type_ignores=[]), str(path), 'exec'), env)
    options = SimpleNamespace(arch='gfx936', num_warps=4, warp_size=64, num_ctas=1, optimize_epilogue=epilogue,
                              matrix_instr_nonkdim=0, kpack=1, mmac_layout_force=0, num_stages=2,
                              async_copy_use_single_buffer=False, schedule_hint='none', wasp_enabled=False)
    mod = SimpleNamespace(context=None, get_operation=lambda: SimpleNamespace(get_str_attr=lambda _: ''),
                          get_tensordesc_metadata=lambda: [])
    cls = env['HIPBackend']
    if candidate:
        pm = cls._ttgir_prefix(mod, options, cut='hoist', candidate=True)
        cls._ttgir_remaining(pm, options, cut='hoist')
    else:
        cls.make_ttgir(mod, {}, options)
    return trace


BACKEND = Path(__file__).resolve().parents[3] / 'backend/compiler_hcu.py'


class PipelineTests(unittest.TestCase):
    def test_registration_matrix(self):
        for flags in product((False, True), repeat=6):
            with self.subTest(flags=flags):
                trace = registrations(BACKEND, flags)
                names = [entry[0].split('.')[-1] for entry in trace]
                self.assertEqual(names.count('manager'), 2)
                self.assertEqual(names.count('add_remove_layout_conversions'), 4 + int(flags[4]))
                self.assertEqual(names[names.index('add_hoist_layout_conversions') + 1], 'add_fuse_nested_loops')
                self.assertEqual(names[names.index('add_mls_lowering_pass') - 1], 'add_remove_layout_conversions')
                self.assertEqual(names.count('add_canonicalizer'), 4 + int(flags[0]))
                if flags[4] or flags[5]:
                    continue
                candidate = registrations(BACKEND, flags, True)
                selected = [entry[0].split('.')[-1] for entry in candidate]
                self.assertEqual(selected.count('add_remove_layout_conversions'), 3)
                self.assertEqual(selected.count('add_schedule_loops'), 1)
                self.assertEqual(selected.count('add_canonicalizer'), names.count('add_canonicalizer') + 2)
                self.assertEqual(selected.count('add_accelerate_matmul_candidates'), 1)

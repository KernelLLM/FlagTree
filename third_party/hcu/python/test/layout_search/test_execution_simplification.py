"""Contracts at the narrowed execution boundaries, independent of GPU timing."""
import importlib
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package

load_package()
runtime = importlib.import_module(PACKAGE_NAME+'.runtime')
operator = importlib.import_module(PACKAGE_NAME+'.operator')
worker = importlib.import_module(PACKAGE_NAME+'.model_worker')
recording = importlib.import_module(PACKAGE_NAME+'.recording')


class ExecutionBoundaryTests(unittest.TestCase):
    def test_binding_plan_keeps_descriptor_order_and_reads_current_values(self):
        abi = [{'index':i, 'source_names':[name]} for i,name in enumerate(('x','desc','n','desc'))]
        binder = runtime.ArgumentBinder(abi, ('x','desc','n'))
        self.assertEqual(binder.structured_names, {'desc'})
        values = {'x':1, 'desc':(2,3), 'n':4}
        self.assertEqual(binder.bind(values, expansions={'desc':tuple}), (1,2,4,3))
        values['n'] = 8
        self.assertEqual(binder.bind(values, expansions={'desc':tuple}), (1,2,8,3))
        with self.assertRaisesRegex(ValueError,'count mismatch'):
            binder.bind(values, expansions={'desc':lambda _: (2,)})

    def test_source_cache_detects_live_code_replacement(self):
        def original(): return 1
        def replacement(): return 2
        source = inspect.getsource(original)
        import textwrap
        extraction = SimpleNamespace(guards=(('function-source', original, None, textwrap.dedent(source)),), jit_functions=())
        cache = {}
        operator.check_source_guards(extraction, source_cache=cache)
        with patch.object(operator.inspect,'getsource',side_effect=AssertionError('unchanged file reread')):
            operator.check_source_guards(extraction, source_cache=cache)
        original.__code__ = replacement.__code__
        with self.assertRaisesRegex(ValueError,'code changed'):
            operator.check_source_guards(extraction, source_cache=cache)

    def test_request_validation_rejects_backend_specs_and_labels(self):
        from cost_model_ttgir.inputs import InputError, validate_request
        spec = {'kernels': []}
        request = {'schema': 'ttgir-request.v1', 'id': 'pool', 'instance': {},
                   'candidates': [{'id': 'a', 'layout_identity': 'a', 'ttgir': spec}], 'read_contract': {}}
        validate_request(request, verify_hashes=False)
        for unexpected in ({'timing': 1.}, {'kernels': [{'llir': '/unused.llir'}]}):
            spec.update(unexpected)
            with self.assertRaises(InputError):
                validate_request(request, verify_hashes=False)
            spec.clear()

    def test_progress_throttles_events_but_publishes_terminal_state(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'progress.json'
            writer = recording.ProgressWriter(path,interval=5.)
            with patch.object(recording.time,'monotonic',return_value=1.):
                writer({'done':1})
                writer({'done':2})
                self.assertEqual(json.loads(path.read_text()),{'done':1})
                writer({'done':3,'status':'failed'},final=True)
            self.assertEqual(json.loads(path.read_text()),{'done':3,'status':'failed'})


if __name__ == '__main__': unittest.main()

import importlib
import os
import sys
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME,load_package
load_package()
resources=importlib.import_module(PACKAGE_NAME+'.resources')
pc=importlib.import_module(PACKAGE_NAME+'.prepared_cache')
operator=importlib.import_module(PACKAGE_NAME+'.operator')
contracts=importlib.import_module(PACKAGE_NAME+'.contracts')


def fake_modules():
    modules={name:ModuleType(name) for name in ('triton','triton.runtime','triton.runtime.cache','triton.runtime._layout_region','triton._C','triton._C.libtriton')}
    modules['triton'].knobs = SimpleNamespace(hcu=SimpleNamespace(), _HCU_LAYOUT_SEARCH_ENABLED=True)
    modules['triton.runtime.cache'].triton_key=lambda:'compiler'
    modules['triton._C.libtriton'].get_cache_invalidating_env_vars=lambda:{}
    modules['triton.runtime._layout_region'].active_layout_region=SimpleNamespace(get=lambda:None)
    return modules


class ModelRuntimeIdentityTests(unittest.TestCase):
    def test_controls_are_canonical_and_invalid_values_are_rejected(self):
        with patch.dict(os.environ,{},clear=True):self.assertEqual(resources.model_runtime_options(),{'output_mode':'fast'})
        with patch.dict(os.environ,{'HCU_LAYOUT_OUTPUT_MODE':'evidence'}):
            self.assertEqual(resources.model_runtime_options(),{'output_mode':'evidence'})
        with patch.dict(os.environ,{'HCU_LAYOUT_OUTPUT_MODE':'invalid'}):
            with self.assertRaises(ValueError):resources.model_runtime_options()
    def test_prepared_identity_does_not_bind_search_output_policy(self):
        with patch.dict(sys.modules,fake_modules()),patch.object(pc,'identity',side_effect=lambda x:x),patch.object(resources,'model_identity',return_value='model'):
            with patch.dict(os.environ,{'HCU_LAYOUT_OUTPUT_MODE':'fast'}):a=pc.deployment_identity()
            with patch.dict(os.environ,{'HCU_LAYOUT_OUTPUT_MODE':'evidence'}):b=pc.deployment_identity()
            self.assertEqual(a,b)
    def test_host_fallback_replay_does_not_depend_on_search_controls(self):
        fn=lambda x:x+1
        with patch.dict(sys.modules,fake_modules()):
            bundle=SimpleNamespace(choice=SimpleNamespace(status='fallback_host_scope'))
            with patch.dict(os.environ,{'HCU_LAYOUT_OUTPUT_MODE':'fast'}):
                prepared=operator.PreparedOperator(fn,{},None,bundle)
            with patch.dict(os.environ,{'HCU_LAYOUT_OUTPUT_MODE':'evidence'}):
                self.assertEqual(prepared(3),4)

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

TOOLS=Path(__file__).resolve().parents[3]/'tools/layout_search'
previous=list(sys.path);sys.path.insert(0,str(TOOLS))
try:
    spec=importlib.util.spec_from_file_location('_tle_benchmark_test',TOOLS/'benchmark_tle.py')
    benchmark=importlib.util.module_from_spec(spec);spec.loader.exec_module(benchmark)
finally:sys.path[:]=previous

class BenchmarkContractTests(unittest.TestCase):
    def test_source_jit_attribute_changes_are_forwarded(self):
        kernel=SimpleNamespace(do_not_specialize=[])
        proxy=benchmark.SourceKernelProxy(kernel,SimpleNamespace())
        proxy.do_not_specialize=['a_desc','b_desc','c_desc']
        self.assertEqual(kernel.do_not_specialize,['a_desc','b_desc','c_desc'])
        self.assertIs(proxy.kernel,kernel)

    def test_proxy_preserves_source_launch_grid_and_arguments(self):
        calls=[];kernel=SimpleNamespace()
        harness=SimpleNamespace(launch=lambda *args:calls.append(args))
        proxy=benchmark.SourceKernelProxy(kernel,harness);proxy[(80,)](1,2,num_warps=8)
        self.assertEqual(calls,[(kernel,(1,2),(80,),{'num_warps':8})])

    def test_case_identity_and_upper_only_matrix(self):
        self.assertEqual(benchmark.case_id(('dx',2,32,'float32')),'dx_2_32_float32')
        self.assertEqual(len(benchmark.OPS),8)
        source=(TOOLS/'benchmark_tle.py').read_text()
        self.assertIn("job[0].split('/')[-1]==operator",source)
        self.assertNotIn('gluon_optimized.py',source)

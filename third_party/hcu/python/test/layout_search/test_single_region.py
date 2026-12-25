"""Single-region contracts. Native cases need only the CPU HCU build."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.getenv('HCU_LAYOUT_NATIVE_TESTS') == '1', 'requires matching HCU compiler')
class NativeSingleRegionTests(unittest.TestCase):
    def test_buffer_atomic_replacement_keeps_both_anchors(self):
        from triton.backends.hcu.layout_search.compiler import KernelCompiler
        from triton.backends.hcu.layout_search.native import baseline_materialization

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
                'AMDGCN_USE_BUFFER_OPS': '1', 'AMDGCN_USE_BUFFER_ATOMICS': '1'}):
            path = Path(root) / 'atomic.ttir'
            path.write_text('''
            module {
              tt.func public @add(%x: !tt.ptr<i32> {tt.pointer_range = 32 : i32}) {
                %i = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
                %p = tt.splat %x : !tt.ptr<i32> -> tensor<512x!tt.ptr<i32>>
                %q = tt.addptr %p, %i : tensor<512x!tt.ptr<i32>>, tensor<512xi32>
                %old = tt.atomic_rmw add, relaxed, gpu, %q, %i : (tensor<512x!tt.ptr<i32>>, tensor<512xi32>) -> tensor<512xi32>
                tt.return
              }
            }''')
            cc = KernelCompiler(path, candidate_mode=True, candidate_cap=0)
            prepared = cc.prepare_selected_ir(baseline_materialization(cc.catalog))
            self.assertIn('hcug.buffer_atomic_rmw', prepared['final_ir'])
            self.assertEqual({d['role'] for d in prepared['certificate']['decisions']
                              if d['kind'] == 'hcug.buffer_atomic_rmw'}, {'atomic-value', 'atomic-result'})

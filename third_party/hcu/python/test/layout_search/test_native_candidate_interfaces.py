"""Native endpoint capabilities needed by complete candidate templates."""
import os
from pathlib import Path
import tempfile
import unittest

ENABLED = os.environ.get('HCU_LAYOUT_NATIVE_TESTS') == '1'
if ENABLED:
    import triton
    import triton.language as tl

    @triton.jit
    def _ordered_metadata_scan(source, target):
        offsets = tl.arange(0, 512)
        values = tl.load(source + offsets)
        indices = tl.cumsum(values)
        tl.store(target + indices, 1)

    @triton.jit
    def _field_axis_transport(source, target):
        a = tl.arange(0, 2)
        b = tl.arange(0, 32)
        c = tl.arange(0, 8)
        offsets = a[:, None, None] * 256 + b[None, :, None] * 8 + c[None, None, :]
        values = tl.load(source + offsets)
        values = tl.trans(values, (1, 0, 2))
        values = tl.reshape(values, (64, 8))
        out = tl.arange(0, 64)[:, None] * 8 + c[None, :]
        tl.store(target + out, values)


@unittest.skipUnless(ENABLED, 'Native compiler test is opt-in')
class NativeCandidateInterfaceTests(unittest.TestCase):
    def catalog(self, function, dtype):
        from triton.backends.hcu.layout_search.frontend import export_jit_specialization
        import torch
        from triton.backends.hcu.layout_search.compiler import KernelCompiler
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        source = torch.ones((512,), device='cuda', dtype={'i32': torch.int32, 'bf16': torch.bfloat16}[dtype])
        target = torch.empty((513,), device='cuda', dtype=source.dtype)
        exported = export_jit_specialization(function, dict(source=source, target=target), (1,),
            Path(directory.name) / 'frontend', callsite='call0', options=dict(num_warps=4, num_stages=2))
        return KernelCompiler(exported.source.ttir, exported.source.options, candidate_mode=True, candidate_cap=0).catalog

    def test_metadata_scan_has_finite_native_transport_endpoints(self):
        catalog = self.catalog(_ordered_metadata_scan, 'i32')
        families = {seed['family'] for op in catalog['operations'] for port in op['results']
                    for seed in port.get('candidates', ())}
        self.assertIn('metadata-collective-transport-2', families)
        self.assertIn('metadata-collective-transport-4', families)

    def test_rank_three_field_axis_has_one_native_scalar_alternative(self):
        catalog = self.catalog(_field_axis_transport, 'bf16')
        candidates = [seed for op in catalog['operations'] for port in op['results']
                      for seed in port.get('candidates', ())
                      if seed['family'] == 'memory-register-order-field-axis']
        self.assertTrue(candidates)
        self.assertTrue(all(seed['geometry']['size_per_thread'] == [1, 1, 1] for seed in candidates))


if __name__ == '__main__':
    unittest.main()

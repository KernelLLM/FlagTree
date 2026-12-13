"""Keep unmodeled host work on the ordinary official execution path."""
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from _support import PACKAGE_NAME,load_package
load_package()
capture=importlib.import_module(PACKAGE_NAME+'.jit_capture')


class HostEffectObservationTests(unittest.TestCase):
    def test_compiler_owned_operations_are_excluded(self):
        import torch
        from unittest.mock import patch
        extractor=capture.JITHostExtractor(Path('unused'))
        with capture.observe_host_effects(ignore=lambda:extractor.inside_jit) as effects:
            with patch.object(extractor,'_capture_jit',side_effect=lambda *args:torch.tensor([1]).item()):
                self.assertEqual(extractor.run_jit(None,(),(),False,{}),1)
        self.assertEqual(effects,set())
        self.assertFalse(extractor.inside_jit)

    def test_tensor_payload_read_is_not_a_compile_constant(self):
        import torch
        value=torch.tensor([3])
        with capture.observe_host_effects() as effects:
            self.assertEqual(value.item(),3)
        self.assertIn('aten::_local_scalar_dense',effects)

    def test_metadata_and_views_do_not_create_a_payload_read(self):
        import torch
        value=torch.arange(8)
        with capture.observe_host_effects() as effects:
            view=value.view(2,4)
            self.assertEqual(tuple(view.shape),(2,4))
        self.assertEqual(effects,set())


GPU=os.environ.get('HCU_LAYOUT_GPU_TESTS')=='1'
if GPU:
    import triton
    import triton.language as tl

    @triton.jit
    def _scope_copy(x,out,B:tl.constexpr):
        offsets=tl.arange(0,B)
        tl.store(out+offsets,tl.load(x+offsets))

    @triton.jit
    def _scope_negative(x,out,B:tl.constexpr):
        offsets=tl.arange(0,B)
        tl.store(out+offsets,-tl.load(x+offsets))

    @triton.jit
    def _scope_increment(x,B:tl.constexpr):
        offsets=tl.arange(0,B)
        tl.store(x+offsets,tl.load(x+offsets)+1)

    @triton.jit
    def _scope_copy_blocks(x, out, B: tl.constexpr):
        offsets = tl.program_id(0) * B + tl.arange(0, B)
        tl.store(out + offsets, tl.load(x + offsets))

    def _host_repeat_views(x, out):
        start = 0
        for blocks in (1, 2, 3):
            end = start + blocks * 64
            _scope_copy_blocks[(blocks,)](x[start:end], out[start:end], 64, num_warps=1)
            start = end

    def _host_two_updates(x):
        _scope_increment[(1,)](x,64,num_warps=1)
        _scope_increment[(1,)](x,64,num_warps=1)

    def _host_failed_after_update(x):
        _scope_increment[(1,)](x,64,num_warps=1)
        raise RuntimeError('original host failed')

    def _host_write(x,out):
        x.add_(1)
        _scope_copy[(1,)](x,out,64,num_warps=1)

    def _host_data_choice(x,out):
        if x[0].item()>0:_scope_copy[(1,)](x,out,64,num_warps=1)
        else:_scope_negative[(1,)](x,out,64,num_warps=1)


@unittest.skipUnless(GPU,'requires exclusive GPU0')
class OfficialHostFallbackTests(unittest.TestCase):
    def test_capture_exports_one_specialization_for_three_grids_and_views(self):
        import torch
        from unittest.mock import patch
        from triton.backends.hcu.layout_search import frontend
        from triton.backends.hcu.layout_search.jit_capture import JITHostExtractor

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            x = torch.arange(384, device='cuda', dtype=torch.float32)
            out = torch.full_like(x, -1)
            with patch.object(frontend, '_export_specialization', wraps=frontend._export_specialization) as export, \
                    patch.object(torch.cuda, 'synchronize', wraps=torch.cuda.synchronize) as synchronize:
                captured = JITHostExtractor(root).extract(_host_repeat_views, {'x': x, 'out': out})
            export.assert_called_once()
            synchronize.assert_called_once()
            calls = captured.graph.calls
            self.assertEqual([call.grid for call in calls], [(1, 1, 1), (2, 1, 1), (3, 1, 1)])
            self.assertEqual(len({call.buffers for call in calls}), 3)
            self.assertEqual(len({source.ttir for source in captured.sources.values()}), 1)
            self.assertEqual(len(list(root.glob('call*/official/kernel.hsaco'))), 1)
            for call in calls[1:]:
                record = json.loads((root / call.id / 'frontend.json').read_text())
                self.assertEqual(record['specialization_callsite'], calls[0].id)
            torch.testing.assert_close(out, x)

    def test_export_failure_keeps_complete_official_execution_without_retry(self):
        import torch
        from unittest.mock import patch
        from triton.backends.hcu.layout_search import operator
        from triton.backends.hcu.layout_search.jit_capture import JITHostExtractor
        def fail(*args,**kwargs): raise ValueError('unsupported ABI export')
        class BrokenExporter(JITHostExtractor):
            def __init__(self,*args,**kwargs): super().__init__(*args,exporter=fail,**kwargs)
        with tempfile.TemporaryDirectory() as directory:
            x=torch.zeros(64,device='cuda')
            with patch.object(operator,'JITHostExtractor',BrokenExporter):
                prepared=operator.prepare_operator(_host_two_updates,dict(x=x),Path(directory)/'retained',compile_mode='all-candidates')
            self.assertEqual(prepared.bundle.choice.status,'fallback_host_scope')
            torch.testing.assert_close(x,torch.full_like(x,2))
            x.zero_();prepared(x);torch.cuda.synchronize()
            torch.testing.assert_close(x,torch.full_like(x,2))
            x.zero_()
            with self.assertRaisesRegex(RuntimeError,'original host failed'):
                operator.prepare_operator(_host_failed_after_update,dict(x=x),Path(directory)/'failed',compile_mode='all-candidates')
            torch.testing.assert_close(x,torch.ones_like(x))

    def test_unmodeled_write_and_changed_data_branch_use_ordinary_jit(self):
        import torch
        from triton.backends.hcu.layout_search.operator import prepare_operator
        from triton.backends.hcu.layout_search.prepared_cache import save_prepared_operator
        from triton.backends.hcu.layout_search.contracts import UnsupportedScope
        class NoModel:
            def export_request(self,*args,**kwargs):raise AssertionError('host effects entered the model')
        with tempfile.TemporaryDirectory() as directory:
            x=torch.ones(64,device='cuda');out=torch.empty_like(x)
            write=prepare_operator(_host_write,dict(x=x,out=out),Path(directory)/'write',model=NoModel(),compile_mode='all-candidates')
            self.assertEqual(write.bundle.choice.status,'fallback_host_scope')
            x.zero_();write(x,out);torch.cuda.synchronize()
            torch.testing.assert_close(out,torch.ones_like(out))
            branch=prepare_operator(_host_data_choice,dict(x=x,out=out),Path(directory)/'branch',model=NoModel(),compile_mode='all-candidates')
            self.assertEqual(branch.bundle.choice.status,'fallback_host_scope')
            x.fill_(-2);branch(x,out);torch.cuda.synchronize()
            torch.testing.assert_close(out,torch.full_like(out,2))
            with self.assertRaises(UnsupportedScope):save_prepared_operator(branch)


if __name__=='__main__':unittest.main()

import unittest, os
from pathlib import Path
import tempfile


@unittest.skipUnless(os.getenv('HCU_LAYOUT_NATIVE_TESTS') == '1', 'requires HCU native compiler')
class AsyncTransferTests(unittest.TestCase):
    def test_final_gfx936_copy_width(self):
        """The requested contiguous group must already be a valid 32-bit write."""
        from triton._C.libtriton import hcu, ir
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
        ctx = ir.context()
        ir.load_dialects(ctx)
        backend.load_dialects(ctx)
        for width in (1, 2, 4):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "copy.ttgir"
                path.write_text("""
                #b = #ttg.blocked<{sizePerThread = [WIDTH], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
                #s = #ttg.swizzled_shared<{vec = WIDTH, perPhase = 1, maxPhase = 1, order = [0]}>
                #m = #ttg.shared_memory
                module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936",
                                   "ttg.threads-per-warp" = 64 : i32, hcu.layout.candidate} {
                  tt.func public @copy(%x: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                                       %dest: !ttg.memdesc<1024xf16, #s, #m, mutable>) {
                    %i = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32, #b>
                    %base = tt.splat %x : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>, #b>
                    %ptr = tt.addptr %base, %i : tensor<1024x!tt.ptr<f16>, #b>, tensor<1024xi32, #b>
                    %t = ttg.async_copy_global_to_local %ptr, %dest : tensor<1024x!tt.ptr<f16>, #b> -> <1024xf16, #s, #m, mutable>
                    tt.return
                  }
                }""".replace("WIDTH", str(width)))
                module = ir.parse_mlir_module(str(path), ctx)
                module.context = ctx
                self.assertTrue(module.verify())
                if width == 2:
                    hcu.layout.finish_candidate(module)
                    self.assertNotIn('hcu.layout.candidate', module.str())
                else:
                    with self.assertRaisesRegex(ValueError, 'direct-to-LDS'):
                        hcu.layout.finish_candidate(module)

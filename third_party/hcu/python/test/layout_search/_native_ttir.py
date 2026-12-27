"""Private TTIR input for HCU layout pass tests."""
import os

import pytest


native = pytest.mark.skipif(os.environ.get('HCU_LAYOUT_NATIVE_TESTS') != '1', reason='native HCU build')


def parse_kernel(tmp_path, text):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(ctx)
    path = tmp_path / 'kernel.ttir'
    path.write_text(text)
    mod = ir.parse_mlir_module(str(path), ctx)
    mod.context = ctx
    return hcu.layout, mod, ir.pass_manager(ctx)

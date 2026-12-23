"""Run the M1 experiment in a fresh process with isolated JIT artifacts."""
import argparse
import os
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def inline_reductions(text):
    """CANN 9.2.1 requires an explicit HIVM inline mode for the two VCG calls."""
    if "_fa_bsnd_m1_kernel" not in text:
        return text
    symbols = ('symbol = "custom_bsnd_rowmax_f32"', 'symbol = "custom_bsnd_rowsum_f32"')
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if any(symbol in line for symbol in symbols):
            if "hivm.hir.custom {" not in line:
                raise RuntimeError("Unexpected HIVM custom op syntax")
            if "hivm.inline_mode" not in line:
                lines[i] = line.replace(
                    "hivm.hir.custom {",
                    "hivm.hir.custom {hivm.inline_mode = #hivm.inline_mode<always_inline>, ",
                    1,
                )
    if not all(symbol in text for symbol in symbols):
        raise RuntimeError("Missing M1 reduction symbols in lowered kernel")
    return "".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["benchmark", "check"])
    args = parser.parse_args()
    # The experimental rewrite is not part of the compiler cache key.
    with TemporaryDirectory(prefix="bsnd-m1-") as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        import torch_npu  # noqa: F401
        from triton.backends.ascend import compiler

        lower = compiler.bc_to_linalg_by_bishengir_opt

        def lower_m1(*args, **kwargs):
            return inline_reductions(lower(*args, **kwargs))

        with patch.object(compiler, "bc_to_linalg_by_bishengir_opt", lower_m1):
            runpy.run_path(str(Path(__file__).with_name(args.target + ".py")), run_name="__main__")


if __name__ == "__main__":
    main()

"""HCU layout conversion removal must preserve explicit TLE layouts beside Wave pins."""

import re

import pytest


_LAYOUTS = """
#base = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [2], order = [0]}>
#explicit = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [2], order = [0]}>
#pin = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [2], order = [0]}>
"""


@pytest.mark.parametrize(
    "explicit,pin,expected,conflict",
    [
        (True, None, 2, False),
        (False, "pin", 4, False),
        (True, "explicit", 2, False),
        (True, "pin", 2, True),
    ],
)
def test_remove_layout_conversions_orders_explicit_and_pinned_layouts(tmp_path, explicit, pin, expected, conflict):
    compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")
    from triton._C.libtriton import ir, passes
    from triton.backends.compiler import GPUTarget

    context = ir.context()
    ir.load_dialects(context)
    compiler.HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)

    layout = "base"
    value = "%arg"
    lines = []
    if explicit:
        lines.append(
            '%hard = ttg.convert_layout %arg {tle.explicit_encoding.0 = #explicit}'
            ' : tensor<512xf32, #base> -> tensor<512xf32, #explicit>'
        )
        value, layout = "%hard", "explicit"
    if pin is not None and pin != layout:
        lines.append(
            f"%soft = ttg.convert_layout {value} : tensor<512xf32, #{layout}> -> tensor<512xf32, #{pin}>"
        )
        value, layout = "%soft", pin
    attr = " {pin_layout}" if pin is not None else ""
    lines.append(f"%out = arith.addf {value}, {value}{attr} : tensor<512xf32, #{layout}>")
    lines.append(f"tt.return %out : tensor<512xf32, #{layout}>")

    body = "\n    ".join(lines)
    path = tmp_path / "layout.ttgir"
    path.write_text(
        _LAYOUTS
        + f"""
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32,
                   ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @kernel(%arg: tensor<512xf32, #base>) -> tensor<512xf32, #{layout}> {{
    {body}
  }}
}}
"""
    )
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    assert module.verify()
    pm = ir.pass_manager(context)
    passes.ttgpuir.add_remove_layout_conversions(pm)
    pm.run(module, "hcu_test_remove_layout_conversions")
    assert module.verify()
    assert bool(module.get_int_attr("ttg.layout_pin_conflict")) is conflict

    printed = module.str_nodebug()
    widths = dict(re.findall(r"(#[\w]+) = #ttg\.blocked<\{sizePerThread = \[(\d+)\]", printed))
    add, = (line for line in printed.splitlines() if "arith.addf " in line)
    encoding, = re.findall(r"tensor<512xf32, (#[\w]+)>", add)
    assert int(widths[encoding]) == expected

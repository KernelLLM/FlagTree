"""Check signed singleton evidence on the read-only native graph API."""

from hashlib import sha256
import json

import pytest


def test_native_graph_exports_only_singleton_integer_constants(tmp_path):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    path = tmp_path / "constants.ttir"
    path.write_text("""module {
  tt.func public @constant_evidence() {
    %positive = arith.constant dense<17> : tensor<1xi32>
    %negative = arith.constant dense<-23> : tensor<1xi32>
    %signed64 = arith.constant dense<-9223372036854775808> : tensor<1x1xi64>
    %i1 = arith.constant dense<true> : tensor<1xi1>
    %multi_splat = arith.constant dense<33> : tensor<2xi32>
    %multi = arith.constant dense<[12, 41]> : tensor<2xi32>
    %float = arith.constant dense<1.25> : tensor<1xf32>
    %wide = arith.constant dense<99> : tensor<1xi65>
    %scalar = arith.constant -7 : i32
    tt.return
  }
}
""")
    module = ir.parse_mlir_module(str(path), context)
    assert module.verify()
    original = module.str_nodebug()
    graph = json.loads(hcu.early_sector_graph(module, "", ""))
    assert graph["read_only"] and module.str_nodebug() == original
    assert graph["input_sha256"] == sha256(original.encode()).hexdigest()
    rows = [row for row in graph["nodes"] if row["operation"] == "arith.constant"]
    assert len(rows) == 9
    assert [row["singleton_integer_constant"] for row in rows[:4]] == [
        17, -23, -(1 << 63), -1,
    ]
    assert all("value" not in row["integer_attributes"] for row in rows[:4])
    assert all("singleton_integer_constant" not in row for row in rows[4:])
    assert rows[-1]["integer_attributes"]["value"] == -7

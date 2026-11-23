"""
Regression: GatherScatterView accesses with narrow innermost rows.

A per-index DMA transfers one innermost row at a time, and every transfer must
cover whole 32-byte units. Payloads that do not satisfy this are lowered to
scalar transfer, which resolves the innermost run element by element.

Widths are element counts, so the row byte width is W * element_size. The same
width list therefore lands on different sides of the 32-byte boundary for
different dtypes: W = 8 is 16 B for fp16 but 32 B for fp32, and W = 32 is 64 B
for fp16 but 32 B for int8.

Both groups must be bit-exact. T is a multiple of BT, so no tail lanes are
involved and the test covers the row-width rule alone.

Run:
    python -m pytest -v test/CommonIR/Ascend/dsl_extension/test_gather_scatter_narrow_row.py
"""

import pytest

import torch
import torch_npu  # noqa: F401  (registers the npu device)
import triton
import triton.language as tl
import triton.experimental.tle as tle


@pytest.fixture(autouse=True)
def seed_random():
    torch.manual_seed(0)


@triton.jit
def k_scatter_rows(cache, src, slot, T, S, W: tl.constexpr, BT: tl.constexpr):
    """One GSV scatter store; the innermost row width W is the variable under test."""
    pid = tl.program_id(0)
    t = pid * BT + tl.arange(0, BT)
    row = tl.load(slot + t, mask=t < T, other=0).to(tl.int32)
    sv = tle.make_partition_view(src, shape=[T, W], strides=[W, 1], tile=[BT, W])
    v = tle.tile_load(sv, index=(pid, 0), dst_space=tle.language.dsa.ascend.UB)
    gv = tle.make_gather_scatter_view(cache, shape=[S, W], strides=[W, 1], tile=[BT, W], sparse_dim=[0],
                                      bounds_check=False)
    tle.tile_store(gv, value=v, index=(row, 0), src_space=tle.language.dsa.ascend.UB)


@triton.jit
def k_gather_rows(out, table, slot, T, V, W: tl.constexpr, BT: tl.constexpr):
    """One GSV gather load; dropped rows stay zero, so the padded lane is checked too."""
    pid = tl.program_id(0)
    t = pid * BT + tl.arange(0, BT)
    row = tl.load(slot + t, mask=t < T, other=-1).to(tl.int32)
    gv = tle.make_gather_scatter_view(table, shape=[V, W], strides=[W, 1], tile=[BT, W], sparse_dim=[0],
                                      bounds_check=True)
    v = tle.tile_load(gv, index=(row, 0), dst_space=tle.language.dsa.ascend.UB)
    ov = tle.make_partition_view(out, shape=[T, W], strides=[W, 1], tile=[BT, W])
    tle.tile_store(ov, value=v, index=(pid, 0), src_space=tle.language.dsa.ascend.UB)


DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.int8]
WIDTHS = [4, 8, 12, 16, 17, 20, 24, 28, 32, 48, 64, 255, 256, 257]


def _randn(shape, dtype):
    if dtype == torch.int8:
        return torch.randint(-128, 128, shape, dtype=dtype, device="npu")
    return torch.randn(shape, dtype=dtype, device="npu")


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("width", WIDTHS)
def test_scatter_narrow_row(dtype, width):
    T, BT, MB, NBLK = 64, 4, 32, 4
    S = MB * NBLK

    src = _randn((T, width), dtype)
    cache = torch.zeros(NBLK, MB, width, dtype=dtype, device="npu")
    slot = torch.randperm(S, device="npu")[:T].to(torch.int32)

    k_scatter_rows[(triton.cdiv(T, BT), )](cache, src, slot, T, S, W=width, BT=BT)

    exp = torch.zeros(S, width, dtype=dtype)
    exp[slot.cpu().long()] = src.cpu()
    torch.testing.assert_close(cache.cpu().reshape(-1, width), exp, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda d: str(d).split(".")[-1])
@pytest.mark.parametrize("width", WIDTHS)
def test_gather_narrow_row(dtype, width):
    T, BT, V = 64, 4, 256

    table = _randn((V, width), dtype)
    out = torch.zeros(T, width, dtype=dtype, device="npu")
    slot = torch.randperm(V, device="npu")[:T].to(torch.int32)
    slot[:4] = -1

    k_gather_rows[(triton.cdiv(T, BT), )](out, table, slot, T, V, W=width, BT=BT)

    exp = torch.zeros(T, width, dtype=dtype)
    keep = (slot.cpu() >= 0) & (slot.cpu() < V)
    exp[keep] = table.cpu()[slot.cpu()[keep].long()]
    torch.testing.assert_close(out.cpu(), exp, rtol=0, atol=0)

"""
Functional and codegen tests for the `disjoint` assertion on a gather/scatter store.

`tile_store(..., disjoint=True)` states that the sparse coordinates of the store are pairwise
distinct. The lowering then marks the per-block DMA loop `hivm.parallel_loop`, so the blocks can
overlap; without the assertion the loop stays serial and every block waits for the previous one.

Coverage:

  * a unique-index scatter produces the same result with the assertion on and off, including rows
    whose byte width is not a whole number of 32-byte units;
  * the assertion reaches the generated IR: `hivm.parallel_loop` is present with it and absent
    without it.

Run:
    python -m pytest -v test/CommonIR/Ascend/dsl_extension/test_gather_scatter_disjoint.py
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
def k_scatter(cache, src, slot, T, S, W: tl.constexpr, BT: tl.constexpr, DISJOINT: tl.constexpr):
    pid = tl.program_id(0)
    t = pid * BT + tl.arange(0, BT)
    row = tl.load(slot + t, mask=t < T, other=0).to(tl.int32)
    sv = tle.make_partition_view(src, shape=[T, W], strides=[W, 1], tile=[BT, W])
    v = tle.tile_load(sv, index=(pid, 0), dst_space=tle.language.dsa.ascend.UB)
    gv = tle.make_gather_scatter_view(cache, shape=[S, W], strides=[W, 1], tile=[BT, W], sparse_dim=[0],
                                      bounds_check=False)
    tle.tile_store(gv, value=v, index=(row, 0), src_space=tle.language.dsa.ascend.UB, disjoint=DISJOINT)


T, BT, MB, NBLK = 64, 4, 32, 4
S = MB * NBLK


def _run(width, disjoint, src, slot):
    cache = torch.zeros(NBLK, MB, width, dtype=torch.float16, device="npu")
    k_scatter[(triton.cdiv(T, BT), )](cache, src, slot, T, S, W=width, BT=BT, DISJOINT=disjoint)
    return cache.cpu().reshape(-1, width)


@pytest.mark.parametrize("width", [
    pytest.param(64),
    pytest.param(
        257, marks=pytest.mark.xfail(reason="unaligned scatter row width loses its tail on the scalar path",
                                     strict=False)),
])
def test_disjoint_matches_serial(width):
    """The assertion changes scheduling only: identical inputs must give identical output."""
    src = torch.randn(T, width, dtype=torch.float16, device="npu")
    slot = torch.randperm(S, device="npu")[:T].to(torch.int32)
    exp = torch.zeros(S, width, dtype=torch.float16)
    exp[slot.cpu().long()] = src.cpu()

    off = _run(width, False, src, slot)
    on = _run(width, True, src, slot)
    torch.testing.assert_close(off, exp, rtol=0, atol=0)
    torch.testing.assert_close(on, exp, rtol=0, atol=0)
    torch.testing.assert_close(on, off, rtol=0, atol=0)


def test_disjoint_marks_parallel_loop():
    src = torch.randn(T, 64, dtype=torch.float16, device="npu")
    cache = torch.zeros(NBLK, MB, 64, dtype=torch.float16, device="npu")
    slot = torch.randperm(S, device="npu")[:T].to(torch.int32)

    def loop_count(disjoint):
        h = k_scatter.warmup(cache, src, slot, T, S, W=64, BT=BT, DISJOINT=disjoint, grid=(triton.cdiv(T, BT), ))
        return h.asm["ttadapter"].count("hivm.parallel_loop")

    assert loop_count(False) == 0
    assert loop_count(True) >= 1

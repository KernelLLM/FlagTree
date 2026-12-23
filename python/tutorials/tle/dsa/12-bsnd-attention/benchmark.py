"""Reproduce the five 910C measurements in FlagGems-vllm PR #2077."""
import math
import statistics
from typing import Optional

import torch
import torch_npu

from attention import flash_attention_bsnd


def _build_causal_mask_2048(device: torch.device) -> torch.Tensor:
    return torch.triu(
        torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1
    )


def _run_fia_baseline(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: Optional[torch.Tensor],
    scale: float,
    causal: bool,
    causal_mask: Optional[torch.Tensor],
) -> torch.Tensor:
    _, _, hq, _ = q.shape
    _, _, hkv, _ = k.shape
    kwargs = dict(
        num_query_heads=hq,
        num_key_value_heads=hkv,
        input_layout="BSND",
        softmax_scale=scale,
        sparse_mode=3 if causal else 0,
    )
    if causal:
        kwargs["atten_mask"] = causal_mask
    if sink is not None:
        kwargs["learnable_sink"] = sink
    out, _ = torch_npu.npu_fused_infer_attention_score_v2(q, k, v, **kwargs)
    return out


def _bench_npu_ms(fn, warmup: int, rep: int) -> float:
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()

    times: list[float] = []
    for _ in range(rep):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def _compare_with_fia(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.float()
    r = ref.float()
    max_abs = (a - r).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(
        a.reshape(-1), r.reshape(-1), dim=0
    ).item()
    return cos, max_abs


def main():
    device = torch.device("npu")
    mask = _build_causal_mask_2048(device)
    scale = 1.0 / math.sqrt(128)
    print("seqlen causal fia_ms m1_ms speedup cosine max_abs")
    for length, causal in [(16384, False), (32768, False), (57619, False), (32768, True), (57619, True)]:
        torch.manual_seed(42)
        q, k, v = [torch.randn((1, length, 3, 128), device=device, dtype=torch.bfloat16) for _ in range(3)]
        sink = torch.randn((3,), device=device, dtype=torch.bfloat16)

        def fia():
            return _run_fia_baseline(q, k, v, sink, scale, causal, mask)

        def m1():
            return flash_attention_bsnd(q, k, v, sink, scale, causal)

        ref = fia()
        baseline = _bench_npu_ms(fia, 10, 30)
        out = m1()
        elapsed = _bench_npu_ms(m1, 10, 30)
        cosine, error = _compare_with_fia(out, ref)
        print(length, causal, baseline, elapsed, baseline / elapsed, cosine, error, flush=True)
        assert cosine > 0.9999 and error <= 0.015


if __name__ == "__main__":
    main()

"""Check packing, cross-core synchronization, causal alignment and log-sum-exp."""
import math

import torch
import torch_npu  # noqa: F401

from attention import flash_attention_bsnd


def check(sq, skv, heads, kv_heads, causal, use_sink):
    torch.manual_seed(42)

    def sample(length, count):
        # A padded head stride exercises the BSND packing kernel.
        return torch.randn((1, length, count + 1, 128), dtype=torch.bfloat16, device="npu")[:, :, :count]

    q, k, v = sample(sq, heads), sample(skv, kv_heads), sample(skv, kv_heads)
    sink = torch.randn(heads, device="npu") if use_sink else None
    out, lse = flash_attention_bsnd(q, k, v, sink, causal=causal, return_lse=True)
    q, k, v = [x.cpu().float().transpose(1, 2) for x in (q, k, v)]
    k = k.repeat_interleave(heads // kv_heads, dim=1)
    v = v.repeat_interleave(heads // kv_heads, dim=1)
    logits = q @ k.transpose(-1, -2) / math.sqrt(128)
    if causal:
        mask = torch.arange(skv)[None, :] > torch.arange(sq)[:, None] + skv - sq
        logits.masked_fill_(mask, -torch.inf)
    if use_sink:
        logits = torch.cat([logits, sink.cpu()[None, :, None, None].expand(1, heads, sq, 1)], dim=-1)
    weights = logits.softmax(-1)[..., :skv].nan_to_num()
    reference = (weights @ v).transpose(1, 2)
    result = out.cpu().float()
    error = (result - reference).abs().max().item()
    cosine = torch.nn.functional.cosine_similarity(result.flatten(), reference.flatten(), dim=0).item()
    assert error <= 0.015 and cosine > 0.9999, (error, cosine)
    torch.testing.assert_close(lse.cpu(), logits.logsumexp(-1), rtol=0, atol=0.005)
    print(sq, skv, causal, use_sink, error, cosine, flush=True)


if __name__ == "__main__":
    check(513, 513, 3, 3, False, True)
    check(257, 513, 4, 2, True, True)
    check(513, 513, 3, 3, True, False)
    check(129, 257, 4, 1, False, False)

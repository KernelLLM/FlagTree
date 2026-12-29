"""Exercise the public Triton JIT entry point and inspect its returned metadata."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def affine(x, y, n: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    value = tl.load(x + index, index < n, other=0)
    tl.store(y + index, 2 * value + 7, index < n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disk-cache", choices=("cold", "warm"))
    parser.add_argument("--missing-probe", action="store_true")
    args = parser.parse_args()
    mode = os.environ.get("FLAGTREE_LAYOUT_TUNING_PASS")
    assert mode in {"off", "layout-opt-v1"}, mode
    assert not args.missing_probe or mode == "layout-opt-v1"

    target = triton.runtime.driver.active.get_current_target()
    assert target.arch == "gfx936", target
    assert torch.cuda.device_count() == 1, "Select one HCU before starting this example"
    device = torch.device("cuda:0")
    length, block = 1009, 256
    grid = (triton.cdiv(length, block),)
    x_cpu = torch.arange(length, dtype=torch.int32) - 600
    expected = 2 * x_cpu + 7
    x = x_cpu.to(device)
    sentinel = torch.full_like(x_cpu, -9999)
    disk_hits = []

    def on_compile(*, cache_hit, **_):
        disk_hits.append(cache_hit)

    with ExitStack() as stack:
        stack.enter_context(patch.object(triton.knobs.compilation, "listener", on_compile))
        if args.missing_probe:
            from triton.backends.hcu.layout_opt import pipeline
            from triton.backends.hcu.layout_opt.backend import probe

            absent = Path(os.environ["TRITON_CACHE_DIR"]) / "intentionally-absent-probe"
            assert not absent.exists(), absent
            for module in (pipeline, probe):
                stack.enter_context(patch.object(module, "packaged_probe", return_value=absent))
        kernels, output_hashes = [], []
        for _ in range(2):
            y = sentinel.to(device)
            kernel = affine[grid](x, y, length, block, num_warps=4)
            torch.cuda.synchronize(device)
            result = y.cpu()
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            kernels.append(kernel)
            output_hashes.append(sha256(result.numpy().tobytes()).hexdigest())

    kernel = kernels[0]
    assert len(disk_hits) == 1 and kernel is kernels[1], disk_hits
    if args.disk_cache:
        assert disk_hits == [args.disk_cache == "warm"], disk_hits
    metadata = kernel.metadata
    report = getattr(metadata, "layout_analytic_search", None)
    context = getattr(metadata, "layout_execution_context", "")
    decision = {}
    if report is not None:
        keys = ("layout_opt_release", "layout_opt_policy", "deployment_action", "fallback_reason",
                "selected_num_warps", "selected_trial", "deployed_num_warps", "unified_profiles")
        decision.update((key, report[key]) for key in keys if key in report)
        trace = report.get("unified_decision_trace") or {}
        if trace:
            decision["candidate_dispositions"] = trace.get("counts")
            decision["target_timings_used"] = trace.get("target_timings_used")
        generation = report.get("wave_generation") or {}
        if generation:
            decision["generation_keys"] = sorted(generation)
    receipt = {
        "pass": mode,
        "fault_injection": args.missing_probe,
        "status": "passed",
        "target": {"backend": target.backend, "arch": target.arch, "warp_size": target.warp_size},
        "physical_card": os.getenv("HIP_VISIBLE_DEVICES"),
        "torch_hip": torch.version.hip,
        "triton_version": triton.__version__,
        "triton_file": triton.__file__,
        "elements": length,
        "block": block,
        "grid": grid,
        "dtype": str(expected.dtype),
        "expected_sha256": sha256(expected.numpy().tobytes()).hexdigest(),
        "output_sha256": output_hashes,
        "second_launch_reused_kernel_object": True,
        "disk_cache_hit_first_launch": disk_hits[0],
        "kernel": {
            "name": metadata.name,
            "cache_hash": kernel.hash,
            "hsaco_sha256": sha256(kernel.asm["hsaco"]).hexdigest(),
            "num_warps": metadata.num_warps,
            "shared_bytes": metadata.shared,
            "layout_execution_context": json.loads(context) if context else None,
            "layout_analytic_search": decision if report is not None else None,
        },
    }
    print(json.dumps(receipt, indent=2, sort_keys=True))
    if mode == "off":
        assert report is None and not context, decision
    else:
        assert context, "expected the real JIT launch context in compiled metadata"
        assert decision.get("layout_opt_release") == mode, decision
        assert decision.get("deployment_action") in {"analytic-layout", "compiler-default"}, decision
        if args.missing_probe:
            assert decision.get("fallback_reason") == "layout-probe-unavailable", decision
            assert decision["deployment_action"] == "compiler-default", decision
        else:
            assert decision.get("fallback_reason") != "layout-probe-unavailable", decision


if __name__ == "__main__":
    main()

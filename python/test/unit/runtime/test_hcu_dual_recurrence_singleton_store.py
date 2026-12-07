"""Coverage for the score-local singleton Buffer store projection."""

import pytest


pricing = pytest.importorskip("triton.backends.hcu.layout_dual_recurrence_price")


def example(extent=1, ctas=1, lanes=64, uniform=True, size_per_thread=2):
    condition = (f"arith.constant dense<true> : tensor<{extent}xi1, #blocked>"
                 if uniform else f"tt.splat %flag : i1 -> tensor<{extent}xi1, #blocked>")
    return f"""#blocked = #ttg.blocked<{{sizePerThread = [{size_per_thread}], threadsPerWarp = [{lanes}], warpsPerCTA = [4], order = [0]}}>
module attributes {{"ttg.num-ctas" = {ctas} : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = {lanes} : i32}} {{
  tt.func public @test(%labels: !tt.ptr<i64>, %output: !tt.ptr<f32>, %flag: i1) {{
    %offset = arith.constant dense<0> : tensor<{extent}xi32, #blocked>
    %mask = {condition}
    %read = hcug.buffer_load %labels[%offset], %mask : tensor<{extent}xi64, #blocked>
    %value = arith.sitofp %read : tensor<{extent}xi64, #blocked> to tensor<{extent}xf32, #blocked>
    hcug.buffer_store %value, %output[%offset], %mask : tensor<{extent}xf32, #blocked>
    tt.return
  }}
}}
"""


def test_projection_is_store_local():
    original = example()
    updated, changes = pricing.normalize_singleton_buffer_stores(original)
    one, = changes
    assert (one["unique_register"],one["unique_lane"],one["unique_wave"],one["packets"]) == (0,0,0,1)
    assert one["pointer_ssa"] == "%output"
    for line in original.splitlines()[:-3]:
        if not line.startswith("    hcug.buffer_store"):
            assert line in updated
    assert updated.count("ttg.convert_layout") == 3
    assert updated.count("hcug.buffer_store") == 1


@pytest.mark.parametrize("settings",[
    {"extent":2},
    {"ctas":2},
    {"lanes":32},
    {"uniform":False},
    {"size_per_thread":1},
])
def test_unsupported_or_already_scalar_stores_are_unchanged(settings):
    original = example(**settings)
    assert pricing.normalize_singleton_buffer_stores(original) == (original,[])

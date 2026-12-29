"""Native scheduler contract for opt-in global Buffer linear pricing."""

import json
from collections import defaultdict
from copy import deepcopy

import pytest


MODE = "missing-geometry-v1"
WORKLOAD_MODE = "workload-v1"


@pytest.fixture(scope="module")
def native():
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    profile = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    assert "global_buffer_linear_pricing" not in profile
    return hcu, ir, context, STAGE, profile


def regular_endpoint(residents, issue, completion):
    return dict(direction="store", lane_bytes=4, packets=1, waves_per_cta=1,
                active_ctas_per_cu=residents, lane_pattern="full", packet_order="wave-major",
                issue_ns=issue, completion_ns=completion)


def masked_endpoint(residents, active_waves, active_completion, masked_completion):
    return dict(direction="store", lane_bytes=4, packets=1, waves_per_cta=4,
                active_ctas_per_cu=residents,
                offsets=[slot * 4 if slot < 64 * active_waves else -1 for slot in range(256)],
                wave_endpoints=[
                    dict(issue_ns=completion / 10, completion_ns=completion)
                    for completion in [active_completion] * active_waves + [masked_completion] * (4 - active_waves)
                ])


@pytest.fixture
def run_native(native, tmp_path):
    hcu, ir, context, stage, nominal = native

    def run(regular, static=(), mode=None, allow_assumptions=True, waves=1, stride=1, dynamic=False,
            inventory=False, unknown_mask=False):
        elements = 64 * waves
        data = f"tensor<{elements}xf32, #blocked>"
        offsets = f"tensor<{elements}xi32, #blocked>"
        predicate = f"tensor<{elements}xi1, #blocked>"
        address = "%offset"
        setup = ""
        if stride != 1:
            setup = f"""%step = arith.constant dense<{stride}> : {offsets}
    %wide = arith.muli %offset, %step : {offsets}
    """
            address = "%wide"
        mask = f"%active = arith.constant dense<true> : {predicate}"
        if waves == 4:
            if dynamic:
                setup += f"""%pid = tt.get_program_id x : i32
    %two = arith.constant 2 : i32
    %sixtyfour = arith.constant 64 : i32
    %baseline = arith.constant 128 : i32
    %parity = arith.remsi %pid, %two : i32
    %delta = arith.muli %parity, %sixtyfour : i32
    %bound = arith.addi %baseline, %delta : i32
    %limit = tt.splat %bound : i32 -> {offsets}
    """
            else:
                setup += f"""%limit = arith.constant dense<128> : {offsets}
    """
            mask = f"%active = arith.cmpi slt, %offset, %limit : {offsets}"
        extra_argument = ""
        if unknown_mask:
            extra_argument = ", %flag: f32"
            setup += f"""%zero = arith.constant 0.0 : f32
    %runtime = arith.cmpf ogt, %flag, %zero : f32
    """
            mask = f"%active = tt.splat %runtime : i1 -> {predicate}"
        source = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @store(%out: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}{extra_argument}) {{
    %offset = tt.make_range {{end = {elements} : i32, start = 0 : i32}} : {offsets}
    {setup}%value = arith.constant dense<1.0> : {data}
    {mask}
    hcug.buffer_store %value, %out[{address}], %active : {data}
    tt.return
  }}
}}
"""
        module_path = tmp_path / "store.ttgir"
        module_path.write_text(source, encoding="utf-8")
        module = ir.parse_mlir_module(str(module_path), context)
        arguments = [dict(index=0, kind="pointer", path=[0],
                          tensor=dict(element_bytes=4, shape=[elements * stride], strides=[1]))]
        if unknown_mask:
            arguments.append(dict(index=1, kind="other", path=[1]))
        binding = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                                  grid=[160, 1, 1], launch_arity=3, arguments=arguments))
        profile = deepcopy(nominal)
        profile["buffer_concurrency"] = dict(source="synthetic-linear-pricing-test", cases=list(regular))
        if static:
            profile["buffer_concurrency"]["static_packet_cases"] = list(static)
        if mode is not None:
            profile["global_buffer_linear_pricing"] = mode
        return json.loads(hcu.score_early_layout(module, binding, stage, json.dumps(profile),
                                               [160, 1, 1], allow_assumptions, include_trace=not inventory,
                                               collect_price_keys=inventory))

    return run


def store_prices(result):
    assert result["score_available"], result.get("failure")
    by_cta = defaultdict(list)
    for task in result["service_graph"]["tasks"]:
        if not task["label"].endswith(":hcug.buffer_store"):
            continue
        cta, wave = task["label"].split(":")[:2]
        issue, = [service["duration_ns"] for service in task["services"]
                  if service["resource"].endswith(":memory_issue")]
        by_cta[int(cta[3:])].append((int(wave[1:]), issue, task["latency_ns"]))
        # The Fitted issue/completion price uses the original device-demand
        # resource as well; it does not insert an extra bandwidth charge.
        assert len([s for s in task["services"] if s["resource"] == "global_device"]) <= 1
    assert len(by_cta) == 160
    return {cta: sorted(prices) for cta, prices in by_cta.items()}


REGULAR_LOW = regular_endpoint(1, 10, 100)
REGULAR_EXACT = regular_endpoint(2, 16, 160)
REGULAR_HIGH = regular_endpoint(3, 30, 300)
MIXED_LOW = masked_endpoint(1, 2, 100, 40)
MIXED_HIGH = masked_endpoint(3, 2, 300, 80)
MIXED_SECOND_LOW = masked_endpoint(1, 3, 150, 50)
MIXED_SECOND_HIGH = masked_endpoint(3, 3, 350, 90)


@pytest.mark.parametrize("mode,include_exact,stride,allow,failure,expected", [
    (None, True, 1, True, None, (16, 160)),
    (MODE, True, 1, True, None, (16, 160)),
    (WORKLOAD_MODE, True, 1, True, None, (16, 160)),
    (None, False, 1, True, "missing buffer concurrency endpoint", None),
    (MODE, False, 1, True, None, (20, 200)),
    (WORKLOAD_MODE, False, 1, True, None, (20, 200)),
    (WORKLOAD_MODE, False, 1, False, "assumptions require explicit", None),
    (MODE, False, 2, True, "missing buffer concurrency endpoint", None),
    ("invalid", False, 1, True, "linear buffer pricing requires", None),
    (MODE, False, 1, False, "assumptions require explicit", None),
])
def test_regular_linear_native(run_native, mode, include_exact, stride, allow, failure, expected):
    endpoints = [REGULAR_LOW, REGULAR_HIGH]
    if include_exact:
        endpoints.append(REGULAR_EXACT)
    result = run_native(endpoints, mode=mode, stride=stride, allow_assumptions=allow)
    model = result.get("global_buffer_linear_pricing")
    if failure:
        assert not result["score_available"]
        assert failure in result["failure"]
        assert not model or model["wave_batches"] == 0
        return
    prices = store_prices(result)
    assert all(waves == [(0, *expected)] for waves in prices.values())
    if mode is None:
        assert model is None
    elif include_exact:
        assert model["wave_batches"] == 0
        assert result["buffer_concurrency"]["batches"][0]["wave_batches"] == 160
    else:
        assert model["wave_batches"] == 160
        assert model["batches"][0]["method"] == "resident-ctas"
        assert model["batches"][0]["geometry"] == "regular"
    if mode == WORKLOAD_MODE:
        assert model["mode"] == WORKLOAD_MODE
        assert model["strict_wave_batches"] == (0 if include_exact else 160)
        assert model["workload_wave_batches"] == 0
        if not include_exact:
            assert model["batches"][0]["pricing_level"] == "strict"
            assert model["batches"][0]["wave"] == 0


@pytest.mark.parametrize("mode,exact,dynamic,second_geometry,expected", [
    (MODE, True, False, False, "exact"),
    (WORKLOAD_MODE, True, False, False, "exact"),
    (None, False, False, False, "failure"),
    (MODE, False, False, False, "masked"),
    (MODE, False, True, True, "dynamic"),
    (WORKLOAD_MODE, False, True, True, "dynamic"),
    (MODE, False, True, False, "partial_failure"),
])
def test_mixed_static_linear_native(run_native, mode, exact, dynamic, second_geometry, expected):
    static = [MIXED_LOW, MIXED_HIGH]
    if exact:
        static.append(masked_endpoint(2, 2, 160, 60))
    if second_geometry:
        static.extend([MIXED_SECOND_LOW, MIXED_SECOND_HIGH])
    # The resident table is mandatory. This unrelated 1-wave row cannot price
    # the 4-wave mixed plan and therefore cannot hide a missing static endpoint.
    result = run_native([REGULAR_LOW], static, mode, waves=4, dynamic=dynamic)
    model = result.get("global_buffer_linear_pricing")
    if expected in ("failure", "partial_failure"):
        assert not result["score_available"]
        assert "missing buffer concurrency endpoint" in result["failure"]
        if expected == "partial_failure":
            # The first CTA is covered, while its peer has a different proved
            # active packet plan and is missing the second pair of anchors.
            assert model["partial_schedule"] and model["wave_batches"] == 4
        else:
            assert model is None
        return
    prices = store_prices(result)
    if exact:
        assert model["wave_batches"] == 0
        if mode == WORKLOAD_MODE:
            assert model["strict_wave_batches"] == model["workload_wave_batches"] == 0
        assert all(waves == [(0, 16, 160), (1, 16, 160), (2, 6, 60), (3, 6, 60)]
                   for waves in prices.values())
        return
    assert model["wave_batches"] == 640 and model["batches"][0]["geometry"] == "explicit-packet-offsets"
    if mode == WORKLOAD_MODE:
        assert model["strict_wave_batches"] == 640 and model["workload_wave_batches"] == 0
        assert sorted((row["wave"], row["wave_batches"], row["pricing_level"]) for row in model["batches"]) == [
            (wave, 160, "strict") for wave in range(4)
        ]
    for cta, waves in prices.items():
        if dynamic and cta % 2:
            assert waves == [(0, 25, 250), (1, 25, 250), (2, 25, 250), (3, 7, 70)]
        else:
            assert waves == [(0, 20, 200), (1, 20, 200), (2, 6, 60), (3, 6, 60)]


def custom_masked_endpoint(active_lanes, completions):
    return dict(direction="store", lane_bytes=4, packets=1, waves_per_cta=4,
                active_ctas_per_cu=2,
                offsets=[(64 * wave + lane) * 4 if lane < count else -1
                         for wave, count in enumerate(active_lanes) for lane in range(64)],
                wave_endpoints=[dict(issue_ns=completion / 10, completion_ns=completion)
                                for completion in completions])


def test_regular_workload_fallback_native(run_native):
    endpoints = [REGULAR_LOW, REGULAR_HIGH]
    # The stride changes from 4 to 8 B. The strict geometry model has no
    # matching endpoint even though the direction, width, W and P are known.
    strict = run_native(endpoints, mode=MODE, stride=2)
    assert not strict["score_available"]
    assert strict["global_buffer_linear_pricing"]["wave_batches"] == 0
    result = run_native(endpoints, mode=WORKLOAD_MODE, stride=2)
    assert all(waves == [(0, 20, 200)] for waves in store_prices(result).values())
    model = result["global_buffer_linear_pricing"]
    assert model["strict_wave_batches"] == 0
    assert model["workload_wave_batches"] == model["wave_batches"] == 160
    assert model["batches"][0]["method"] == "workload-linear-bounded"
    assert model["batches"][0]["pricing_level"] == "workload"
    assert "global-buffer-linear-pricing-unvalidated" in result["deployment_ineligible_reasons"]


def test_mixed_workload_fallback_per_wave(run_native):
    # At C=2, every physical wave has calibration for the target's active or
    # inactive state. The strictly supported interpolation brackets wave 0
    # (active) and wave 3 (inactive) only. Waves 1 and 2 must use workload-v1.
    anchors = [custom_masked_endpoint([64, 32, 0, 0], [100, 80, 40, 40]),
               custom_masked_endpoint([64, 32, 64, 0], [300, 120, 400, 80])]
    strict = run_native([REGULAR_LOW], anchors, MODE, waves=4)
    assert not strict["score_available"]
    assert strict["global_buffer_linear_pricing"]["wave_batches"] == 0
    result = run_native([REGULAR_LOW], anchors, WORKLOAD_MODE, waves=4)
    model = result["global_buffer_linear_pricing"]
    assert model["wave_batches"] == 640
    assert model["strict_wave_batches"] == model["workload_wave_batches"] == 320
    levels = {row["wave"]: (row["pricing_level"], row["wave_batches"]) for row in model["batches"]}
    assert levels == {0: ("strict", 160), 1: ("workload", 160), 2: ("workload", 160), 3: ("strict", 160)}
    for waves in store_prices(result).values():
        assert waves[0] == (0, 20, 200)
        assert waves[3] == (3, 6, 60)
        assert len(waves) == 4
        for _, issue, completion in waves:
            assert completion >= issue >= 0 and completion > 0

    inventory = run_native([REGULAR_LOW], anchors, WORKLOAD_MODE, waves=4, inventory=True)["price_key_inventory"]
    quotes = [lookup["keys"][0] for lookup in inventory["lookups"]
              if lookup["table"] == "global_buffer_linear_pricing"]
    assert len(quotes) == 4
    assert all(len(quote["packet_offsets_sha256"]) == 64 for quote in quotes)
    assert {quote["wave"]: quote["pricing_level"] for quote in quotes} == {
        0: "strict", 1: "workload", 2: "workload", 3: "strict"
    }


def test_workload_requires_matching_scope(run_native):
    endpoint = dict(REGULAR_LOW, lane_bytes=8)
    result = run_native([endpoint], mode=WORKLOAD_MODE)
    assert not result["score_available"]
    assert "missing buffer concurrency endpoint" in result["failure"]
    assert result["global_buffer_linear_pricing"]["wave_batches"] == 0


def test_workload_requires_inactive_endpoint(run_native):
    # The target's last two waves issue physically but have no active lanes.
    # No anchor here supplies an inactive endpoint for them.
    anchors = [custom_masked_endpoint([63, 63, 63, 63], [100, 100, 100, 100])]
    result = run_native([REGULAR_LOW], anchors, WORKLOAD_MODE, waves=4)
    assert not result["score_available"]
    assert "missing buffer concurrency endpoint" in result["failure"]
    assert result["global_buffer_linear_pricing"]["wave_batches"] == 0

def test_workload_requires_proved_mask(run_native):
    result = run_native([REGULAR_LOW, REGULAR_EXACT, REGULAR_HIGH], mode=WORKLOAD_MODE, unknown_mask=True)
    assert not result["score_available"]
    assert "memory access" in result["failure"] or "proved lane predicate" in result["failure"]
    assert result["global_buffer_linear_pricing"]["wave_batches"] == 0

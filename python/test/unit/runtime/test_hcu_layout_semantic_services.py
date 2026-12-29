"""CPU-only contract tests for native opt-in local semantic pricing."""

import copy
import hashlib
import json
import pytest

MODE = "gfx936-wave64-v1"
SUB = "arith.subi|scalar:i64,scalar:i64->scalar:i64"
ADD = "arith.addi|scalar:i64,scalar:i64->scalar:i64"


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
    assert "semantic_local_pricing" not in profile
    return hcu, ir, context, STAGE, profile


def scalar_arguments(types):
    return [
        dict(index=i, path=[i], kind="integer", value=(7 + i if kind != "i1" else i), bits=int(kind[1:]), unsigned=(kind == "i1"))
        if kind.startswith("i")
        else dict(index=i, path=[i], kind="other")
        for i, kind in enumerate(types)
    ]


def scalar_sub():
    return "%answer = arith.subi %a0, %a1 : i64", ("i64", "i64")


def tensor_program(operation, waves):
    n = waves * 64
    i32 = f"tensor<{n}xi32, #blocked>"
    i64 = f"tensor<{n}xi64, #blocked>"
    i1 = f"tensor<{n}xi1, #blocked>"
    f32 = f"tensor<{n}xf32, #blocked>"
    f16 = f"tensor<{n}xf16, #blocked>"
    start = f"%r = tt.make_range {{start = 0 : i32, end = {n} : i32}} : {i32}\n"
    if operation in ("subi", "select"):
        start += f"%a = arith.extsi %r : {i32} to {i64}\n"
        start += f"%b = arith.constant dense<7> : {i64}\n"
        if operation == "subi":
            return start + f"%answer = arith.subi %a, %b : {i64}", ()
        start += f"%c = arith.constant dense<16> : {i32}\n"
        start += f"%mask = arith.cmpi slt, %r, %c : {i32}\n"
        return start + f"%answer = arith.select %mask, %a, %b : {i1}, {i64}", ()
    start += f"%v = arith.sitofp %r : {i32} to {f32}\n"
    if operation == "rsqrt":
        return start + f"%answer = math.rsqrt %v : {f32}", ()
    if operation == "truncf":
        return start + f"%answer = arith.truncf %v : {f32} to {f16}", ()
    assert operation == "fptoui"
    return start + f"%answer = arith.fptoui %v : {f32} to {i32}", ()


@pytest.fixture
def run(native, tmp_path):
    hcu, ir, context, stage, nominal = native

    def call(body, types=(), *, mode=None, waves=1, edit=None, inventory=False,
             assumptions=True):
        args = ", ".join(f"%a{i}: {kind}" for i, kind in enumerate(types))
        source = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64],
                          warpsPerCTA = [{waves}], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @kernel({args}) {{
    {body}
    tt.return
  }}
}}
"""
        path = tmp_path / "semantic.ttgir"
        path.write_text(source, encoding="utf-8")
        profile = copy.deepcopy(nominal)
        # These graphs intentionally have no store. Exercise the all-owner
        # production policy so the test checks the actual compute demand.
        profile["store_consumer_waves"] = False
        if mode is not None:
            profile["semantic_local_pricing"] = mode
        if edit is not None:
            edit(profile)
        payload = json.dumps(profile, separators=(",", ":"))
        binding = json.dumps(dict(schema="hcu-layout-execution-context-v1",
                                  origin="jit.bound_args+grid", grid=[1, 1, 1],
                                  launch_arity=3, arguments=scalar_arguments(types)))
        report = json.loads(hcu.score_early_layout(
            ir.parse_mlir_module(str(path), context), binding, stage, payload,
            [1, 1, 1], assumptions, include_trace=not inventory,
            collect_price_keys=inventory, price_binding_budget=128 if inventory else 0))
        if report.get("score_available"):
            assert report["profile_payload_sha256"] == hashlib.sha256(payload.encode()).hexdigest()
        return report, profile

    return call


def quote(report):
    assert report["score_available"], report.get("failure")
    group = report["semantic_local_pricing"]
    assert group["schema"] == MODE
    assert group["evidence"] == "assumption"
    assert not group["deployment_eligible"]
    assert not group["target_candidate_timings_used"]
    assert "semantic-local-pricing-unvalidated" in report["deployment_ineligible_reasons"]
    row, = group["quotes"]
    return row


def tasks(report, op):
    return [task for task in report["service_graph"]["tasks"]
            if task["label"].endswith(":" + op)]


def test_default_off_exact_priority_and_ordinary_task(run):
    body, types = scalar_sub()
    report, _ = run(body, types)
    assert not report["score_available"]
    assert report["failure"] == "missing typed semantic service: " + SUB
    assert "semantic_local_pricing" not in report

    report, profile = run(body, types, mode=MODE)
    row = quote(report)
    anchor = profile["semantic_services"][ADD]
    assert row["key"] == SUB and row["anchor_keys"] == [ADD]
    assert row["anchor_status"] == ["measured"]
    assert row["anchor_sources"] == [anchor["source"]]
    assert row["scope"] == "cu" and row["unit"] == "wave_group"
    assert row["latency_ns"] == pytest.approx(anchor["latency_ns"])
    assert row["interval_ns"] == pytest.approx(64 / anchor["rate_elements_per_ns_cu"])
    task, = tasks(report, "arith.subi")
    request, = task["services"]
    assert request["resource"].endswith(":scalar_alu")
    assert request["duration_ns"] == pytest.approx(row["interval_ns"])
    assert task["latency_ns"] == pytest.approx(row["latency_ns"])

    def exact(profile):
        profile["semantic_services"][SUB] = dict(latency_ns=3., rate_elements_per_ns_cu=8.,
                                                   pipeline="scalar_alu", status="measured",
                                                   source="synthetic exact test")
    old, _ = run(body, types, edit=exact)
    enabled, _ = run(body, types, edit=exact, mode=MODE)
    assert old["score_available"] and enabled["score_available"]
    assert "semantic_local_pricing" not in enabled
    assert enabled["service_graph"] == old["service_graph"]
    assert enabled["schedule"] == old["schedule"]


@pytest.mark.parametrize("operation,key,expected_factors", [
    ("subi", "arith.subi|tensor:i64,tensor:i64->tensor:i64", (2, 2)),
    ("select", "arith.select|tensor:i1,tensor:i64,tensor:i64->tensor:i64", (1, 2)),
    ("rsqrt", "math.rsqrt|tensor:f32->tensor:f32", (1, 1)),
    ("truncf", "arith.truncf|tensor:f32->tensor:f16", (1, 1)),
    ("fptoui", "arith.fptoui|tensor:f32->tensor:i32", (1, 1)),
])
def test_tensor_service_scope_and_factors(run, operation, key, expected_factors):
    waves = 2
    body, types = tensor_program(operation, waves)
    report, profile = run(body, types, mode=MODE, waves=waves)
    row = quote(report)
    assert (row["latency_factor"], row["issue_factor"]) == expected_factors
    assert row["key"] == key and row["waves_per_cta"] == waves
    anchor = profile["semantic_services"][row["anchor_keys"][0]]
    part = profile["compute_partitioning"]
    count = part["count"] if row["pipeline"] in part["pipelines"] else 1
    latency_factor, issue_factor = expected_factors
    rate = anchor["rate_elements_per_ns_cu"] / issue_factor
    interval = 64 * count / rate
    latency = anchor["latency_ns"] * latency_factor
    if row["independent_words"]:
        latency += interval * (issue_factor - 1) / issue_factor
    assert row["rate_elements_per_ns_cu"] == pytest.approx(rate)
    assert row["interval_ns"] == pytest.approx(interval)
    assert row["latency_ns"] == pytest.approx(latency)
    assert row["scope"] == ("partition" if count != 1 else "cu")
    selected = tasks(report, key.split("|")[0])
    assert len(selected) == waves
    for task in selected:
        request, = task["services"]
        assert request["resource"].endswith(":" + row["pipeline"])
        assert request["duration_ns"] == pytest.approx(interval)
        assert task["latency_ns"] == pytest.approx(latency)


def test_scalar_compare_mask_and_wave_price(run):
    body = """
%p = arith.cmpi ne, %a0, %a1 : i32
%q = arith.cmpi sgt, %a1, %a0 : i32
%answer = arith.andi %p, %q : i1
"""
    report, profile = run(body, ("i32", "i32"), mode=MODE, waves=4)
    row = quote(report)
    assert row["key"] == "arith.andi|scalar:i1,scalar:i1->scalar:i1"
    assert row["anchor_keys"][0].endswith("|waves=4")
    assert row["latency_ns"] == profile["semantic_services"][row["anchor_keys"][0]]["latency_ns"]


@pytest.mark.parametrize("body,types,key", [
    ("%answer = math.fma %a0, %a1, %a2 : f32", ("f32", "f32", "f32"),
     "math.fma|scalar:f32,scalar:f32,scalar:f32->scalar:f32"),
    ("%narrow = arith.truncf %a0 : f32 to bf16\n%answer = arith.extf %narrow : bf16 to f32",
     ("f32",), "arith.extf|scalar:bf16->scalar:f32"),
])
def test_scalar_vector_arithmetic(run, body, types, key):
    report, _ = run(body, types, mode=MODE)
    row = quote(report)
    assert row["key"] == key
    assert row["pipeline"] == "valu"


def test_native_instance_binding_owns_one_quote(run):
    report, _ = run(*scalar_sub(), mode=MODE, inventory=True)
    inventory = report["price_key_inventory"]
    assert inventory["complete"] and not inventory["instances_truncated"]
    lookups = inventory["lookups"]
    selected, = [lookup for lookup in lookups if lookup["table"] == "semantic_local_pricing"]
    assert selected["keys"] == [SUB] and selected["missing"] is False
    assert selected["witness"]["local_price"]["key"] == SUB
    index = lookups.index(selected)
    node, = [node for node in inventory["instances"] if node["semantic"] == "arith.subi"]
    assert node["lookups"] == [index]
    assert not node["proofs"] and not node.get("view") and "joint_with" not in node
    assert all(i < node["index"] for i in node["dependencies"])


@pytest.mark.parametrize("mode,assumptions", [(True, True), ("future", True), (MODE, False)])
def test_profile_feature_validation(run, mode, assumptions):
    report, _ = run(*scalar_sub(), mode=mode, assumptions=assumptions)
    assert not report["score_available"]
    assert ("semantic local pricing requires" in report["failure"] if assumptions
            else "assumptions require explicit" in report["failure"])


@pytest.mark.parametrize("change", [
    lambda prices: prices.pop(ADD),
    lambda prices: prices[ADD].update(pipeline="valu"),
    lambda prices: prices[ADD].update(status="assumption"),
    lambda prices: prices[ADD].update(latency_ns=0.),
])
def test_bad_or_unusable_anchor_preserves_missing_service(run, change):
    report, _ = run(*scalar_sub(), mode=MODE, edit=lambda p: change(p["semantic_services"]))
    assert not report["score_available"]
    assert report["failure"] == "missing typed semantic service: " + SUB
    assert "semantic_local_pricing" not in report


def test_unproved_predicate_and_unsupported_width_remain_missing(run):
    report, _ = run("%answer = arith.andi %a0, %a1 : i1", ("i1", "i1"), mode=MODE)
    assert not report["score_available"]
    assert "missing typed semantic service" in report["failure"]
    report, _ = run(*scalar_sub(), mode=MODE, waves=16)
    assert not report["score_available"]
    assert "semantic_local_pricing" not in report

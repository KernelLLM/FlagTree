"""Exact scalar literal-true mask lowering compatibility on gfx936."""

import json
import pytest

from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile


@pytest.fixture
def score(tmp_path):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)
    nominal = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    nominal["layout_opt_policy"] = "unified-v1"
    nominal["store_consumer_waves"] = False
    widths = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "f32": 4, "bf16": 2}

    def run(type_, *, store=False, mask="none", alignment=16, allocation=True,
            offset=False, read_derived=False, value_nonzero=False, attributes="",
            extra_failure=False, scalar_memory=True, unified=True):
        bytes_ = widths[type_]
        element = "1.0" if value_nonzero else "0.0"
        if type_.startswith("i"):
            element = "1" if value_nonzero else "0"
        args = [f"%ptr: !tt.ptr<{type_}> {{tt.divisibility = {alignment} : i32}}"]
        tensor = {"shape": [1], "strides": [1], "element_bytes": bytes_}
        if allocation:
            tensor["base_allocation_bytes"] = bytes_
        bindings = [dict(kind="pointer", index=0, path=[0], tensor=tensor)]
        # Define the same constants even in the unmasked spelling.
        lines = [f"%fill = arith.constant {element} : {type_}",
                 f"%literal = arith.constant {'false' if mask == 'false' else 'true'}"]
        predicate = "%literal"
        if mask == "runtime":
            index = len(args)
            args.append("%runtime: i32")
            bindings.append(dict(kind="integer", index=index, path=[index],
                                 bits=32, unsigned=False, value=1))
            lines.extend(["%zero = arith.constant 0 : i32",
                          "%condition = arith.cmpi ne, %runtime, %zero : i32"])
            predicate = "%condition"
        pointer = "%ptr"
        if offset:
            lines.append("%offset = arith.constant 1 : i32")
            lines.append(f"%shifted = tt.addptr %ptr, %offset : !tt.ptr<{type_}>, i32")
            pointer = "%shifted"
        if read_derived:
            index = len(args)
            args.append("%index: !tt.ptr<i32> {tt.divisibility = 16 : i32}")
            bindings.append(dict(kind="pointer", index=index, path=[index], tensor=dict(
                shape=[1], strides=[1], element_bytes=4, base_allocation_bytes=4)))
            lines.extend(["%loaded_index = tt.load %index : !tt.ptr<i32>",
                          f"%derived = tt.addptr %ptr, %loaded_index : !tt.ptr<{type_}>, i32"])
            pointer = "%derived"
        if store:
            operands = f"{pointer}, %fill"
            if mask != "none":
                operands += f", {predicate}"
            lines.append(f"tt.store {operands} {attributes} : !tt.ptr<{type_}>")
        else:
            operands = pointer
            if mask != "none":
                operands += f", {predicate}, %fill"
            lines.append(f"%loaded = tt.load {operands} {attributes} : !tt.ptr<{type_}>")
        if extra_failure:
            index = len(args)
            args.append("%unknown: !tt.ptr<f32> {tt.divisibility = 16 : i32}")
            bindings.append(dict(kind="pointer", index=index, path=[index], tensor=dict(
                shape=[1], strides=[1], element_bytes=4, base_allocation_bytes=4)))
            lines.extend(["%zero_f32 = arith.constant 0.0 : f32",
                          "%inactive = arith.constant false",
                          "tt.store %unknown, %zero_f32, %inactive : !tt.ptr<f32>"])
        body = "\n".join(lines)
        text = f"""module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
          ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
          tt.func public @test({", ".join(args)}) {{
            {body}
            tt.return
          }}
        }}"""
        path = tmp_path / "scalar.ttgir"
        path.write_text(text)
        module = ir.parse_mlir_module(str(path), ctx)
        module.context = ctx
        assert module.verify()
        context = json.dumps(dict(schema="hcu-layout-execution-context-v1",
                                  origin="jit.bound_args+grid", grid=[1, 1, 1],
                                  launch_arity=3, arguments=bindings),
                             separators=(",", ":"))
        profile = dict(nominal)
        if not scalar_memory:
            profile.pop("scalar_memory")
        if not unified:
            profile.pop("layout_opt_policy")
        return json.loads(hcu.score_early_layout(
            module, context, STAGE, json.dumps(profile, separators=(",", ":")),
            [1, 1, 1], True, include_trace=False))
    return run


@pytest.mark.parametrize("store,type_", [(False, "i64"), (False, "f32"),
                                          (True, "f32"), (True, "bf16"), (True, "i32")])
def test_literal_true_reuses_same_unmasked_service(score, store, type_):
    base = score(type_, store=store)
    literal = score(type_, store=store, mask="true")
    assert base["score_available"], base.get("failure")
    assert literal["score_available"], literal.get("failure")
    signature = ("store_" if store else "load_") + type_
    assert base["scalar_memory"]["active_wave_requests"] == {signature: 1}
    assert literal["scalar_memory"]["active_wave_requests"] == {signature: 1}
    assert literal["predicted_kernel_time_ns"] == base["predicted_kernel_time_ns"]


@pytest.mark.parametrize("type_", ["i32", "bf16"])
def test_old_masked_price_identity_retained(score, type_):
    result = score(type_, mask="true")
    assert result["score_available"], result.get("failure")
    assert result["scalar_memory"]["active_wave_requests"] == {"load_" + type_ + "_masked": 1}


@pytest.mark.parametrize("kwargs", [
    dict(type_="i64", mask="runtime"),
    dict(type_="i64", mask="false"),
    dict(type_="f32", store=True, mask="runtime"),
    dict(type_="f32", store=True, mask="false"),
    dict(type_="i64", mask="true", value_nonzero=True),
    dict(type_="f32", mask="true", value_nonzero=True),
    dict(type_="i16", mask="true"),
    dict(type_="i64", store=True, mask="true"),
    dict(type_="i64", mask="true", attributes="{isVolatile = true}"),
    dict(type_="i64", mask="true", attributes="{cache = 3 : i32}"),
    dict(type_="i64", mask="true", attributes="{evict = 2 : i32}"),
])
def test_unknown_or_different_lowering_does_not_reuse(score, kwargs):
    result = score(**kwargs)
    assert not result["score_available"]
    assert "scalar memory signature, mask or cache policy unsupported" in result["failure"]


@pytest.mark.parametrize("kwargs,error", [
    (dict(alignment=4), "scalar memory lacks natural base alignment"),
    (dict(allocation=False), "scalar literal-true mask lacks a proved active base allocation range"),
    (dict(offset=True), "scalar literal-true mask lacks a proved active base allocation range"),
    (dict(read_derived=True), "scalar memory address is unknown or overflows"),
])
def test_true_mask_preserves_address_and_abi_proof(score, kwargs, error):
    result = score("i64", mask="true", **kwargs)
    assert not result["score_available"]
    assert error in result["failure"]


def test_service_evidence_records_literal_true_active_range(score):
    result = score("i64", mask="true", extra_failure=True)
    assert not result["score_available"]
    gap = result["service_gap"]
    proof, = [row for row in gap["accesses"] if row.get("scalar_literal_true_mask_reuse")]
    assert proof["semantic"] == "tt.load" and not proof["atomic"]
    assert proof["logical_payload_bytes_per_visit"] == {"lower": 8, "upper": 8}
    assert proof["base_alignment_bytes"] == 16
    assert proof["scalar_literal_true_mask_reuse"] == {
        "signature": "load_i64", "mask": "arith.constant i1 true",
        "cache_modifier": "none", "eviction_policy": "normal",
        "lowering": "literal-true-equivalent-to-unmasked",
        "relative_byte_offset": 0, "allocation_bytes": 8,
    }


def test_without_explicit_scalar_price_table_no_access_extension(score):
    result = score("i64", mask="true", scalar_memory=False)
    assert not result["score_available"]
    assert "requires static tensor numeric payload" in result["failure"]

def test_existing_scalar_table_without_unified_policy_keeps_old_behavior(score):
    masked = score("i64", mask="true", unified=False)
    assert not masked["score_available"]
    assert "scalar memory signature, mask or cache policy unsupported" in masked["failure"]
    unmasked = score("i64", unified=False)
    assert unmasked["score_available"], unmasked.get("failure")
    assert unmasked["scalar_memory"]["active_wave_requests"] == {"load_i64": 1}
    old_masked = score("i32", mask="true", unified=False)
    assert old_masked["score_available"], old_masked.get("failure")
    assert old_masked["scalar_memory"]["active_wave_requests"] == {"load_i32_masked": 1}

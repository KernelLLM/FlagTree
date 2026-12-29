"""CPU-only native integration tests for the isolated exact phase supplement."""
import copy
import json

import pytest


def price(direction="store", b=4, W=1, C=1, P=1, pattern="full",
          order="wave-major", issue=7.0, completion=29.0, **extra):
    return dict(direction=direction, lane_bytes=b, waves_per_cta=W,
                active_ctas_per_cu=C, packets=P, lane_pattern=pattern,
                packet_order=order, issue_ns=issue, completion_ns=completion, **extra)


def phase(*cases, scenario="allocation-phase-16"):
    return dict(schema="gfx936-buffer-phase-supplement-v1", scenario=scenario,
                source="independent synthetic fixture", calibration_sha256="a"*64,
                cases=list(cases))


@pytest.fixture(scope="module")
def native():
    hcu=pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile
    context=ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(context)
    nominal=json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    assert "buffer_phase_supplement" not in nominal
    return hcu,ir,context,STAGE,nominal


@pytest.fixture
def run(native,tmp_path):
    hcu,ir,context,stage,nominal=native
    def call(*, direction="store", b=4, W=1, grid=1, mask="true", old=(),
             extra=None, inventory=False, linear=False, unified=False, element_bytes=None):
        # One logical register group per physical lane, or one packed 16-byte
        # packet for the narrowly supported W16 dense read.
        size_per_thread=4 if b==16 else 1
        elements=64*W*size_per_thread
        dtype="bf16" if b==2 else "f32"
        nbytes=2 if dtype=="bf16" else 4
        value=f"tensor<{elements}x{dtype}, #blk>"
        indices=f"tensor<{elements}xi32, #blk>"
        predicates=f"tensor<{elements}xi1, #blk>"
        action=(f"%value = arith.constant dense<1.0> : {value}\n"
                f"hcug.buffer_store %value, %ptr[%r], %active : {value}"
                if direction=="store" else f"%value = hcug.buffer_load %ptr[%r], %active : {value}")
        source=f"""
#blk = #ttg.blocked<{{sizePerThread = [{size_per_thread}], threadsPerWarp = [64],
                      warpsPerCTA = [{W}], order = [0]}}>
module attributes {{"ttg.num-ctas"=1:i32,"ttg.num-warps"={W}:i32,
                    ttg.target="hip:gfx936","ttg.threads-per-warp"=64:i32}} {{
  tt.func public @kernel(%ptr: !tt.ptr<{dtype}> {{tt.divisibility=16:i32}}) {{
    %r = tt.make_range {{start=0:i32,end={elements}:i32}} : {indices}
    %active = arith.constant dense<{mask}> : {predicates}
    {action}
    tt.return
  }}
}}
"""
        path=tmp_path/"buffer.ttgir"
        path.write_text(source)
        module=ir.parse_mlir_module(str(path),context)
        profile=copy.deepcopy(nominal)
        profile["store_consumer_waves"]=False
        profile["buffer_concurrency"]=dict(source="synthetic legacy reference",
                                          cases=[price(direction="load",b=1),*old])
        if linear:
            profile["global_buffer_linear_pricing"]="workload-v1"
        if unified:
            profile["layout_opt_policy"] = "unified-v1"
        if extra is not None:
            profile["buffer_phase_supplement"]=extra
        payload=json.dumps(profile,separators=(",",":"))
        binding=json.dumps(dict(schema="hcu-layout-execution-context-v1",
                                origin="jit.bound_args+grid",grid=[grid,1,1],launch_arity=3,
                                arguments=[dict(index=0,kind="pointer",path=[0],
                                                tensor=dict(element_bytes=element_bytes or nbytes,shape=[elements],strides=[1]))]))
        return json.loads(hcu.score_early_layout(module,binding,stage,payload,[grid,1,1],True,
                                                  include_trace=not inventory,collect_price_keys=inventory))
    return call


def test_exact_supplement_services_and_old_alias_priority(run):
    supplement=phase(price())
    off=run()
    assert not off["score_available"]
    report=run(extra=supplement)
    assert report["score_available"],report.get("failure")
    receipt=report["buffer_phase_supplement"]
    assert receipt["scenario"]=="allocation-phase-16" and receipt["wave_batches"]==1
    assert receipt["evidence"]=="assumption" and not receipt["partial_schedule"]
    assert "buffer-phase-supplement-unvalidated" in report["deployment_ineligible_reasons"]
    task,=[t for t in report["service_graph"]["tasks"] if t["label"].endswith(":hcug.buffer_store")]
    assert task["latency_ns"]==29.
    assert any(s["resource"].endswith(":memory_issue") and s["duration_ns"]==7. for s in task["services"])

    # P1 either-order proof must honor existing packet-major exact service
    # before the new wave-major alias.
    exact=price(order="packet-major",issue=3.,completion=13.)
    original=run(old=(exact,))
    enabled=run(old=(exact,),extra=supplement)
    assert original["score_available"] and enabled["score_available"]
    assert "buffer_phase_supplement" not in enabled
    assert enabled["service_graph"]==original["service_graph"]
    assert enabled["schedule"]==original["schedule"]


def test_inventory_and_separate_price_pool(run):
    supplement=phase(price())
    report=run(extra=supplement,inventory=True)
    entries=report["price_key_inventory"]["lookups"]
    term,=[x for x in entries if x["table"]=="buffer_phase_supplement"]
    assert not term["missing"]
    row,=term["keys"]
    assert row["unit"]=="physical_wave_batch" and row["key"]["direction"]=="store"
    assert row["scenario"]=="allocation-phase-16" and row["issue_ns"]==7.
    # The independent W1 anchor must not appear in the old workload model
    # or be borrowed to another W.
    missing=run(W=2,extra=supplement,linear=True)
    assert not missing["score_available"]
    assert "buffer_phase_supplement" not in missing


def test_w16_exact_narrow_and_zero_mask_service(run):
    narrow=price(direction="load",b=16,W=16,C=1,P=1,issue=11.,completion=160.)
    report=run(direction="load",b=16,W=16,extra=phase(narrow))
    assert report["score_available"],report.get("failure")
    anchored=report["buffer_phase_supplement"]
    assert anchored["wave_batches"]==16
    assert len([t for t in report["service_graph"]["tasks"]
                if t["label"].endswith(":hcug.buffer_load")])>=16

    zero=price(direction="load",b=2,W=4,C=4,pattern="zero",issue=30.,completion=92.)
    report=run(direction="load",b=2,W=4,grid=320,mask="false",extra=phase(zero))
    assert report["score_available"],report.get("failure")
    assert report["buffer_phase_supplement"]["wave_batches"]>0
    issued=[t for t in report["service_graph"]["tasks"] if t["label"].endswith(":hcug.buffer_load")]
    assert issued
    for task in issued:
        assert any(s["resource"].endswith(":memory_issue") and s["duration_ns"]>0 for s in task["services"])
        assert not any(s["resource"]=="global_device" for s in task["services"])


@pytest.mark.parametrize("mutation",[
    {"direction":"store"}, {"waves_per_cta":32}, {"lane_bytes":8},
    {"packets":2}, {"active_ctas_per_cu":2}, {"lane_pattern":"zero"},
    {"packet_order":"packet-major"}, {"wave_role":"owner"},
    {"packets_per_stripe":2},
])
def test_w16_outside_narrow_exact_domain_is_rejected(run,mutation):
    narrow=price(direction="load",b=16,W=16,C=1) | mutation
    bad=run(extra=phase(narrow))
    assert not bad["score_available"]
    assert bad["failure"]=="invalid independent buffer phase supplement"


@pytest.mark.parametrize("bad",[
    phase(price(),scenario="unknown"),
    phase(price()) | {"calibration_sha256":"x"*64},
    phase(price()) | {"source":""},
    phase(price(),price()),
    phase(price(order="packet-major")),
    phase(price(issue=0)),
])
def test_strict_supplement_validation(run,bad):
    report=run(extra=bad)
    assert not report["score_available"]
    assert report["failure"]=="invalid independent buffer phase supplement"


def test_w16_unmeasured_rounds_do_not_borrow_the_sparse_price(run):
    narrow = price(direction="load", b=16, W=16, C=1)
    raw = run(direction="load", b=16, W=16, grid=81, extra=phase(narrow))
    assert not raw["score_available"] and "buffer_phase_supplement" not in raw


def test_unified_memory_gap_retains_work_without_an_invented_price(run):
    from triton.backends.hcu.layout_opt.core.receipts import service_receipt

    old = run()
    assert "service_gap" not in old
    raw = run(unified=True)
    assert not raw["score_available"] and old["failure"] == raw["failure"]
    proof = raw["service_gap"]
    assert proof["duration_available"] is False and proof["domain"] == "memory"
    record = proof["accesses"][0]
    assert record["operation"] == proof["operation"] and record["direction"] == "store"
    assert record["path"] == "buffer" and record["hardware_transactions_claimed"] is False
    assert record["offset_dependency"] == "static-or-abi"
    assert record["logical_payload_bytes_per_visit"]["upper"] == 64 * 4
    def receipt():
        return service_receipt(raw, None, profile_sha=raw.get("profile_payload_sha256"),
                               context_sha=raw.get("execution_context_sha256"), input_sha=raw.get("input_sha256"))
    assert receipt()["gap"]["evidence"] == proof
    record["logical_payload_bytes_per_visit"]["lower"] = 257
    with pytest.raises(ValueError, match="logical payload"):
        receipt()


def test_unified_rejects_bad_context_before_attempting_paths(run):
    raw = run(unified=True, element_bytes=1)
    assert not raw["score_available"]
    gap = raw["service_gap"]
    assert gap["domain"] == "execution-context"
    assert gap["argument"] == 0 and gap["abi_element_bytes"] == 4
    assert gap["tensor_element_bytes"] == 1 and gap["duration_available"] is False


def test_unified_phase_receipt_preserves_calibration(run):
    from triton.backends.hcu.layout_opt.core.receipts import service_receipt

    raw = run(unified=True, extra=phase(price()))
    assert raw["score_available"]
    receipt = service_receipt(raw, None, profile_sha=raw.get("profile_payload_sha256"),
                              context_sha=raw.get("execution_context_sha256"), input_sha=raw.get("input_sha256"))
    assert receipt["memory_phase"]["calibration_sha256"] == "a" * 64
    assert receipt["memory_phase"]["wave_batches"] == 1
    assert "gap" not in receipt

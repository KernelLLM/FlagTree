"""Certified row-pitch native pricing on fresh pitches and bounded geometric support."""
import copy
import json
import pytest

from test_hcu_buffer_phase_supplement import native,price,phase

TRAIN=(512,768,1024,2048,4096)
HELDOUT=(896,1536,3072)

def geometry(pitch,C=2,W=4):
    # The same 8-lane adjacent 16-byte row. Permuting its lane bits would
    # define a different family even with the same set of addresses.
    lane=[16,32,64,pitch,2*pitch,4*pitch]
    wave=[8*pitch*2**i for i in range(W.bit_length()-1)]
    return dict(direction="store",lane_bytes=16,packets=1,waves_per_cta=W,
                active_ctas_per_cu=C,lane_pattern="full",packet_order="address-basis",
                wave_role="all",packets_per_stripe=1,
                address_basis=dict(lane_basis_bytes=lane,wave_basis_bytes=wave,packet_basis_bytes=[]))


def family():
    anchors=[]
    for t in TRAIN:
        issue=10.+.01*t
        anchors.append(geometry(t)|dict(issue_ns=issue,completion_ns=issue+50.+.02*t))
    return dict(source="synthetic independently validated family",
                anchors=anchors,validation_shapes=[geometry(t) for t in HELDOUT],
                validation=dict(samples=18,independent_runs=2,heldout_pitches=3,
                                issue_wape_pct=1.,issue_p90_pct=2.,completion_wape_pct=1.,completion_p90_pct=2.))


@pytest.fixture
def run_row(native,tmp_path):
    hcu,ir,context,stage,nominal=native
    def run(pitch,*, C=2,W=4,edit=None,old=None,supplemental=None,inventory=False,enable=True):
        n=64*W*4
        i32=f"tensor<{n}xi32,#blk>"
        f32=f"tensor<{n}xf32,#blk>"
        pred=f"tensor<{n}xi1,#blk>"
        source=f"""
#blk = #ttg.blocked<{{sizePerThread=[4],threadsPerWarp=[64],warpsPerCTA=[{W}],order=[0]}}>
module attributes {{"ttg.num-ctas"=1:i32,"ttg.num-warps"={W}:i32,
                    ttg.target="hip:gfx936","ttg.threads-per-warp"=64:i32}} {{
  tt.func public @kernel(%out: !tt.ptr<f32> {{tt.divisibility=16:i32}}) {{
    %range = tt.make_range {{start=0:i32,end={n}:i32}} : {i32}
    %chunk = arith.constant dense<32> : {i32}
    %stride = arith.constant dense<{pitch//4}> : {i32}
    %row = arith.divsi %range, %chunk : {i32}
    %col = arith.remsi %range, %chunk : {i32}
    %base = arith.muli %row, %stride : {i32}
    %r = arith.addi %base, %col : {i32}
    %value = arith.constant dense<1.0> : {f32}
    %active = arith.constant dense<true> : {pred}
    hcug.buffer_store %value, %out[%r], %active : {f32}
    tt.return
  }}
}}
"""
        file=tmp_path/"row.ttgir";file.write_text(source)
        module=ir.parse_mlir_module(str(file),context)
        profile=copy.deepcopy(nominal)
        profile["store_consumer_waves"]=False
        profile["buffer_concurrency"]=dict(source="synthetic old ordinary reference",
                                          cases=[price(direction="load",b=1)]+([old] if old else []))
        # Old unrelated exact table; no old boundary or interpolation anchor.
        extra=phase(price(direction="load",b=2))
        if supplemental:
            extra["cases"].append(supplemental)
        if enable:
            extra["row_calibration"]=dict(schema="gfx936-calibrated-row-pitch-v1",families=[family()])
        if edit:
            edit(extra["row_calibration"]["families"][0])
        profile["buffer_phase_supplement"]=extra
        grid=[80*C,1,1]
        binding=json.dumps(dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",grid=grid,launch_arity=3,
                                arguments=[dict(index=0,kind="pointer",path=[0],
                                    tensor=dict(element_bytes=4,shape=[n*n],strides=[1]))]))
        return json.loads(hcu.score_early_layout(module,binding,stage,json.dumps(profile,separators=(",",":")),
                                                grid,True,include_trace=not inventory,
                                                collect_price_keys=inventory))
    return run


def test_new_pitch_native_row_quote_and_inventory(run_row):
    missing=run_row(1152,enable=False)
    assert not missing["score_available"]
    result=run_row(1152)
    assert result["score_available"],result.get("failure")
    report=result["buffer_phase_supplement"]
    row,=report["batches"]
    assert report["exact_wave_batches"]==0 and report["calibrated_row_wave_batches"]>0
    assert row["key"]==geometry(1152) and row["method"]=="calibrated-row-pitch-linear"
    assert (row["lower_pitch_bytes"],row["upper_pitch_bytes"])==(1024,2048)
    assert row["issue_ns"]==pytest.approx(21.52)
    assert row["completion_ns"]==pytest.approx(94.56)
    assert row["local_validation_shapes"]==1
    assert row["validation"]["heldout_pitches"]==3
    tasks=[x for x in result["service_graph"]["tasks"] if x["label"].endswith(":hcug.buffer_store")]
    assert tasks and all(x["latency_ns"]==pytest.approx(94.56) for x in tasks)
    inventory=run_row(1152,inventory=True)["price_key_inventory"]
    terms=[r for r in inventory["lookups"] if r["table"]=="buffer_phase_supplement"]
    assert terms and all(not r["missing"] for r in terms)
    assert any(q["method"]=="calibrated-row-pitch-linear" for r in terms for q in r["keys"])


@pytest.mark.parametrize("pitch,C,W",[(640,2,4),(912,2,4),(4112,2,4),(1152,1,4),(1152,2,2)])
def test_unmeasured_local_interval_or_changed_family_abstains(run_row,pitch,C,W):
    result=run_row(pitch,C=C,W=W)
    assert not result["score_available"]
    assert "buffer_phase_supplement" not in result


def test_independent_exact_and_legacy_price_have_priority(run_row):
    measured=geometry(1152)|dict(issue_ns=7.,completion_ns=45.)
    result=run_row(1152,supplemental=measured)
    assert result["score_available"],result.get("failure")
    receipt=result["buffer_phase_supplement"]
    assert receipt["exact_wave_batches"]>0 and receipt["calibrated_row_wave_batches"]==0
    row,=receipt["batches"]
    assert row["completion_ns"]==45.
    old=geometry(1152)|dict(issue_ns=3.,completion_ns=21.)
    baseline=run_row(1152,old=old,enable=False)
    enabled=run_row(1152,old=old,supplemental=measured)
    assert baseline["score_available"] and enabled["score_available"]
    assert enabled["service_graph"]==baseline["service_graph"]


@pytest.mark.parametrize("edit",[
    lambda f:f["validation"].update(issue_p90_pct=50.),
    lambda f:f["validation"].update(independent_runs=1),
    lambda f:f["validation_shapes"][0].update(issue_ns=5.),
    lambda f:f["anchors"][0].update(active_ctas_per_cu=1),
    lambda f:f["anchors"].append(f["anchors"][0]),
])
def test_invalid_calibration_or_validation_contract(run_row,edit):
    result=run_row(1152,edit=edit)
    assert not result["score_available"]
    assert result["failure"]=="invalid independent buffer phase supplement"

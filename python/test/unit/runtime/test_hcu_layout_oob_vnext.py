"""Independent vNext archive binding, exact wave-batch native service and negative scope."""
import copy
import json

import pytest

from triton.backends.compiler import GPUTarget
from triton.backends.hcu.compiler import HIPBackend
from triton.backends.hcu.layout_opt.config import experiment as e
from triton.backends.hcu.layout_opt.core.profiles import bundled_layout_price
from triton.backends.hcu.layout_opt.scheduling.phase_basis import phase_basis


def domain(**changes):
    base=e._catalog(bundled_layout_price(e.CATALOG))
    return e.InstructionDomain(**(dict(compiler_sha256=base["compiler_sha256"],
        ocml_sha256=base["ocml_sha256"],ordinary=True,feedback=True)|changes))


def archive():
    descriptor=e._composition(bundled_layout_price(e.VNEXT_CATALOG))
    spec,=descriptor["archives"]
    data=e._archive(bundled_layout_price(spec["filename"]),spec["sha256"],spec["archive_id"])
    return spec,data


def test_composed_profile_preserves_every_existing_price_and_old_identity():
    legacy=e.describe(domain())
    assert [x["sha256"] for x in legacy["profiles"]]==[
        "09ceedfad8bcb1e5fea6b7e2aec37d9dd2b843a489fb95287a2238ed6d694fd7",
        "bce994cfcbb5d675a3898feb08fbfccecc5b4d036ea5c1bc0cd81a1985c838a6",
        "b17d9a326c437d86d461709a69723127d60926c71278ff1cc53f7189e50b5e9e",
        "31ebacc705ebf6f111faee07656416d8859cfa20fb4455fb762c48f0da335673",
        "9c7aa3b27717797a3e61dc5e987540857e26999bc65dc06e6cf35f8d5a5dbfb5",
        "7fc67b7a7886a3b2085b369a2e0d70cff66d001c4e85ffef8126aad2a34e8344"]
    old=e.profiles(domain())
    new=e.profiles(domain(),e.VNEXT_EXPERIMENT)
    _,direct=archive()
    for index,(before,after) in enumerate(zip(old,new,strict=True)):
        a,b=json.loads(before),json.loads(after)
        pa,pb=a.pop("buffer_phase_supplement"),b.pop("buffer_phase_supplement")
        assert a.pop("layout_opt_policy") == "unified-v1"
        assert b.pop("layout_opt_policy") == "unified-v2"
        assert a==b and pa["row_calibration"]==pb["row_calibration"]
        assert len(pa["cases"])==101 and len(pb["cases"])==115
        assert pb["cases"][:101]==pa["cases"]
        phase=e.SCENARIOS[index][0]
        assert pb["cases"][101:]==[r["case"] for r in direct["phases"][str(phase)]]
        assert {(x["waves_per_cta"],x["lane_bytes"]) for x in pb["cases"][101:]}=={
          (w,width) for w in (1,2,4,8) for width in (2,4,8,16) if (w,width) not in ((4,2),(8,2))}
        assert all(x["direction"]=="load" and x["packets"]==1 and
            x["lane_pattern"]=="zero" and x["active_ctas_per_cu"]==4 for x in pb["cases"][101:])
    assert len(set(new))==6 and set(new).isdisjoint(old)
    assert phase_basis(new[0]) is not None and phase_basis(new[0])==phase_basis(new[2])==phase_basis(new[4])
    assert phase_basis(new[0]) != phase_basis(old[0])
    modified=json.loads(new[0]);modified["buffer_phase_supplement"]["cases"][-1]["issue_ns"]+=1
    assert phase_basis(json.dumps(modified)) is None


@pytest.mark.parametrize("change",[dict(compiler_sha256=None),dict(ordinary=False)])
def test_archive_requires_supported_compiler_domain_and_preserves_other_profiles(change):
    d=domain(**change)
    for old,new in zip(e.profiles(d), e.profiles(d,e.VNEXT_EXPERIMENT), strict=True):
        assert (json.loads(old) | {"layout_opt_policy": "unified-v2"}) == json.loads(new)
    assert e.describe(d,e.VNEXT_EXPERIMENT)["skipped"]["calibration-archive:gfx936-oob-exact-v1"]==(
        "compiler-or-pipeline-outside-calibration")


@pytest.mark.parametrize("mutation",["wrong-price","same-observation","wrong-capacity","bad-sha","different-phase","duplicate","missing-repeat"])
def test_archive_cannot_invent_an_exact_service_even_with_a_new_digest(mutation):
    spec,original=archive()
    # Recompute a synthetic digest to exercise the structural checks independently
    # of the separate immutable packaged-file authentication.
    data=copy.deepcopy(original)
    entry=data["phases"]["0"][0]
    if mutation=="wrong-price":entry["case"]["issue_ns"]*=2
    elif mutation=="same-observation":entry["observations"][1]["raw_sha256"]=entry["observations"][0]["raw_sha256"]
    elif mutation=="wrong-capacity":entry["observations"][1]["maximum_resident_ctas"]+=1
    elif mutation=="bad-sha":entry["observations"][0]["raw_sha256"]="not-sha"
    elif mutation=="different-phase":entry["case"]["lane_bytes"]=12
    elif mutation=="duplicate":data["phases"]["0"].append(copy.deepcopy(entry))
    else:entry["repeat_qualified"]=False
    raw=e._canonical(data)
    with pytest.raises(ValueError):
        e._archive(raw,e._digest(raw),spec["archive_id"])
    with pytest.raises(ValueError,match="unverified"):
        e._archive(raw,spec["sha256"],spec["archive_id"])


def test_named_vnext_before_cache_and_rollback(monkeypatch):
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING","1")
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS","wave-unified-ttgir")
    for suffix in ("PROFILE","COMPARISON_PROFILES","ALLOW_ASSUMPTIONS"):
        monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_"+suffix,raising=False)
    monkeypatch.delenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT",raising=False)
    backend=HIPBackend(GPUTarget("hip","gfx936",64))
    opts=dict(num_warps=4,layout_execution_context='{"grid":[320,1,1]}')
    original=backend.bind_layout_num_warps(opts)
    assert not backend.uses_layout_reinterpret_views(opts)
    monkeypatch.setattr(e,"instruction_domain",lambda *a:domain())
    monkeypatch.setenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT",e.EXPERIMENT)
    base=backend.bind_layout_num_warps(opts)
    monkeypatch.setenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT",e.VNEXT_EXPERIMENT)
    enabled=backend.bind_layout_num_warps(opts)
    assert backend.uses_layout_reinterpret_views(opts)
    assert enabled["layout_analytic_profile"]!=base["layout_analytic_profile"]
    assert enabled["layout_analytic_comparison_profiles"]==e.profiles(domain(),e.VNEXT_EXPERIMENT)[1:]
    assert backend.bind_layout_num_warps(opts|enabled)["layout_analytic_profile"]==enabled["layout_analytic_profile"]
    with pytest.raises(ValueError,match="previously bound"):
        backend.bind_layout_num_warps(opts|base)
    monkeypatch.delenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT")
    assert backend.bind_layout_num_warps(opts)==original


@pytest.fixture(scope="module")
def native():
    hcu=pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.hcu.layout_opt.core.profiles import STAGE, unified_event_profile
    ctx=ir.context();ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(ctx)
    nominal=json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    profile=e.profiles(domain(),e.VNEXT_EXPERIMENT)[0]
    old=e.profiles(domain())[0]
    p=json.loads(profile)["buffer_phase_supplement"]
    p["cases"]=p["cases"][101:]
    p.pop("row_calibration")
    return hcu,ir,ctx,STAGE,nominal,p


@pytest.fixture
def native_run(native,tmp_path):
    hcu,ir,ctx,stage,nominal,supplement=native
    def call(*,W=1,B=2,P=1,C=4,mask=False,include=True,legacy=None):
        # Lanes contiguous, and each extra logical group is a new physical wave packet.
        size=1 if B in (1,2,4) else B//4
        dtype="i8" if B==1 else "bf16" if B==2 else "f32"
        eb=1 if B==1 else 2 if B==2 else 4
        n=64*W*size*P
        grid=80*C
        ty=f"tensor<{n}x{dtype}, #blk>"
        ity=f"tensor<{n}xi32, #blk>"
        mty=f"tensor<{n}xi1, #blk>"
        text=f"""
#blk = #ttg.blocked<{{sizePerThread = [{size}], threadsPerWarp = [64],
                      warpsPerCTA = [{W}], order = [0]}}>
module attributes {{"ttg.num-ctas"=1:i32,"ttg.num-warps"={W}:i32,
                    ttg.target="hip:gfx936","ttg.threads-per-warp"=64:i32}} {{
  tt.func public @kernel(%ptr: !tt.ptr<{dtype}> {{tt.divisibility=16:i32}}) {{
    %r = tt.make_range {{start=0:i32,end={n}:i32}} : {ity}
    %active = arith.constant dense<{str(mask).lower()}> : {mty}
    %v = hcug.buffer_load %ptr[%r], %active : {ty}
    tt.return
  }}
}}
"""
        path=tmp_path/"oob.ttgir";path.write_text(text)
        module=ir.parse_mlir_module(str(path),ctx)
        profile=copy.deepcopy(nominal)
        profile["store_consumer_waves"]=False
        profile["buffer_concurrency"]=dict(source="independent test base",
            cases=[dict(direction="load",lane_bytes=1,waves_per_cta=1,active_ctas_per_cu=1,packets=1,
                        lane_pattern="full",packet_order="wave-major",issue_ns=3.,completion_ns=8.)])
        if legacy:profile["buffer_concurrency"]["cases"].append(legacy)
        profile["global_buffer_linear_pricing"]="workload-v1"
        profile["layout_opt_policy"]="unified-v2"
        if include:profile["buffer_phase_supplement"]=supplement
        ctxdata=json.dumps(dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",
             grid=[grid,1,1],launch_arity=3,arguments=[dict(index=0,kind="pointer",path=[0],
             tensor=dict(element_bytes=eb,shape=[n],strides=[1]))]))
        return json.loads(hcu.score_early_layout(module,ctxdata,stage,json.dumps(profile,separators=(",",":")),
                                                 [grid,1,1],True,include_trace=True))
    return call


@pytest.mark.parametrize("W,B",[(w,b) for w in (1,2,4,8) for b in (2,4,8,16) if (w,b) not in ((4,2),(8,2))])
def test_exact_physical_oob_keys_have_positive_issue_no_device_payload(native_run,W,B):
    old=native_run(W=W,B=B,include=False)
    assert not old["score_available"]
    new=native_run(W=W,B=B)
    assert new["score_available"],new.get("failure")
    proof=new["buffer_phase_supplement"]
    batch,=proof["batches"]
    assert batch["key"]["waves_per_cta"]==W and batch["key"]["lane_bytes"]==B
    assert batch["key"]["active_ctas_per_cu"]==4 and batch["key"]["packets"]==1
    assert batch["key"]["lane_pattern"]=="zero" and batch["wave_batches"]==320*W
    assert not proof["deployment_eligible"]
    assert "buffer-phase-supplement-unvalidated" in new["deployment_ineligible_reasons"]
    tasks=[t for t in new["service_graph"]["tasks"] if t["label"].endswith(":hcug.buffer_load")]
    assert tasks and all(any(s["resource"].endswith(":memory_issue") and s["duration_ns"]>0
                             for s in task["services"]) for task in tasks)
    assert all(not any(s["resource"]=="global_device" for s in task["services"]) for task in tasks)


@pytest.mark.parametrize("change",[dict(C=3),dict(P=2),dict(mask=True),dict(W=16),dict(B=1)])
def test_archive_does_not_extrapolate_or_charge_non_oob(native_run,change):
    old=native_run(include=False,**change)
    new=native_run(**change)
    assert "buffer_phase_supplement" not in new
    assert old["score_available"]==new["score_available"]
    if old["score_available"]:
        assert old["service_graph"]==new["service_graph"] and old["schedule"]==new["schedule"]
    else:assert old["failure"]==new["failure"]


def test_existing_native_exact_zero_price_precedence(native_run):
    legacy=dict(direction="load",lane_bytes=2,waves_per_cta=1,active_ctas_per_cu=4,packets=1,
                lane_pattern="zero",packet_order="packet-major",issue_ns=3.,completion_ns=19.)
    old=native_run(include=False,legacy=legacy)
    new=native_run(legacy=legacy)
    assert old["score_available"] and new["score_available"]
    assert "buffer_phase_supplement" not in new
    assert old["service_graph"]==new["service_graph"] and old["schedule"]==new["schedule"]

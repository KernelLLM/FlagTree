"""Candidate-local R17 guard evidence must never nominate or hard-veto."""
import hashlib
import json

import pytest


def row(w, trial, digest):
    return dict(num_warps=w, trial=trial, materialized_input_sha256=digest, input_sha256=digest)


def test_unconfigured_guards_keep_every_alternative_unknown():
    from triton.backends.hcu.layout_opt.policy import guards
    rows=[row(4,0,"ref"),row(2,3,"a"),row(8,1,"b")]

    def forbidden(*args):
        raise AssertionError("unconfigured guard unexpectedly loaded a candidate")

    result=guards.collect_guards(rows,4,[1,1,1],"","",forbidden)
    assert result["reference_available"] and not result["reference_verified"]
    assert not result["target_timings_used"]
    assert set(result["guards"])==set(guards.R17_ORDER)
    for evidence in result["guards"].values():
        assert evidence["configuration"]=="unavailable"
        assert not evidence["hard_rejection_allowed"]
        assert len(evidence["comparisons"])==2
        for item in evidence["comparisons"]:
            assert item["applicability"]=="unknown" and item["qualified"] is None
            assert item["cost"] is None and not item["hard_reject"]
    assert "winner" not in json.dumps(result)
    assert "selected" not in result


def test_all_five_collect_candidate_local_evidence_without_calling_old_choose(monkeypatch):
    from triton.backends.hcu.layout_opt.policy import guards
    from triton.backends.hcu import layout_collective_fallback as collective
    from triton.backends.hcu import layout_mmac_fallback as mmac
    from triton.backends.hcu import layout_loop_exchange as loop
    from triton.backends.hcu import layout_sector_search as sector
    from triton.backends.hcu import layout_wave_pair

    rows=[row(4,7,"ref"),row(2,3,"a"),row(8,1,"b")]
    calls=[]

    def forbidden(*args, **kwargs):
        raise AssertionError("old winner-producing route invoked")

    for provider in (collective, mmac, sector):
        monkeypatch.setattr(provider,"choose",forbidden)
    monkeypatch.setattr(layout_wave_pair,"choose_projected",forbidden)
    monkeypatch.setattr(collective,"preflight",lambda *args: ("collective",))
    monkeypatch.setattr(collective,"collective_kinds",lambda *args: {"tt.reduce"})
    monkeypatch.setattr(mmac,"preflight",lambda *args: None)
    monkeypatch.setattr(loop,"repeated_cross_wave",lambda *args: True)
    monkeypatch.setattr(sector,"validate_prices",lambda *args: {"configured":True})

    class Pool:
        def __init__(self,*args):
            self.projection_calls=0
            self.fact_queries={}
        def record(self,row):
            return dict(row=row,warps=row["num_warps"],projected=row["materialized_input_sha256"])
        def sector_geometry(self,record):
            return dict(in_scope=True,scenes={"first":dict(unknown=False,batch_widths=[
                dict(effect="read",lane_stride=8,bytes=4)])})
        def work(self,record):
            return dict(available=True)
        def collective(self,record):
            return {}
        def mmac(self,record):
            return dict(complete=True,dots=[{}])
        def plan(self,record):
            return dict(available=True)

    monkeypatch.setattr(guards,"_ProjectedPool",Pool)
    for name in ("_sector_compare","_collective_compare","_mmac_compare","_loop_compare","_wave_pair_compare"):
        def compare(pool,reference,candidate,*args,name=name):
            calls.append((name,reference["row"]["trial"],candidate["row"]["trial"]))
            qualified=candidate["row"]["trial"]==3
            cost=guards._cost("synthetic specialist domain",dict(s=4.),dict(s=2. if qualified else 8.))
            return guards._guard_result(candidate["row"],"in-domain","synthetic conditional comparison",
                                         qualified=qualified,cost=cost)
        monkeypatch.setattr(guards,name,compare)

    profile=json.dumps(dict(hardware_profile=dict(target="gfx936",wave_size=64,resources={"compute_units":{"value":80}}),
                            compute_partitioning={"count":4}))
    result=guards.collect_guards(rows,4,[1,1,1],profile,"sector fixture",forbidden,reference_trial=7)
    assert len(calls)==10
    assert all(ref==7 for _,ref,_ in calls)
    assert result["reference"]["trial"]==7 and result["reference_verified"]
    for evidence in result["guards"].values():
        a,b=evidence["comparisons"]
        assert a["trial"]==3 and a["qualified"] is True and a["cost"]["conservative_speedup"]==2.
        assert b["trial"]==1 and b["qualified"] is False and b["cost"]["conservative_speedup"]==.5
        assert all(not item["hard_reject"] for item in (a,b))
        assert not a["cost"]["whole_kernel_time"]
    json.dumps(result,allow_nan=False)


def test_native_projection_frozen_identity_and_missing_sector_profile(tmp_path):
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import bundled_layout_price
    from triton.backends.hcu.layout_opt.policy import guards

    ctx=ir.context()
    ir.load_dialects(ctx)
    backend=HIPBackend(GPUTarget("hip","gfx936",64))
    backend.load_dialects(ctx)
    paths={}
    rows=[]
    for waves in (4,8,2):
        text=f"""
#layout = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
                   ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
    tt.func public @kernel() {{
        %v = tt.make_range {{start = 0 : i32, end = 512 : i32}} : tensor<512xi32, #layout>
        %f = arith.sitofp %v : tensor<512xi32, #layout> to tensor<512xf32, #layout>
        %result = arith.addf %f, %f : tensor<512xf32, #layout>
        tt.return
    }}
}}"""
        p=tmp_path/f"wave{waves}.ttgir"
        p.write_text(text)
        paths[waves]=p
        module=ir.parse_mlir_module(str(p),ctx)
        digest=hashlib.sha256(module.str_nodebug().encode()).hexdigest()
        rows.append(row(waves,0,digest if waves!=8 else "invalid-frozen-hash"))
    binding=dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",
                 grid=[1,1,1],launch_arity=3,arguments=[])
    from dataclasses import replace

    def load(w, trial):
        module=ir.parse_mlir_module(str(paths[w]),ctx)
        module.context=ctx
        options=backend.parse_options({"num_warps":w})
        return module,replace(options,layout_execution_context=json.dumps(binding,sort_keys=True,separators=(",",":")))

    result=guards.collect_guards(rows,4,[1,1,1],bundled_layout_price("PROFILE.json"),None,load)
    assert result["reference_verified"],result["guards"]["projected-collective-guard"]["comparisons"][0]["reason"]
    assert result["guards"]["projected-sector-guard"]["configuration"]=="unavailable"
    for evidence in result["guards"].values():
        assert len(evidence["comparisons"])==2
        assert all(not row["hard_reject"] for row in evidence["comparisons"])
    wave=result["guards"]["projected-wave-pair-guard"]
    bad=wave["comparisons"][0]
    assert bad["trial"]==0 and bad["num_warps"]==8
    assert not bad["qualified"]
    json.dumps(result,allow_nan=False)

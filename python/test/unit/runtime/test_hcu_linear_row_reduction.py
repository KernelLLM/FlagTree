"""CPU-only Linear row reduction proof and existing price precedence."""
import copy,json
import pytest
MODE="gfx936-wave64-v1"
KEY="wave.reduce.arith.addf|f32|lanes=2|stride=1|masked=0"
OLD_FAILURE="reduction packet requires blocked encoding"

def linear(reg,lane,warp):
    return "#lay = #ttg.linear<{register = "+str(reg)+", lane = "+str(lane)+", warp = "+str(warp)+", block = []}>"

LANE2=[[0,1],[1,0],[2,0],[4,0],[8,0],[16,0]]
ROW2=LINEAR=linear([[32,0]],LANE2,[])
BLOCKED="#lay = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [32, 2], warpsPerCTA = [1, 1], order = [1, 0]}>"

@pytest.fixture
def score(tmp_path):
    from triton._C.libtriton import hcu,ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE,bundled_layout_price,unified_event_profile
    ctx=ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(ctx)
    nominal=json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    def run(shape,layout,axis=1,waves=1,enabled=True,combine="arith.addf",edit=None,inventory=False):
        profile=copy.deepcopy(nominal)
        profile["layout_opt_policy"]="unified-v2"
        profile["store_consumer_waves"]=False
        if enabled:profile["reduction_local_pricing"]=MODE
        else:profile.pop("reduction_local_pricing",None)
        if edit:edit(profile)
        dims=list(shape); result_dims=dims[:axis]+dims[axis+1:]
        ty="tensor<"+"x".join(map(str,dims))+"xf32, #lay>"
        res="tensor<"+"x".join(map(str,result_dims))+f"xf32, #ttg.slice<{{dim = {axis}, parent = #lay}}>>"
        source=f"""{layout}
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
 ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
 tt.func public @reduction() {{
   %v = arith.constant dense<2.0> : {ty}
   %r = "tt.reduce"(%v) <{{axis = {axis} : i32}}> ({{
   ^bb0(%a: f32, %b: f32):
     %sum = {combine} %a, %b : f32
     tt.reduce.return %sum : f32
   }}) : ({ty}) -> {res}
   tt.return
 }}
}}"""
        p=tmp_path/"case.ttgir";p.write_text(source)
        mod=ir.parse_mlir_module(str(p),ctx);mod.context=ctx
        assert mod.verify()
        text=mod.str_nodebug()
        context=json.dumps(dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",
                                grid=[1,1,1],launch_arity=3,arguments=[]))
        result=json.loads(hcu.score_early_layout(mod,context,STAGE,json.dumps(profile,separators=(",",":")),
                            [1,1,1],True,include_trace=not inventory,collect_price_keys=inventory))
        assert mod.str_nodebug()==text and not result.get("target_candidate_timings_used")
        return result
    return run

def row(result):
    assert result["score_available"],result.get("failure")
    v,=result["reduction_implementations"]
    return v

def test_linear_matches_blocked_geometry_and_price(score):
    prior=score((64,2),LINEAR,edit=lambda p:p.update(layout_opt_policy="unified-v1"))
    assert not prior["score_available"] and prior["failure"]==OLD_FAILURE
    legacy=score((64,2),LINEAR,enabled=False)
    assert not legacy["score_available"] and legacy["failure"]==OLD_FAILURE
    actual=score((64,2),LINEAR)
    r=row(actual)
    assert r["strategy"]=="hcu-wave-local-row-packets-v1"
    assert r["local_serial_combines"]==0 and r["register_packets_per_wave"]==2
    assert r["lanes_per_wave_group"]==2 and r["lane_stride"]==1
    assert r["simultaneous_rows_per_packet"]==32
    assert r["scratch_bytes"]==0 and r["barriers"]==0 and r["unique_waves"]==1
    assert r["services"]==[KEY] and "local_reduction_pricing" not in r
    blocked=score((64,2),BLOCKED)
    b=row(blocked)
    for k in ("register_packets_per_wave","simultaneous_rows_per_packet","services","barriers","scratch_bytes","local_serial_combines",
              "lanes_per_wave_group","lane_stride","unique_waves"):
        assert r[k]==b[k],(k,r,b)
    assert actual["predicted_kernel_time_ns"]==blocked["predicted_kernel_time_ns"]
    assert actual["service_graph"]==blocked["service_graph"]

@pytest.mark.parametrize("shape,layout,waves,rows,lanes",[
    ((16,4,8),linear([[0,0,2],[0,0,4]],[[0,1,0],[0,2,0],[1,0,0],[2,0,0],[4,0,0],[8,0,0]],[[0,0,1]]),2,4,4),
    ((64,2,64),linear([[0,0,4],[0,0,8],[16,0,0],[32,0,0]],[[0,1,0],[1,0,0],[2,0,0],[4,0,0],[0,0,1],[0,0,2]],[[0,0,16],[0,0,32],[8,0,0]]),8,16,2),
    ((64,2,64),linear([[0,0,4],[0,0,8],[0,0,16],[0,0,32],[32,0,0]],[[0,1,0],[1,0,0],[2,0,0],[4,0,0],[0,0,1],[0,0,2]],[[8,0,0],[16,0,0]]),4,32,2),
])
def test_separable_row_geometry_general_and_actual_replay(score,shape,layout,waves,rows,lanes):
    r=row(score(shape,layout,waves=waves))
    assert r["local_serial_combines"]==0 and r["register_packets_per_wave"]==rows
    assert r["lanes_per_wave_group"]==lanes and r["lane_stride"]==1
    assert r["simultaneous_rows_per_packet"]==64//lanes
    assert r["physical_waves"]==waves and r["unique_waves"]==1
    assert r["scratch_bytes"]==r["barriers"]==0
    assert r["services"]==[f"wave.reduce.arith.addf|f32|lanes={lanes}|stride=1|masked=0"]

@pytest.mark.parametrize("shape,layout,waves,combiner",[
    ((32,2),linear([[0,0]],LANE2,[]),1,"arith.addf"), # replica
    ((32,2),linear([[1,0]],LANE2,[]),1,"arith.addf"), # duplicated nonzero basis
    ((32,4),linear([],LANE2,[[0,2]]),2,"arith.addf"), # cross-wave
    ((64,2),LINEAR,1,"arith.maximumf"), # unproven reduction family
])
def test_no_geometry_no_current_reduction_price(score,shape,layout,waves,combiner):
    result=score(shape,layout,waves=waves,combine=combiner)
    assert not result["score_available"],result
    assert result["failure"]==OLD_FAILURE

def test_no_new_price_if_required_existing_components_missing(score):
    def remove(profile):
        profile["semantic_services"].pop(KEY,None)
        profile["semantic_services"].pop("arith.addf|tensor:f32,tensor:f32->tensor:f32",None)
    result=score((64,2),LINEAR,edit=remove)
    assert not result["score_available"] and "missing typed reduction component" in result["failure"]



def test_dialect_rejects_mixed_axis_linear_basis(score):
    mixed=linear([],[[1,1],[1,0],[2,0],[4,0],[8,0],[16,0]],[])
    with pytest.raises(RuntimeError,match="Parse MLIR file failed"):
        score((32,2),mixed)

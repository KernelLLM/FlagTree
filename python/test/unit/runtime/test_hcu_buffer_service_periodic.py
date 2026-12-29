"""Periodic store geometry should not hide a proved affine input read."""
import copy
import json
import pytest
from test_hcu_buffer_service_domain import native

@pytest.fixture
def periodic(native,tmp_path,request):
    hcu,ir,context,stage,nominal=native
    source="""
#blk = #ttg.blocked<{sizePerThread=[1],threadsPerWarp=[64],warpsPerCTA=[1],order=[0]}>
module attributes {"ttg.num-ctas"=1:i32,"ttg.num-warps"=1:i32,
                    ttg.target="hip:gfx936","ttg.threads-per-warp"=64:i32} {
  tt.func public @kernel(%inp: !tt.ptr<f32> {tt.divisibility=16:i32},
                         %out: !tt.ptr<f32> {tt.divisibility=16:i32}) {
    %r = tt.make_range {start=0:i32,end=64:i32} : tensor<64xi32,#blk>
    %pid = tt.get_program_id x : i32
    %c65 = arith.constant 65 : i32
    %start = arith.muli %pid, %c65 : i32
    %s = tt.splat %start : i32 -> tensor<64xi32,#blk>
    %oi = arith.addi %s, %r : tensor<64xi32,#blk>
    %active = arith.constant dense<true> : tensor<64xi1,#blk>
    %v = hcug.buffer_load %inp[%r], %active : tensor<64xf32,#blk>
    %limit = arith.constant dense<4> : tensor<64xi32,#blk>
    %outmask = arith.cmpi slt, %r, %limit : tensor<64xi32,#blk>
    hcug.buffer_store %v, %out[%oi], %outmask : tensor<64xf32,#blk>
    tt.return
  }
}
"""
    if getattr(request,"param",False):
        # Every signed intermediate is negative: 2*r-128 ranges [-128,-2].
        # Arithmetic shift by one, then +64, yields exactly r (0..63).
        # Independent read translation must construct signed i32 APInt
        # endpoints without asserting on the uint64 sign-extended encoding.
        source=source.replace("    %v = hcug.buffer_load %inp[%r]",
            """    %c2 = arith.constant dense<2> : tensor<64xi32,#blk>
    %c128 = arith.constant dense<128> : tensor<64xi32,#blk>
    %one = arith.constant dense<1> : tensor<64xi32,#blk>
    %c64 = arith.constant dense<64> : tensor<64xi32,#blk>
    %twice = arith.muli %r, %c2 : tensor<64xi32,#blk>
    %negative = arith.subi %twice, %c128 : tensor<64xi32,#blk>
    %signed = arith.shrsi %negative, %one : tensor<64xi32,#blk>
    %corrected = arith.addi %signed, %c64 : tensor<64xi32,#blk>
    %v = hcug.buffer_load %inp[%corrected]""")
    path=tmp_path/"periodic.ttgir";path.write_text(source)
    profile=copy.deepcopy(nominal)
    profile["layout_opt_policy"]="unified-v1"
    profile["periodic_memory_geometry"]=True
    profile["store_consumer_waves"]=False
    profile.pop("global_buffer_linear_pricing",None)
    ordinary=[dict(direction=d,lane_bytes=4,waves_per_cta=1,active_ctas_per_cu=1,packets=1,
                   lane_pattern="full",packet_order=o,issue_ns=7.,completion_ns=29.)
              for d in ("load","store") for o in ("wave-major","packet-major")]
    phase=[]
    for offset in (0,4,8,12):
        phase.append(dict(direction="store",lane_bytes=4,waves_per_cta=1,active_ctas_per_cu=1,packets=1,
            lane_pattern="full",packet_order="address-basis",wave_role="all",packets_per_stripe=1,
            issue_ns=7.,completion_ns=29.,
            address_basis=dict(lane_basis_bytes=[4,8,16,32,64,128],wave_basis_bytes=[],packet_basis_bytes=[],
                               origin_phase_bytes=offset)))
    static=[]
    for origin in (0,4,8,12):
        for normalized in (False,True):
            offsets=[(0 if normalized else origin)+4*i if i<4 else -1 for i in range(64)]
            if any(r["offsets"]==offsets for r in static):continue
            static.append(dict(direction="store",lane_bytes=4,waves_per_cta=1,packets=1,
                active_ctas_per_cu=1,offsets=offsets,wave_endpoints=[dict(issue_ns=7.,completion_ns=29.)]))
    profile["buffer_concurrency"]=dict(source="independent synthetic phase endpoints",cases=ordinary+phase,static_packet_cases=static)
    profile["global_buffer_linear_pricing"]="workload-v1"
    grid=[8,1,1]
    binding=dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",grid=grid,launch_arity=2,
                 arguments=[dict(index=0,kind="pointer",path=[0],
                     tensor=dict(element_bytes=4,shape=[64],strides=[1],base_allocation_bytes=256)),
                     dict(index=1,kind="pointer",path=[1],
                     tensor=dict(element_bytes=4,shape=[8*65],strides=[1],base_allocation_bytes=8*65*4))])
    def call(separation=False):
        doc=copy.deepcopy(binding)
        if separation:doc["storage_separation"]=[[0,1]]
        module=ir.parse_mlir_module(str(path),context)
        return json.loads(hcu.score_early_layout(module,json.dumps(doc),stage,
                    json.dumps(profile,separators=(",",":")),grid,True,include_trace=True))
    return call

def test_periodic_global_context_retains_read_address_proof(periodic):
    for separate in (False,True):
        r=periodic(separate)
        assert r["score_available"],r.get("failure")
        # The output's +65 f32 stride rotates the segment phase; entire
        # grid translation proof is false although input is invariant.
        assert not r["grid_memory_geometry_reuse_proved"]
        assert r.get("grid_memory_period_x")==4
        report=r["buffer_service_domain_diagnostics"]
        load,=[x for x in report["operations"] if x["direction"]=="load"]
        facts=load["cross_cta_read_reuse"]
        assert facts["equal_address_ctas_per_zero_stride_group"]==8
        assert facts["read_write_storage_isolation_proved"]==separate
        assert facts["logical_repeated_address_reference_bytes_within_groups"]==7*256
        assert not facts["hardware_cache_hits_claimed"]


@pytest.mark.parametrize("periodic",[True],indirect=True)
def test_negative_signed_shift_in_affine_address(periodic):
    for separate in (False,True):
        r=periodic(separate)
        assert r["score_available"],r.get("failure")
        assert not r["grid_memory_geometry_reuse_proved"]
        load,=[x for x in r["buffer_service_domain_diagnostics"]["operations"] if x["direction"]=="load"]
        facts=load["cross_cta_read_reuse"]
        assert load["primary_reference_bytes"]==8*256
        assert facts["equal_address_ctas_per_zero_stride_group"]==8
        assert facts["logical_repeated_address_reference_bytes_within_groups"]==7*256
        assert facts["read_write_storage_isolation_proved"]==separate

"""Native Buffer applicability facts with unchanged pricing."""
import copy
import json
import pytest

@pytest.fixture(scope="module")
def native():
    hcu=pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE,bundled_layout_price,unified_event_profile
    context=ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(context)
    nominal=json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    return hcu,ir,context,STAGE,nominal

@pytest.fixture
def run(native,tmp_path):
    hcu,ir,context,stage,nominal=native
    def call(*,packets=1,shift_y=0,separation=False,allocation=True,unified=True,force_existing_accounting=False):
        n=packets*64
        index=f"tensor<{n}xi32,#blk>"
        value=f"tensor<{n}xf32,#blk>"
        mask=f"tensor<{n}xi1,#blk>"
        source=f"""
#blk = #ttg.blocked<{{sizePerThread=[1],threadsPerWarp=[64],warpsPerCTA=[1],order=[0]}}>
module attributes {{"ttg.num-ctas"=1:i32,"ttg.num-warps"=1:i32,
                    ttg.target="hip:gfx936","ttg.threads-per-warp"=64:i32}} {{
  tt.func public @kernel(%inp: !tt.ptr<f32> {{tt.divisibility=16:i32}},
                         %out: !tt.ptr<f32> {{tt.divisibility=16:i32}}) {{
    %r = tt.make_range {{start=0:i32,end={n}:i32}} : {index}
    %x = tt.get_program_id x : i32
    %y = tt.get_program_id y : i32
    %dx = arith.constant {n} : i32
    %dy = arith.constant {4*n} : i32
    %dy_in = arith.constant {shift_y} : i32
    %base_in = arith.muli %y, %dy_in : i32
    %base_out_y = arith.muli %y, %dy : i32
    %base_out_x = arith.muli %x, %dx : i32
    %base_out = arith.addi %base_out_y, %base_out_x : i32
    %si = tt.splat %base_in : i32 -> {index}
    %so = tt.splat %base_out : i32 -> {index}
    %ii = arith.addi %si, %r : {index}
    %oi = arith.addi %so, %r : {index}
    %active = arith.constant dense<true> : {mask}
    %v = hcug.buffer_load %inp[%ii], %active : {value}
    hcug.buffer_store %v, %out[%oi], %active : {value}
    tt.return
  }}
}}
"""
        path=tmp_path/"reuse.ttgir"
        path.write_text(source)
        module=ir.parse_mlir_module(str(path),context)
        profile=copy.deepcopy(nominal)
        profile["store_consumer_waves"]=False
        if unified:
            profile["layout_opt_policy"]="unified-v1"
        else:
            profile.pop("layout_opt_policy",None)
        if force_existing_accounting:
            profile["account_grid_invariant_buffer_device_service_once"]=True
        profile.pop("global_buffer_linear_pricing",None)
        profile["buffer_concurrency"]=dict(source="independent synthetic reference",
            cases=[dict(direction=d,lane_bytes=4,waves_per_cta=1,active_ctas_per_cu=1,
                        packets=packets,lane_pattern="full",packet_order=o,
                        issue_ns=7.*packets,completion_ns=29.*packets)
                   for d in ("load","store") for o in ("wave-major","packet-major")])
        inp=dict(element_bytes=4,shape=[n+2*shift_y],strides=[1])
        out=dict(element_bytes=4,shape=[12*n],strides=[1],base_allocation_bytes=48*n)
        if allocation:inp["base_allocation_bytes"]=4*(n+2*shift_y)
        grid=[4,3,1]
        binding=dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",
                     grid=grid,launch_arity=2,
                     arguments=[dict(index=0,kind="pointer",path=[0],tensor=inp),
                                dict(index=1,kind="pointer",path=[1],tensor=out)])
        if separation:binding["storage_separation"]=[[0,1]]
        return json.loads(hcu.score_early_layout(module,json.dumps(binding),stage,
                          json.dumps(profile,separators=(",",":")),grid,True,include_trace=True))
    return call

def inspect(result):
    assert result["score_available"],result.get("failure")
    report=result["buffer_service_domain_diagnostics"]
    assert report["diagnostic_only"] and not report["score_changed"]
    assert report["target_candidate_timings_used"] is False
    load,=[r for r in report["operations"] if r["direction"]=="load"]
    store,=[r for r in report["operations"] if r["direction"]=="store"]
    return report,load,store

def test_partial_axis_invariance_without_storage_isolation(run):
    no=run(shift_y=64)
    yes=run(shift_y=64,separation=True)
    r,load,store=inspect(no)
    rr,isolated,_=inspect(yes)
    assert load["primary_reference_bytes"]==12*64*4
    reuse=load["cross_cta_read_reuse"]
    assert reuse["equal_address_ctas_per_zero_stride_group"]==4
    assert reuse["translation_groups"]==3 and reuse["distinct_group_intervals_disjoint_proved"]
    assert reuse["logical_repeated_address_reference_bytes_within_groups"]==9*64*4
    assert not reuse["read_write_storage_isolation_proved"]
    assert not reuse["content_reuse_permitted_by_write_isolation"]
    assert isolated["cross_cta_read_reuse"]["read_write_storage_isolation_proved"]
    assert isolated["cross_cta_read_reuse"]["content_reuse_permitted_by_write_isolation"]
    assert "cross-cta-equal-address-groups-write-isolation-unproved" in r["warnings"]
    assert "cross-cta-equal-address-groups-cache-supply-unvalidated" in rr["warnings"]
    assert not reuse["hardware_cache_hits_claimed"] and not reuse["cache_supply_price_qualified"]
    assert store["cross_cta_read_reuse"]["status"]=="not-a-read"
    assert no["predicted_kernel_time_ns"]==yes["predicted_kernel_time_ns"]
    assert no["service_graph"]==yes["service_graph"]
    assert no["schedule"]==yes["schedule"]
    assert no.get("deployment_ineligible_reasons")==yes.get("deployment_ineligible_reasons")

def test_invariant_and_overlapping_translation_scopes(run):
    _,all_read,_=inspect(run(separation=True))
    facts=all_read["cross_cta_read_reuse"]
    assert facts["equal_address_ctas_per_zero_stride_group"]==12 and facts["translation_groups"]==1
    _,partial,_=inspect(run(shift_y=32,separation=True))
    facts=partial["cross_cta_read_reuse"]
    assert facts["equal_address_ctas_per_zero_stride_group"]==4
    assert facts["additional_cross_group_overlap_unknown"]
    assert not facts["distinct_group_intervals_disjoint_proved"]

def test_missing_allocation_proof_and_legacy_default(run):
    r,read,_=inspect(run(allocation=False))
    assert r["geometry_translation_proved"]
    assert read["cross_cta_read_reuse"]["status"]=="unproved-address-reuse"
    assert "logical_repeated_address_reference_bytes_within_groups" not in read["cross_cta_read_reuse"]
    legacy=run(unified=False)
    assert legacy["score_available"]
    assert "buffer_service_domain_diagnostics" not in legacy

def test_multi_packet_read_wait_configuration_unknown(run):
    r,read,_=inspect(run(packets=2,separation=True))
    wait=read["packet_wait"]
    assert wait["packets_per_wave_batch_min"]==wait["packets_per_wave_batch_max"]==2
    assert wait["multi_packet_wave_batches"]==read["wave_batches"]
    assert wait["whole_result_wave_batches"]==read["wave_batches"]
    assert wait["uniform_packet_progress_wave_batches"]==0
    assert not wait["backend_wait_groups_known"] and not wait["packet_timing_measured"]
    assert "multi-packet-backend-wait-groups-unmeasured" in r["warnings"]

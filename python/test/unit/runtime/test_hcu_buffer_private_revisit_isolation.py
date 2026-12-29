"""A weak affine address diagnosis must never enable private revisit pricing."""
import copy
import json
import pytest
from test_hcu_buffer_service_domain import native

@pytest.mark.parametrize("force_legacy_trigger",[False,True])
def test_two_private_read_phases_require_write_storage_isolation(native,tmp_path,force_legacy_trigger):
    hcu,ir,context,stage,nominal=native
    source="""
#blk = #ttg.blocked<{sizePerThread=[1],threadsPerWarp=[64],warpsPerCTA=[1],order=[0]}>
module attributes {"ttg.num-ctas"=1:i32,"ttg.num-warps"=1:i32,
                    ttg.target="hip:gfx936","ttg.threads-per-warp"=64:i32} {
  tt.func public @kernel(%inp: !tt.ptr<f32> {tt.divisibility=16:i32},
                         %out: !tt.ptr<f32> {tt.divisibility=16:i32}) {
    %r = tt.make_range {start=0:i32,end=64:i32} : tensor<64xi32,#blk>
    %x = tt.get_program_id x : i32
    %y = tt.get_program_id y : i32
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c4 = arith.constant 4 : i32
    %c64 = arith.constant 64 : i32
    %c128 = arith.constant 128 : i32
    %zero = arith.constant dense<0.0> : tensor<64xf32,#blk>
    %active = arith.constant dense<true> : tensor<64xi1,#blk>
    %row = arith.muli %y, %c4 : i32
    %cta = arith.addi %x, %row : i32
    %base = arith.muli %cta, %c128 : i32
    %a = scf.for %k = %c0 to %c2 step %c1 iter_args(%acc=%zero) -> (tensor<64xf32,#blk>)  : i32 {
      %offset = arith.muli %k, %c64 : i32
      %start = arith.addi %base, %offset : i32
      %sp = tt.splat %start : i32 -> tensor<64xi32,#blk>
      %idx = arith.addi %sp, %r : tensor<64xi32,#blk>
      %v = hcug.buffer_load %inp[%idx], %active : tensor<64xf32,#blk>
      %next = arith.addf %acc, %v : tensor<64xf32,#blk>
      scf.yield %next : tensor<64xf32,#blk>
    }
    %b = scf.for %k = %c0 to %c2 step %c1 iter_args(%acc=%a) -> (tensor<64xf32,#blk>)  : i32 {
      %offset = arith.muli %k, %c64 : i32
      %start = arith.addi %base, %offset : i32
      %sp = tt.splat %start : i32 -> tensor<64xi32,#blk>
      %idx = arith.addi %sp, %r : tensor<64xi32,#blk>
      %v = hcug.buffer_load %inp[%idx], %active : tensor<64xf32,#blk>
      %next = arith.addf %acc, %v : tensor<64xf32,#blk>
      scf.yield %next : tensor<64xf32,#blk>
    }
    %outbase = arith.muli %cta, %c64 : i32
    %osp = tt.splat %outbase : i32 -> tensor<64xi32,#blk>
    %oi = arith.addi %osp, %r : tensor<64xi32,#blk>
    hcug.buffer_store %b, %out[%oi], %active : tensor<64xf32,#blk>
    tt.return
  }
}
"""
    path=tmp_path/"revisit.ttgir";path.write_text(source)
    module=ir.parse_mlir_module(str(path),context)
    profile=copy.deepcopy(nominal)
    profile["layout_opt_policy"]="unified-v1"
    profile["store_consumer_waves"]=False
    profile.pop("global_buffer_linear_pricing",None)
    profile["buffer_concurrency"]=dict(source="synthetic endpoint",
        cases=[dict(direction=d,lane_bytes=4,waves_per_cta=1,active_ctas_per_cu=1,packets=1,
                    lane_pattern="full",packet_order=o,issue_ns=7.,completion_ns=29.)
               for d in ("load","store") for o in ("wave-major","packet-major")])
    profile["private_buffer_revisit_device_service"]=dict(source="synthetic isolation regression",
        cases=[dict(grid_ctas=12,warps=1,lane_bytes=4,private_bytes=512,saved_device_fraction=0.5)])
    # This existing flag forces the v1 binary's executed set to populate.
    # No read is cross-CTA invariant, so the original invariant service
    # counterfactual must remain zero in either storage binding.
    if force_legacy_trigger:
        profile["account_grid_invariant_buffer_device_service_once"]=True
    grid=[4,3,1]
    def call(separation):
        doc=dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",grid=grid,launch_arity=2,
                 arguments=[dict(index=0,kind="pointer",path=[0],
                                 tensor=dict(element_bytes=4,shape=[12*128],strides=[1],base_allocation_bytes=12*128*4)),
                            dict(index=1,kind="pointer",path=[1],
                                 tensor=dict(element_bytes=4,shape=[12*64],strides=[1],base_allocation_bytes=12*64*4))])
        if separation:doc["storage_separation"]=[[0,1]]
        return json.loads(hcu.score_early_layout(module,json.dumps(doc),stage,
                         json.dumps(profile,separators=(",",":")),grid,True))
    no,yes=call(False),call(True)
    for r in (no,yes):
        assert r["score_available"],r.get("failure")
        if force_legacy_trigger:
            assert r["grid_invariant_buffer_counterfactual"]["device_bytes_removed"]==0
    n=no["private_buffer_revisit_counterfactual"]
    y=yes["private_buffer_revisit_counterfactual"]
    print("unisolated",n,"isolated",y)
    assert n["matched_read_instances_per_cta"]==0 and n["removed_device_bytes"]==0
    assert y["matched_read_instances_per_cta"]==2 and y["eligible_device_bytes"]>0
    assert y["removed_device_bytes"]==y["eligible_device_bytes"]*0.5
    weak=[u["cross_cta_read_reuse"] for u in no["buffer_service_domain_diagnostics"]["operations"] if u["direction"]=="load"]
    assert len(weak)==2 and all(v["status"]=="proved-affine-read-address-translation" and
       not v["read_write_storage_isolation_proved"] for v in weak)

"""Prove lane and register ownership before pricing a sliced reduction."""
import pytest

from test_hcu_layout_control_flow_reduction import score, MODE


def slice_layout(size, threads, warps):
    return f"""#parent = #ttg.blocked<{{sizePerThread = {list(size)}, threadsPerWarp = {list(threads)},
                          warpsPerCTA = {list(warps)}, order = [1, 0]}}>
#slice = #ttg.slice<{{dim = 1, parent = #parent}}>"""


def reduce_body(n, combine="arith.addf"):
    return f"""
    %v = arith.constant dense<2.0> : tensor<{n}xf32, #slice>
    %r = "tt.reduce"(%v) <{{axis = 0 : i32}}> ({{
    ^bb0(%a: f32, %b: f32):
      %sum = {combine} %a, %b : f32
      tt.reduce.return %sum : f32
    }}) : (tensor<{n}xf32, #slice>) -> f32"""


def no_lds(row):
    assert row["scratch_bytes"] == 0
    assert row["barriers"] == 0
    assert row["unique_waves"] == 1
    assert "wave_lds_batches" not in row


@pytest.mark.parametrize("n,size,threads,warps",[
    (8,(1,8),(1,64),(1,1)),
    (16,(4,4),(1,64),(1,4)),
])
def test_slice_rank_one_register_fold(score,n,size,threads,warps):
    layout=slice_layout(size,threads,warps)
    old=score(reduce_body(n),layout,waves=warps[0]*warps[1],mode=None)
    assert not old["score_available"] and "blocked encoding" in old["failure"]
    result=score(reduce_body(n),layout,waves=warps[0]*warps[1])
    assert result["score_available"],result.get("failure")
    row,=result["reduction_implementations"]
    no_lds(row)
    assert row["local_serial_combines"]==n-1
    quote=row["slice_scalar_warp_local"]
    assert quote["route"]=="slice-register-fold"
    assert quote["logical_axis_elements"]==n and quote["register_values_per_lane"]==n
    assert quote["unique_lanes"]==1 and quote["physical_waves"]==warps[0]*warps[1]
    assert quote["register_lane_coverage_proved"] and quote["warp_replica_coverage_proved"]
    assert not quote["new_price_added"] and not quote["component_price_used"]
    labels=[t["label"]for t in result["service_graph"]["tasks"]]
    assert sum(":reduce"in x and ":local"in x for x in labels)==(n-1)*warps[0]*warps[1]
    assert not any(":reduce"in x and ("barrier"in x or "partial-store"in x) for x in labels)


@pytest.mark.parametrize("n,size,threads,warps,lanes,stride,local,steps",[
    (8,(4,8),(2,32),(1,1),2,32,3,[32]),
    (16,(4,2),(4,16),(1,2),4,16,3,[32,16]),
    (8,(1,2),(8,8),(1,4),8,8,0,[32,16,8]),
])
def test_slice_rank_one_interleaved_components(score,n,size,threads,warps,lanes,stride,local,steps):
    key=f"wave.reduce.arith.addf|f32|lanes={lanes}|stride={stride}|masked=0"
    remove=lambda p:p["semantic_services"].pop(key,None)
    result=score(reduce_body(n),slice_layout(size,threads,warps),waves=warps[0]*warps[1],edit=remove)
    assert result["score_available"],result.get("failure")
    row,=result["reduction_implementations"];no_lds(row)
    assert row["local_serial_combines"]==local and row["lane_stride"]==stride
    quote=row["slice_scalar_warp_local"]
    assert quote["route"]=="slice-warp-xor" and quote["unique_lanes"]==lanes
    assert quote["logical_axis_elements"]==n and quote["register_values_per_lane"]==local+1
    assert quote["component_price_used"]
    components=row["local_reduction_pricing"]
    assert [x["xor"]for x in components["xor_steps"]]==steps
    assert components["fields_per_group"]==1
    labels=[t["label"]for t in result["service_graph"]["tasks"]]
    assert sum(":reduce"in x and x.endswith(":ds_bpermute")for x in labels)==warps[0]*warps[1]
    assert not any(":reduce"in x and ("barrier"in x or "partial-store"in x)for x in labels)


def test_slice_exact_wave_composite_precedes_component(score):
    key="wave.reduce.arith.addf|f32|lanes=2|stride=32|masked=0"
    def exact(p):
        p["semantic_services"][key]=dict(latency_ns=5.,rate_elements_per_ns_cu=10.,pipeline="valu",
                                          source="synthetic contract test",status="measured")
    result=score(reduce_body(8),slice_layout((4,8),(2,32),(1,1)),edit=exact)
    assert result["score_available"],result.get("failure")
    row,=result["reduction_implementations"];no_lds(row)
    assert key in row["services"] and "local_reduction_pricing"not in row
    assert not row["slice_scalar_warp_local"]["component_price_used"]


def test_unproved_mixed_cross_wave_and_other_combiner_still_gap(score):
    mixed=score(reduce_body(8),slice_layout((2,4),(2,32),(2,1)),waves=2)
    assert not mixed["score_available"]
    assert "unit lane stride"in mixed["failure"] or "canonical partial"in mixed["failure"]
    other=score(reduce_body(8,"arith.maxnumf"),slice_layout((1,8),(1,64),(1,1)))
    assert not other["score_available"] and "canonical partial"in other["failure"]

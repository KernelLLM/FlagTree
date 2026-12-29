"""CPU-only opt-in LDS geometry audit; independent from its pricing."""
import json

import pytest


def scores(tmp_path,waves=4,extent=1024,source_size=1,dest_size=4,rank2=False,split=False,aliased=False):
    hcu=pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE,bundled_layout_price,unified_event_profile

    ctx=ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(ctx)
    if rank2:
        cta_source = [2,2] if split else [1,4]
        src=f"sizePerThread = [4, 1], threadsPerWarp = [16, 4], warpsPerCTA = {cta_source}, order = [0, 1]"
        dst="sizePerThread = [4, 1], threadsPerWarp = [16, 4], warpsPerCTA = [4, 1], order = [0, 1]"
        shape="128x32" if aliased else "256x16"
        value=f"arith.constant dense<1> : tensor<{shape}xi32, #src>"
    else:
        src=f"sizePerThread = [{source_size}], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]"
        dst=f"sizePerThread = [{dest_size}], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]"
        shape=str(extent)
        value=f"tt.make_range {{start = 0 : i32, end = {extent} : i32}} : tensor<{shape}xi32, #src>"
    text=f"""
#src = #ttg.blocked<{{{src}}}>
#dst = #ttg.blocked<{{{dst}}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
                   ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
    tt.func public @kernel() {{
        %r = {value}
        %s = ttg.convert_layout %r : tensor<{shape}xi32, #src> -> tensor<{shape}xi32, #dst>
        %g = arith.addi %s, %s : tensor<{shape}xi32, #dst>
        tt.return
    }}
}}"""
    path=tmp_path/"phase.ttgir"
    path.write_text(text)
    module=ir.parse_mlir_module(str(path),ctx)
    assert module.verify()
    profile=json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    binding=dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",
                 grid=[1,1,1],launch_arity=3,arguments=[])
    outputs=[]
    for diagnostic in (False,True):
        if diagnostic:
            profile["layout_exchange_capacity_accounting"]="legacy"
        report=json.loads(hcu.score_early_layout(module,json.dumps(binding),STAGE,
             json.dumps(profile,separators=(",",":")),[1,1,1],True,include_trace=True))
        outputs.append(report)
    return outputs


@pytest.mark.parametrize("waves,extent,source_size,dest_size,rank2,split",[
    (2,512,1,4,False,False),(4,1024,1,4,False,False),(4,1024,4,1,False,False),
    (4,4096,4,4,True,False),(4,4096,4,4,True,True)])
def test_phase_geometry_is_opt_in_and_does_not_replace_legacy_prices(tmp_path,waves,extent,source_size,dest_size,rank2,split):
    old,new=scores(tmp_path,waves,extent,source_size,dest_size,rank2,split)
    assert old.get("score_available"),old.get("failure")
    assert new.get("score_available"),new.get("failure")
    assert old["predicted_kernel_time_ns"]==new["predicted_kernel_time_ns"]
    assert "layout_exchange_capacity_accounting" not in old
    assert old["semantic_coverage"]==new["semantic_coverage"]
    old_row,=old["layout_exchange"]["operations"]
    new_row,=new["layout_exchange"]["operations"]
    assert old_row["route"]==new_row["route"]=="swizzled_lds"
    assert old_row["scratch_bytes"]==new_row["scratch_bytes"]
    assert old_row["repetitions"]==new_row["repetitions"]
    for direction in ("read","write"):
        assert "phase_geometry" not in old_row[direction]
        g=new_row[direction]["phase_geometry"]
        assert g["available"],g.get("reason")
        assert g["direction"]==direction
        assert g["physical_waves"]==waves
        assert g["lane_bytes"]==(16 if rank2 else 4)
        assert g["issued_lane_packets"]==64*waves*g["packets_per_wave"]
        assert g["issued_lane_bytes"]==g["issued_lane_packets"]*g["lane_bytes"]
        assert g["unique_word_addresses_cta"]*4==extent*4/new_row["repetitions"]
        assert g["duplicate_lane_packet_addresses"]==0
        assert not g["physical_phase_proved"] and not g["hardware_time_or_rate_claimed"]
        assert g["already_weighted_by_phase_rounds"]
        expected_models=2 if g["lane_bytes"]==16 else 1
        assert len(g["candidate_phase_models"])==expected_models
        assert g["preferred_diagnostic_model"]==(
            "amd_mi_b128_read_noncontiguous" if direction=="read" and g["lane_bytes"]==16
            else "contiguous_lane_groups")
        for model in g["candidate_phase_models"]:
            hist={int(k):v for k,v in model["rounds_histogram"].items()}
            assert sum(hist.values())==model["nonempty_phases"]
            assert model["nonempty_phases"]==waves*g["packets_per_wave"]*64//(32//(g["lane_bytes"]//4))
            assert max(hist)==model["max_distinct_words_per_bank_per_phase"]
            assert sum(k*v for k,v in hist.items())==model["sum_max_distinct_words_per_bank_per_phase"]
            assert model["sum_max_distinct_words_per_bank_per_phase"]<=model["sum_distinct_word_visits"]
            assert model["sum_distinct_word_visits"]==g["issued_lane_bytes"]//4
        assert old_row[direction]["bank_rounds"]==new_row[direction]["bank_rounds"]

def test_distinct_cta_words_do_not_suppress_issued_replica_lanes(tmp_path):
    old,new=scores(tmp_path,waves=4,extent=4096,rank2=True,aliased=True)
    assert old.get("score_available"),old.get("failure")
    assert new.get("score_available"),new.get("failure")
    assert old["predicted_kernel_time_ns"]==new["predicted_kernel_time_ns"]
    row,=new["layout_exchange"]["operations"]
    read=row["read"]["phase_geometry"]
    write=row["write"]["phase_geometry"]
    assert read["available"] and write["available"]
    assert read["lane_bytes"]==write["lane_bytes"]==16
    assert read["unique_word_addresses_cta"]==write["unique_word_addresses_cta"]==4096//row["repetitions"]
    assert read["issued_lane_bytes"]>read["unique_word_addresses_cta"]*4
    assert write["issued_lane_bytes"]==write["unique_word_addresses_cta"]*4
    assert not read["lane_owner_reduction_claimed"]

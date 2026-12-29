"""CPU-only tests for explicit conditional launch-argument marginal scenarios."""
import copy
import json

import pytest


@pytest.fixture
def run(tmp_path):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import (
        STAGE, bundled_layout_price, unified_event_profile,
    )

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    nominal = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    nominal["layout_opt_policy"] = "unified-v1"
    nominal["store_consumer_waves"] = False
    nominal["semantic_services"].pop("tt.get_num_programs|->scalar:i32", None)

    def score(body, *, waves=1, mode=True, grid=(1, 1, 1), inventory=False,
              bad_endpoint=False, assume=True, trace=True, exact=False):
        source = f'''
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64],
                         warpsPerCTA = [{waves}], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @kernel(%argument: i32) {{
        {body}
        tt.return
  }}
}}
'''
        path = tmp_path / "launch_argument.ttgir"
        path.write_text(source)
        parsed = ir.parse_mlir_module(str(path), context)
        assert parsed.verify()
        profile = copy.deepcopy(nominal)
        profile["semantic_services"]["arith.addi|scalar:i32,scalar:i32->scalar:i32"] = dict(
            pipeline="scalar_alu", latency_ns=1., rate_elements_per_ns_cu=64.,
            status="measured", source="synthetic test only")
        if exact:
            profile["semantic_services"]["tt.get_num_programs|->scalar:i32"] = dict(
                pipeline="scalar_alu", latency_ns=3., rate_elements_per_ns_cu=64.,
                status="measured", source="synthetic test only")
        if mode:
            profile["launch_argument_pricing"] = dict(
                scenario="warm-joint-low-v1", status="assumption", source="synthetic test only",
                completion_ns=12.)
            if bad_endpoint:
                profile["launch_argument_pricing"]["completion_ns"] = 0
        binding = dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                       grid=list(grid), launch_arity=3,
                       arguments=[dict(index=0, path=[0], kind="integer", value=7,
                                       bits=32, unsigned=False)])
        actual = json.loads(hcu.score_early_layout(
            parsed, json.dumps(binding), STAGE, json.dumps(profile, separators=(",", ":")), list(grid), assume,
            include_trace=trace and not inventory, collect_price_keys=inventory,
            price_binding_budget=128 if inventory else 0))
        assert not actual.get("target_candidate_timings_used")
        return actual

    return score


SINGLE = '''%x = tt.get_num_programs y : i32
%sum = arith.addi %x, %argument : i32
%other = arith.addi %sum, %x : i32'''

SAME_AXIS = '''%x = tt.get_num_programs y : i32
%sum = arith.addi %x, %argument : i32
%y = tt.get_num_programs y : i32
%other = arith.addi %sum, %y : i32'''


@pytest.mark.parametrize("waves", [1, 2, 4])
def test_launch_argument_reuses_ssa_and_same_axis(run, waves):
    old = run(SINGLE, waves=waves, mode=False)
    assert not old.get("score_available"), old
    assert "launch_argument_pricing" not in old
    single = run(SINGLE, waves=waves)
    duplicate = run(SAME_AXIS, waves=waves)
    for result in (single, duplicate):
        assert result.get("score_available"), result.get("failure")
        quote = result["launch_argument_pricing"]
        assert quote["applicable"]
        assert not quote["deployment_eligible"] and not quote["hard_physical_rejection"]
        assert not quote["ordinary_joint_wait_proved"] and not quote["cold_entry_cache_proved"]
        assert quote["source_packets_per_potential_consumer_wave"] == 1
        assert quote["modeled_implicit_wave_packets"] == waves
        assert quote["conditional_completion_ns"] == 12.
        assert quote["width_independent_marginal_scenario"]
        assert not quote["separate_issue_service_charged"]
    assert single["launch_argument_pricing"]["static_read_ops"] == 1
    assert duplicate["launch_argument_pricing"]["static_read_ops"] == 2
    assert duplicate["launch_argument_pricing"]["same_axis_forwarded_instances"] == 1
    assert single["predicted_kernel_time_ns"] == pytest.approx(duplicate["predicted_kernel_time_ns"])


def test_launch_argument_unsupported_scope_preserves_gap(run):
    other_axis = SAME_AXIS.replace("%y = tt.get_num_programs y", "%y = tt.get_num_programs x")
    report = run(other_axis)
    assert not report.get("score_available")
    assert not report["launch_argument_pricing"]["applicable"]
    assert "multi-axis" in report["launch_argument_pricing"]["reason"]
    report = run(SINGLE, grid=(81, 1, 1))
    assert not report.get("score_available")
    assert "one CTA per CU" in report["launch_argument_pricing"]["reason"]


def test_launch_argument_profile_rejects_invalid_endpoint(run):
    report = run(SINGLE, bad_endpoint=True)
    assert not report.get("score_available")
    assert "invalid launch argument warm joint calibration" in report.get("failure", "")



def test_launch_argument_single_round_template_packet_count(run):
    explicit = run(SAME_AXIS, waves=2, grid=(3, 8, 1), trace=True)
    cloned = run(SAME_AXIS, waves=2, grid=(3, 8, 1), trace=False)
    for result in (explicit, cloned):
        assert result.get("score_available"), result.get("failure")
        quote = result["launch_argument_pricing"]
        assert quote["modeled_implicit_wave_packets"] == 48
        assert quote["same_axis_forwarded_instances"] == 24
    assert explicit["predicted_kernel_time_ns"] == pytest.approx(cloned["predicted_kernel_time_ns"])


def test_typed_launch_price_has_priority(run):
    ordinary = run(SINGLE, exact=True, mode=False)
    enabled = run(SINGLE, exact=True)
    for result in (ordinary, enabled):
        assert result.get("score_available"), result.get("failure")
        assert "launch_argument_pricing" not in result
    assert ordinary["predicted_kernel_time_ns"] == enabled["predicted_kernel_time_ns"]


def test_inventory_does_not_charge_same_axis_forwarding_twice(run):
    inv = run(SAME_AXIS, inventory=True)["price_key_inventory"]
    reads = [item for item in inv["lookups"] if item["table"] == "launch_argument_pricing"]
    assert len(reads) == 2
    assert {item["keys"][0]["same_axis_forwarded"] for item in reads} == {True, False}
    for item in reads:
        alias = item["keys"][0]["same_axis_forwarded"]
        assert item["witness"]["same_axis_forwarded"] is alias
        assert item["witness"]["source_packets_per_potential_wave"] == int(not alias)

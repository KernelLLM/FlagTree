"""CPU-only row LDS accounting scenarios and exact legacy task preservation."""
import copy
import json
import re

import pytest

POLICIES = ("legacy", "wave-only", "width4-no-conflict-legacy-proxy")


def evaluate(tmp_path, waves, lanes, shape, policy):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    rows, cols = shape
    ty = f"tensor<{rows}x{cols}xf32, #blocked>"
    result = f"tensor<{rows}xf32, #ttg.slice<{{dim = 1, parent = #blocked}}>>"
    source = f"""
#blocked = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = {list(lanes)},
                            warpsPerCTA = [1, {waves}], order = [1, 0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
                   ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @kernel() {{
    %v = arith.constant dense<2.0> : {ty}
    %r = "tt.reduce"(%v) <{{axis = 1 : i32}}> ({{
    ^bb0(%lhs: f32, %rhs: f32):
      %sum = arith.addf %lhs, %rhs : f32
      tt.reduce.return %sum : f32
    }}) : ({ty}) -> {result}
    tt.return
  }}
}}"""
    path = tmp_path / "row.ttgir"
    path.write_text(source)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    assert module.verify()
    profile = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    assert profile["row_reduction"]["cross_wave"] is True
    profile["store_consumer_waves"] = False
    if policy is not None:
        profile["layout_exchange_capacity_accounting"] = policy
    else:
        profile.pop("layout_exchange_capacity_accounting", None)
    binding = dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                   grid=[1, 1, 1], launch_arity=3, arguments=[])
    report = json.loads(hcu.score_early_layout(module, json.dumps(binding), STAGE,
        json.dumps(profile, separators=(",", ":")), [1, 1, 1], True, include_trace=True))
    assert report["score_available"], report.get("failure")
    assert not report.get("target_candidate_timings_used")
    return report, profile


def wave_tasks(report):
    return [task for task in report["service_graph"]["tasks"] if ":reduce" in task["label"]]


def without_shared(tasks):
    return [dict(task, services=[service for service in task["services"]
                                if not service["resource"].endswith(":shared")])
            for task in tasks]


def shared_demand(tasks):
    return sum(s["duration_ns"] for t in tasks for s in t["services"]
               if s["resource"].endswith(":shared"))


@pytest.mark.parametrize("waves,lanes,shape,conflict", [
    (2, (1,64), (32,128), False),
    (8, (32,2), (32,16), True),
])
def test_shared_scenario_preserves_row_issue_return_merge_and_barriers(tmp_path, waves, lanes, shape, conflict):
    old, profile = evaluate(tmp_path, waves, lanes, shape, None)
    by_policy = {mode:evaluate(tmp_path, waves, lanes, shape, mode)[0] for mode in POLICIES}
    legacy = by_policy["legacy"]
    assert "row_reduction_capacity_accounting" not in old
    for field in ("predicted_kernel_time_ns", "resource_demand_lower_bound_ns",
                  "critical_path_lower_bound_ns", "service_task_count", "semantic_coverage",
                  "service_graph", "schedule"):
        assert old[field] == legacy[field], field
    original_tasks = wave_tasks(legacy)
    assert original_tasks
    assert len([task for task in original_tasks if re.search(r":barrier[12]$", task["label"])]) == 2
    reductions = legacy["reduction_implementations"]
    assert len(reductions) == 1 and reductions[0]["strategy"] == "hcu-cta-row-packets-lds-v1"
    assert reductions[0]["barriers"] == 2
    batch_count = 0
    saw_conflict = False
    positive_phases = set()
    for wave in reductions[0]["wave_lds_batches"]:
        for phase, batches in wave.items():
            for batch in batches:
                words = batch["transferred_words"]
                if not words:
                    assert batch["active_lanes"] == batch["bank_rounds"] == 0
                else:
                    batch_count += 1
                    positive_phases.add(phase)
                    assert 0 < words <= batch["active_lanes"] <= 64
                    assert 1 <= batch["nonempty_half_wave_phases"] <= 2
                    assert batch["bank_rounds"] <= batch["sum_logical_bank_rounds"] <= words
                    saw_conflict |= batch["bank_rounds"] > 1
    assert positive_phases == {"partial_store", "partial_read", "merged_store", "result_read"}
    assert saw_conflict is conflict
    assert batch_count > 0

    bw = profile["hardware_profile"]["parameters"]["shared_bandwidth"]["value"]
    for mode, report in by_policy.items():
        rows = report["row_reduction_capacity_accounting"]
        assert rows["shared_configuration"] == "layout_exchange_capacity_accounting"
        assert rows["policy"] == report["layout_exchange_capacity_accounting"]["policy"] == mode
        assert rows["hardware_capacity_bound_claimed"] is False
        assert rows["unpriced_capacity_is_unknown"] is True
        assert rows["wave_issue_return_and_order_preserved"] and rows["barriers_and_merge_preserved"]
        assert sum(row["wave_batches"] for row in rows["geometries"]) == batch_count
        assert report["service_task_count"] == legacy["service_task_count"]
        assert report["reduction_implementations"] == reductions
        tasks = wave_tasks(report)
        assert without_shared(tasks) == without_shared(original_tasks)
        for row in rows["geometries"]:
            active = row["active_lanes_per_wave_batch"]
            distinct = row["distinct_half_wave_words_per_wave_batch"]
            phases = row["nonempty_half_wave_phases_per_batch"]
            rounds = row["max_logical_bank_rounds"]
            repeats = row["wave_batches"]
            proxy = active == distinct == 64 and phases == 2 and rounds == 1
            charged = mode == "legacy" or (mode == "width4-no-conflict-legacy-proxy" and proxy)
            assert row["charged_cu_capacity"] is charged
            assert row["issued_lane_bytes"] == 4*active*repeats
            assert row["distinct_half_wave_word_bytes"] == 4*distinct*repeats
            assert row["legacy_charge_bytes_equivalent"] == 4*distinct*rounds*repeats
        expected = sum(row["legacy_charge_bytes_equivalent"] for row in rows["geometries"]
                       if row["charged_cu_capacity"])/bw
        assert shared_demand(tasks) == pytest.approx(expected)
        if mode != "legacy":
            assert "layout-exchange-cu-capacity-sensitivity-unvalidated" in report["deployment_ineligible_reasons"]

    proxy = by_policy["width4-no-conflict-legacy-proxy"]["row_reduction_capacity_accounting"]
    charged_phases = {row["phase"] for row in proxy["geometries"] if row["charged_cu_capacity"]}
    assert charged_phases == {"partial_read"}
    assert 0 < shared_demand(wave_tasks(by_policy["width4-no-conflict-legacy-proxy"])) < shared_demand(original_tasks)
    assert shared_demand(wave_tasks(by_policy["wave-only"])) == 0

    from triton.backends.hcu.layout_opt.core.receipts import service_receipt
    raw = {"row_reduction_capacity_accounting":copy.deepcopy(proxy)}
    compact = service_receipt(raw, {}, profile_sha="p", context_sha="c", input_sha="i")
    assert compact["row_reduction_capacity"]["unpriced_capacity_is_unknown"]
    assert compact["row_reduction_capacity"]["wave_batches"] == batch_count
    omitted = sum(row["wave_batches"] for row in proxy["geometries"] if not row["charged_cu_capacity"])
    assert compact["row_reduction_capacity"]["omitted_extra_cu_capacity_wave_batches"] == omitted > 0
    invalid = copy.deepcopy(raw)
    invalid["row_reduction_capacity_accounting"]["geometries"][0]["charged_cu_capacity"] ^= True
    with pytest.raises(ValueError, match="inconsistent row reduction capacity geometry"):
        service_receipt(invalid, {}, profile_sha="p", context_sha="c", input_sha="i")
    raw["row_reduction_capacity_accounting"]["hardware_capacity_bound_claimed"] = True
    with pytest.raises(ValueError, match="invalid row reduction capacity scenario"):
        service_receipt(raw, {}, profile_sha="p", context_sha="c", input_sha="i")

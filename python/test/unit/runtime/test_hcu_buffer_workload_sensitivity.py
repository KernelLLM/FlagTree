"""Diagnostic shared factors never alter exact/strict services or create hard pruning."""
import copy
import json

import pytest

from test_hcu_buffer_phase_supplement import native, price


def sensitivity(factors=None,scenario="observed-high"):
    return dict(schema="buffer-workload-shared-sensitivity-v1",scenario=scenario,
                source="synthetic positive shared factors",calibration_sha256="b"*64,
                factors=factors if factors is not None else {
                    "workload-boundary":dict(issue_factor=2.,remaining_factor=3.)})


@pytest.fixture
def run_sensitivity(native,tmp_path):
    hcu,ir,context,stage,nominal=native
    source="""
#blk = #ttg.blocked<{sizePerThread=[1], threadsPerWarp=[64], warpsPerCTA=[1], order=[0]}>
module attributes {"ttg.num-ctas"=1:i32,"ttg.num-warps"=1:i32,
                    ttg.target="hip:gfx936","ttg.threads-per-warp"=64:i32} {
  tt.func public @kernel(%out: !tt.ptr<f32> {tt.divisibility=16:i32}) {
    %r = tt.make_range {start=0:i32,end=64:i32} : tensor<64xi32,#blk>
    %value = arith.constant dense<1.0> : tensor<64xf32,#blk>
    %active = arith.constant dense<true> : tensor<64xi1,#blk>
    hcug.buffer_store %value, %out[%r], %active : tensor<64xf32,#blk>
    tt.return
  }
}
"""
    path=tmp_path/"sensitivity.ttgir"
    path.write_text(source)
    module=ir.parse_mlir_module(str(path),context)
    def run(cases, *, stress=None, grid=160, limit=0., trace=True, workload=True, policy=True):
        profile=copy.deepcopy(nominal)
        profile["store_consumer_waves"]=False
        if policy:
            profile["layout_opt_policy"]="unified-v1"
        profile["buffer_concurrency"]=dict(source="synthetic regular anchors",cases=cases)
        if workload:
            profile["global_buffer_linear_pricing"]="workload-v1"
        if stress is not None:
            profile["global_buffer_workload_sensitivity"]=stress
        binding=json.dumps(dict(schema="hcu-layout-execution-context-v1",
                                origin="jit.bound_args+grid",grid=[grid,1,1],launch_arity=3,
                                arguments=[dict(index=0,kind="pointer",path=[0],
                                                tensor=dict(element_bytes=4,shape=[64],strides=[1]))]))
        return json.loads(hcu.score_early_layout(module,binding,stage,
                  json.dumps(profile,separators=(",",":")),[grid,1,1],True,
                  include_trace=trace,calendar_limit_ns=limit))
    return run


def memory_tasks(report):
    return [task for task in report["service_graph"]["tasks"] if task["label"].endswith(":hcug.buffer_store")]


def test_shared_workload_factor_and_time_cutoff(run_sensitivity):
    cases=[price(C=1,issue=10.,completion=100.)]
    nominal=run_sensitivity(cases)
    stressed=run_sensitivity(cases,stress=sensitivity())
    assert nominal["score_available"] and stressed["score_available"]
    assert nominal["global_buffer_linear_pricing"]["workload_wave_batches"]>0
    quote=stressed["global_buffer_linear_pricing"]["sensitivity"]
    assert quote["diagnostic_only"] and quote["unresolved_unique_quote_lookups"]==0
    assert quote["factors"]["workload-boundary"]==dict(issue_factor=2.,remaining_factor=3.)
    for task in memory_tasks(stressed):
        assert task["latency_ns"]==pytest.approx(290.)
        assert any(r["resource"].endswith(":memory_issue") and r["duration_ns"]==pytest.approx(20.) for r in task["services"])
    bounded=run_sensitivity(cases,stress=sensitivity(),limit=1.,trace=False)
    assert bounded["score_available"],bounded.get("failure")
    assert bounded["calendar_pruning_disabled"]["reason"]=="unvalidated-buffer-workload-price"
    assert bounded["calendar_pruning_disabled"]["requested_limit_ns"]==1.
    # Even without factors, an unvalidated paid workload price cannot prune.
    unperturbed=run_sensitivity(cases,limit=1.,trace=False)
    assert unperturbed["calendar_pruning_disabled"]["reason"]=="unvalidated-buffer-workload-price"
    legacy=run_sensitivity(cases,limit=1.,trace=False,policy=False)
    assert "calendar_pruning_disabled" not in legacy


def test_exact_and_strict_are_unperturbed(run_sensitivity):
    exact_cases=[price(C=2,issue=11.,completion=121.)]
    strict_cases=[price(C=1,issue=10.,completion=100.),price(C=3,issue=20.,completion=200.)]
    for cases in (exact_cases,strict_cases):
        normal=run_sensitivity(cases)
        stressed=run_sensitivity(cases,stress=sensitivity())
        assert normal["score_available"] and stressed["score_available"]
        assert normal["service_graph"]==stressed["service_graph"]
        assert stressed["global_buffer_linear_pricing"]["workload_wave_batches"]==0
        assert "calendar_pruning_disabled" not in stressed


def test_zero_or_uncalibrated_method_is_unresolved(run_sensitivity):
    for cases,stress in [
        ([price(C=1,issue=0.,completion=100.)],sensitivity()),
        ([price(C=1,issue=10.,completion=100.)],
         sensitivity({"workload-linear":dict(issue_factor=2.,remaining_factor=3.)})),
    ]:
        result=run_sensitivity(cases,stress=stress)
        assert not result["score_available"]
        assert result["global_buffer_linear_pricing"]["sensitivity"]["unresolved_unique_quote_lookups"]>0


@pytest.mark.parametrize("stress",[
    sensitivity(scenario="future"),
    sensitivity({"workload-boundary":dict(issue_factor=-1.,remaining_factor=3.)}),
    sensitivity({"unknown":dict(issue_factor=2.,remaining_factor=3.)}),
    sensitivity() | {"calibration_sha256":"not-a-sha"},
])
def test_invalid_factor_profile(run_sensitivity,stress):
    result=run_sensitivity([price(C=1)],stress=stress)
    assert not result["score_available"]
    assert result["failure"].startswith("invalid workload-only buffer sensitivity")

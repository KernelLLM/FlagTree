"""CPU-only tests for fixed-gather pairing and the frozen resource gate."""
from hashlib import sha256
import json

import pytest

from triton.backends.hcu.layout_opt.models.exchange import gather_difference as gather


def text(width=2, *, offset=1, writeback="%shifted", register_elements=1):
    return f"""#p = #ttg.blocked<{{sizePerThread = [{register_elements}], threadsPerWarp = [64], warpsPerCTA = [{width}], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {width} : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @kernel(%p: !tt.ptr<i32>) {{
    %one = arith.constant dense<{offset}> : tensor<64xi32, #p>
    %span = arith.constant dense<64> : tensor<64xi32, #p>
    %range = tt.make_range {{end = 64 : i32, start = 0 : i32}} : tensor<64xi32, #p>
    %plus = arith.addi %range, %one : tensor<64xi32, #p>
    %index = arith.remsi %plus, %span : tensor<64xi32, #p>
    %loaded = hcug.buffer_load %p[%range] : tensor<64xi32, #p>
    %shifted = tt.gather %loaded[%index] {{axis = 0 : i32, efficient_layout}} : (tensor<64xi32, #p>, tensor<64xi32, #p>) -> tensor<64xi32, #p>
    hcug.buffer_store {writeback}, %p[%range] : tensor<64xi32, #p>
    tt.return
  }}
}}
"""


GRID = (1, 1, 1)
PROFILE = {
    "hardware_profile": dict(target="gfx936", wave_size=64,
                             resources={"compute_units": {"value": 1}, "shared_bytes_per_cu": {"value": 65536}},
                             parameters={k: {"value": 1} for k in ("shared_bandwidth", "global_bandwidth",
                                                                    "barrier_latency", "wave_exchange_bandwidth",
                                                                    "global_batch_interval")}),
    "compute_partitioning": {"count": 4},
    "layout_exchange": {"wave": [dict(mechanism=name, issue_ns=1, completion_ns=2)
                                 for name in ("lane_alu", "ds_bpermute")], "lds": []},
}


def arm(normal, width, compute):
    digest = sha256(normal.encode()).hexdigest()
    fields = dict(cta_barriers=0, wave_sync_sites=0, cross_wave_reduce_invocations=0,
                  reduce_cross_wave_combine_wave_groups=0, lds_read={"wave_packets": 0},
                  lds_write={"wave_packets": 0}, global_wave_packets=width, global_payload_bytes=width,
                  shuffle_wave_words=0, valu_wave_groups=width, valu_ns_cu=width,
                  unclassified_scalar_wave_groups=0, reduce_intra_wave_combine_wave_groups=0)
    scope = dict(cfg=[], structured_control=[], matrix={"dots": []})
    closure = dict(schema="bounded-shared-transport-closure", analysis_clone_only=True, available=True,
                   aggregate_frequency_available=True, issues=[], scoped_work=scope, operations=[], conversion_routes=[])
    per_cta = dict(compute_service_ns_cu=compute, lds_bytes=0, shuffle_bytes=0, barriers=0,
                   global_payload_bytes=width, vmem_wave_packets=width)
    memory = [dict(kind=kind, control_region="kernel/0.0", bound_available=True, data_dependent_address=False)
              for kind in ("load", "store")]
    work = dict(available=True, normal_matrix_projection=True, aggregate_execution_available=True, normal_scan_services=[],
                physical_wave_work=dict(unresolved=["gather physical packets unresolved"], complete=False,
                                        per_control_region_invocation={"kernel/0.0": fields}),
                assumptions={"gather-lowering-sites-before-llvm-folding": 1},
                projected_memory_request_bounds={"operations": memory}, per_cta=per_cta, eight_trip_per_cta=per_cta,
                repeated_read_bytes_per_cta=0, eight_trip_repeated_read_bytes_per_cta=0, service_demand_ns=compute,
                eight_trip_demand_ns=compute, wave_exposure=dict(partition_service_ns=0, dependency_window_ns=0,
                                                               cta_turnover_ns=0))
    capacity = dict(normal_sha256=digest, allocated_bytes=0, available=True)
    return dict(physical_input_sha256=digest, num_warps=width, trial=0, normal_lds_capacity=capacity,
                work=work, closure=closure, service_demand_ns=compute, eight_trip_demand_ns=compute)


def run(reference, candidate, *, after_cost=40, mutate=None):
    before, after = arm(reference, 4, 80), arm(candidate, 2, after_cost)
    row = {k: after[k] for k in ("physical_input_sha256", "num_warps", "trial")}
    if mutate is not None:
        mutate(after)
    return gather.compare(reference, candidate, before=before, after=after, record=dict(row, cost_comparable=True),
                          grid=GRID, profile=PROFILE)


def test_uniform_shift_eliminates_replicas_and_preserves_writeback():
    result = run(text(4), text(2))
    assert result["proved"], result
    assert result["conservative_speedup"] == 2
    reference, candidate = (rows[0] for rows in result["gather"])
    assert reference["source_lanes"] == candidate["source_lanes"] == tuple(range(1, 64)) + (0,)
    assert [reference["replicas"], candidate["replicas"]] == [4, 2]
    assert result["active_write_lanes"] == [64]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("candidate", [text(2, offset=2), text(2, writeback="%loaded")])
def test_changed_shift_or_store_value_does_not_inherit_resource_price(candidate):
    assert run(text(4), candidate)["reason"] == "changed gather write addresses, masks or values"


def test_register_partition_or_additional_native_gaps_fail_closed():
    assert not run(text(4), text(2, register_elements=2))["proved"]

    def additional_gap(after):
        after["work"]["physical_wave_work"]["unresolved"].append("unknown LDS exchange")

    assert run(text(4), text(2), mutate=additional_gap)["reason"] == "other unresolved normal gather services"


def test_raw_nonregression_does_not_bypass_frozen_margin():
    result = run(text(4), text(2), after_cost=75)
    assert not result["proved"]
    assert 1 < result["conservative_speedup"] < 1.10
    assert result["reason"] == "local service envelope below existing margin"

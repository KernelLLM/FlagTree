"""Only a dependency and resource equivalent serial local stage cancels."""

from copy import deepcopy

from triton.backends.hcu.layout_opt.core.pricing import ResourceDemand, ServicePrice
from triton.backends.hcu.layout_opt.scheduling.ordinary_service import (
    SEMANTIC, bound_local_prices, local_scope, paired_serial_cut,
)


def arm(trace, *, bypass=False, latency=5., waves=1):
    tasks = [
        dict(id=0, label="cta0:admit", dependencies=[], services=[], holds=[], latency_ns=0.),
        dict(id=1, label="cta0:w0:3:arith.subi", dependencies=[0], holds=[],
             services=[dict(resource="cu0:valu", duration_ns=2.)], latency_ns=latency),
        dict(id=2, label="cta0:w0:4:hcug.buffer_store", dependencies=[0] if bypass else [1],
             services=[], holds=[], latency_ns=10.),
        dict(id=3, label="cta0:complete", dependencies=[1, 2], services=[], holds=[], latency_ns=0.),
    ]
    raw = dict(grid_ctas=1, num_warps=waves, deployment_ineligible_reasons=[SEMANTIC],
               service_graph=dict(tasks=tasks, resources=[dict(id="cu0:valu", channels=1)]),
               semantic_local_pricing=dict(deployment_eligible=False, target_candidate_timings_used=False,
                                           quotes=[dict(operation=3, key="arith.subi|scalar:i32,scalar:i32->scalar:i32",
                                                        waves_per_cta=waves, anchor_keys=["arith.addi"])]))
    binding = dict(trace_sha256=trace, input_sha256=trace, abi_sha256=trace,
                   context_sha256="context", profile_sha256="profile")
    return raw, binding


def scope(trace, **kwargs):
    return local_scope(*arm(trace, **kwargs))


def test_unpriced_stage_retains_open_absolute_upper():
    before, after = scope("before"), scope("after")
    logical = dict(before=["logical-visit"], after=["logical-visit"])
    proof = paired_serial_cut(before, after, logical)
    assert proof["shared_delta_ns"] == [0., 0.]
    assert proof["shared_absolute_upper_ns"] is None
    assert proof["covered_limits"] == [SEMANTIC]
    assert before["nominal_resource_work_ns"] == {"cu0:valu": 2.}
    assert before["upper_ns"] is None
    assert not before["deployment_eligible"]


def test_branch_or_work_change_blocks_exact_cancellation():
    before = scope("before")
    logical = dict(before=["logical-visit"], after=["logical-visit"])
    for change in (dict(bypass=True), dict(latency=6.), dict(waves=2)):
        assert paired_serial_cut(before, scope("after", **change), logical) is None
    assert paired_serial_cut(before, scope("after")) is None
    mismatch = dict(logical, after=["another-visit"])
    assert paired_serial_cut(before, scope("after"), mismatch) is None


def test_verified_native_visit_identity_must_match():
    before, after = scope("before"), scope("after")
    before["normal_visits_sha256"] = after["normal_visits_sha256"] = "matched"
    assert paired_serial_cut(before, after)
    changed = deepcopy(after)
    changed["normal_visits_sha256"] = "changed"
    assert paired_serial_cut(before, changed) is None


def test_explicit_intervals_cover_only_their_bound_task_and_resources():
    raw, binding = arm("priced")
    observed = local_scope(raw, binding)
    demand = ResourceDemand("cu0:valu", "cu", 2., "wave_group", (1., 3.))
    price = ServicePrice("bounded", "independent-fixture", 5., (demand,), latency_bounds_ns=(4., 6.))
    quotes = dict(trace_sha256="priced", tasks={
        1: dict(label="cta0:w0:3:arith.subi", price=price),
    })
    view = bound_local_prices(raw, observed, quotes)
    assert view["tasks"][1]["duration_ns"] == [4., 6.]
    assert view["tasks"][1]["issue_release_ns"] == [0., 6.]
    assert view["isolated_serial_upper_ns"] == 6.
    assert view["whole_calendar_covered"] is False
    assert bound_local_prices(raw, observed, dict(quotes, trace_sha256="different")) is None
    raw["service_graph"]["tasks"][1]["services"][0]["resource"] = "cu0:scalar_alu"
    assert bound_local_prices(raw, observed, quotes) is None

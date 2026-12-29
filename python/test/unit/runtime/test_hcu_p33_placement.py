"""Fixed-CU placement bounds keep modeled shared service and dependency costs."""

from types import SimpleNamespace

from triton.backends.hcu.layout_opt.core.cost import DEFAULT_ADMISSION
from triton.backends.hcu.layout_opt.core.profiles import UNIFIED_V2
from triton.backends.hcu.layout_opt.models.partition_placement import (
    PLACEMENT_BOUNDS, placement_comparison, placement_scope, serialized_cu_calendar,
)


def trace_fixture():
    p0, p1, remote, shared = "cu0:partition0:valu", "cu0:partition1:valu", "cu1:partition0:valu", "global_device"
    tasks, trace = [], []

    def task(start, duration, requests, dependencies=(), issue=(), release=0):
        index = len(tasks)
        tasks.append(dict(id=index, latency_ns=duration, dependencies=dependencies, issue_dependencies=issue,
                          issue_release_delay_ns=release, holds=[], services=[
                              dict(resource=name, duration_ns=time) for name, time in requests]))
        trace.append(dict(id=index, start_ns=start, finish_ns=start + duration, duration_ns=duration,
                          reservations=[dict(resource=name, channel=0, start_ns=start, end_ns=start + time)
                                        for name, time in requests]))

    task(0, 10, [(p0, 10)])
    task(0, 8, [(p1, 8)], release=3)
    task(3, 6, [(shared, 6)], issue=(1,))
    task(9, 4, [(shared, 4), (remote, 2)])
    task(13, 5, [(p0, 5)], dependencies=(1, 3))
    resources = [dict(id=name, channels=1) for name in (p0, p1, remote, shared)]
    assignments = [dict(cta=i, cu=i % 2, begin_task=begin, end_task=end)
                   for i, (begin, end) in enumerate(((0, 1), (2, 3), (4, 4)))]
    raw = dict(service_graph=dict(schema="early-service-graph-v2", unit="ns", tasks=tasks, resources=resources),
               schedule=dict(available=True, tasks=trace), cta_assignments=assignments)
    point = dict(service_tasks=5, predicted_ns=20, partition_placement=dict(grid_ctas=3, compute_units=2))
    return raw, point


def test_serialized_trace_keeps_cross_cu_issue_shared_service_and_tail():
    raw, point = trace_fixture()
    # Issue releases at 13, the shared requests end at 19 and 23, and the
    # last CTA on CU 0 completes at 28. The two CUs can still overlap work.
    assert serialized_cu_calendar(raw, point) == 28
    point["predicted_ns"] = 30
    assert serialized_cu_calendar(raw, point) == 30


def test_serialized_trace_requires_every_cta_and_fixed_native_mapping():
    raw, point = trace_fixture()
    raw["cta_assignments"][-1]["cu"] = 1
    assert serialized_cu_calendar(raw, point) is None
    raw["cta_assignments"].pop()
    assert serialized_cu_calendar(raw, point) is None


def case(width, lower, upper, independent, concentrated):
    identity = f"normal-w{width}"
    binding = dict(normal_sha256=identity, normal_with_abi_sha256=f"abi-w{width}")
    receipt = dict(input_sha256=identity, context_sha256="ctx", profile_sha256="profile", status="scheduled",
                   exchange=dict(geometries=0), memory=dict(mode="workload-v1", partial=False))
    scope = placement_scope(width, 160, 80, 4, 10)
    scope["bounds"] = dict(method=PLACEMENT_BOUNDS, lower_ns=lower, upper_ns=upper,
                           independent_cu_upper_ns=independent, concentrated_valu_lower_ns=concentrated,
                           cu_local=False, complete_pure_work=True)
    scenario = dict(profile_sha256="profile", partition_placement=scope, service_receipt=receipt)
    return dict(num_warps=width, materialized_input_sha256=f"materialized-w{width}",
                ordinary_event_binding=binding, scenarios=[scenario])


def test_only_proved_calendar_strengthens_formal_bound():
    reference, candidate = case(4, 200, 300, 250, 220), case(1, 100, 250, 125, 110)
    evaluator = SimpleNamespace(policy=UNIFIED_V2, has_partition_issue_bounds=True, grid=(160, 1, 1),
                                context_sha="ctx", profiles=[(None, "profile", None)])
    diagnostics = {}
    compare = placement_comparison
    assert compare(reference, candidate, evaluator, DEFAULT_ADMISSION, diagnostics=diagnostics) is None
    audit = diagnostics["partition_placement_comparison"]
    assert audit["independent_cu"]["direction"] == "candidate-faster"
    assert audit["independent_cu"]["shared_service"] and audit["independent_cu"]["diagnostic_only"]
    _, alternative, audit = compare(reference, candidate, evaluator, DEFAULT_ADMISSION, diagnostics=diagnostics,
                                    upper_endpoint=lambda row, point: 150)
    assert alternative.primary_ns == 150 and audit["weakest"] == 200 / 150

    points = candidate["scenarios"]
    points[0]["service_receipt"]["buffer_domain"] = dict(warnings=["unverified-wait-groups"])

    def unexpected(*_):
        raise AssertionError("trace must stay idle when deployment is already unsupported")

    assert compare(reference, candidate, evaluator, DEFAULT_ADMISSION, diagnostics=diagnostics,
                   upper_endpoint=unexpected) is None
    assert diagnostics["partition_placement_comparison"]["remaining_limits"] == ["unverified-wait-groups"]

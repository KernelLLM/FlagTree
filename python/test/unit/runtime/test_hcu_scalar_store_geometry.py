from copy import deepcopy
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.analysis.sector_geometry import scalar_store_geometry
from triton.backends.hcu.layout_opt.policy import joint_evidence as joint


def geometry(span, *, width=4, masked=True, vector=1, operation="hcug.buffer_store", count=1024):
    text = ("tensor<%dxbf16, #ttg.blocked<{sizePerThread = [%d], threadsPerWarp = [64], "
            "warpsPerCTA = [%d], order = [0]}>>") % (count, span, width)

    def operand(i):
        assert i == int(operation == "tt.store")
        return SimpleNamespace(get_type=lambda: text)

    op = SimpleNamespace(get_name=lambda: operation, get_operand=operand)
    module = SimpleNamespace(walk=lambda f: f(op))
    req = dict(kind="store", bound_available=True, data_dependent_address=True, control_region="then",
               has_ssa_mask=masked, charged_wave_packets=count // (64 * vector), maximum_wave_issue_slots=count // 64,
               charged_payload_bytes=2 * count, maximum_payload_bytes=2 * count, maximum_element_request_slots=count,
               segment_bytes=16)
    work = {"projected_memory_request_bounds": {"operations": [req]}}
    return scalar_store_geometry(module, work, width)


@pytest.mark.parametrize("span,width,expected", [(1, 4, 8), (2, 4, 16), (4, 4, 32), (8, 1, 64)])
@pytest.mark.parametrize("operation", ["tt.store", "hcug.buffer_store"])
def test_scalar_exposure(span, width, expected, operation):
    site, = geometry(span, width=width, operation=operation)
    assert site["dense_segments_per_packet"] == expected and site["packets"] == 16


def test_no_scalar_conclusion_for_vector_packets_or_replicated_ownership():
    assert not geometry(4, vector=2)
    assert not geometry(8, width=4)


def inputs(width):
    def arm(k, name):
        return dict(num_warps=k, trial=int(name == "b"), physical_input_sha256=name,
                    materialized_input_sha256=name + "m")
    base, row = arm(4, "a"), arm(width, "b")
    records = [dict(x, normal_resource_observation=dict(scalar_store_geometry=geometry(t, width=x["num_warps"])))
               for x, t in ((base, 1), (row, 4))]
    report = dict(resource_fallback=dict(scores=records))
    resource = dict(shared_branch_control_sha256="c", paired_work=dict(reference_sha256="a", candidate_sha256="b",
                                                                      reductions=["barriers", "lds_bytes"]))
    return report, base, row, resource


def review(args, **attrs):
    info = dict(qualified=True, claim="work", pair="paired")
    item = dict(source=joint.RESOURCE_ADMISSION_SOURCE)
    item.update(attrs)
    joint.combine(*args, [(item, info)])
    return info


@pytest.mark.parametrize("width", [1, 2, 4])
def test_exposed_store_obligation_belongs_to_the_specific_resource_proof(width):
    args = inputs(width)
    assert review(args)["reason"] == "uncovered-scalar-store-dispersion"
    assert review(args, whole_kernel_time=True)["qualified"]
    assert review(args, source="unified-event-calendar")["qualified"]


@pytest.mark.parametrize("change", ["width-only", "same", "ordered", "shape", "scope", "different", "extra", "empty"])
def test_do_not_infer_risk_from_orthogonal_evidence(change):
    args = inputs(1)
    report, base, row, resource = args
    left, right = report["resource_fallback"]["scores"]
    stores = right["normal_resource_observation"]["scalar_store_geometry"]
    if change == "width-only":
        resource["paired_work"]["reductions"] = ["partition_service_ns"]
    elif change == "same":
        right["normal_resource_observation"] = deepcopy(left["normal_resource_observation"])
    elif change == "ordered":
        stores[0]["axis"] = 1
    elif change == "shape":
        stores[0]["shape"] = [512]
    elif change == "scope":
        resource.pop("shared_branch_control_sha256")
    elif change == "different":
        right["materialized_input_sha256"] = "bad"
    elif change == "extra":
        stores.append(deepcopy(stores[0]))
    else:
        stores.clear()
    assert review(args)["qualified"]


def requests():
    args = inputs(2)
    report, _, _, resource = args
    resource.pop("shared_branch_control_sha256")
    resource["paired_work"]["reductions"] = ["partition_service_ns"]
    for arm, count in zip(report["resource_fallback"]["scores"], (4, 8), strict=True):
        arm["normal_resource_observation"]["store_requests"] = [
            dict(kind="store", control_region="body", operation=0, logical_operation=0,
                 maximum_element_request_slots=512, data_dependent_address=True, has_ssa_mask=True,
                 bound_available=True, charged_payload_bytes=1024, maximum_payload_bytes=1024,
                 segment_bytes=16, charged_wave_packets=count)
        ]
    return args


def test_extra_scatter_requests_are_not_covered_by_partition_gain_alone():
    args = requests()
    result = review(args)
    assert result["reason"] == "uncovered-store-packet-increase"
    assert result["exposure"]["stores"][0]["packets"] == [4, 8]
    assert review(args, whole_kernel_time=True)["qualified"]
    assert review(args, source="unified-event-calendar")["qualified"]
    args[-1]["paired_work"]["reductions"].append("lds_bytes")
    assert review(args)["qualified"]


@pytest.mark.parametrize("key,value", [("control_region", "exit"), ("logical_operation", 1), ("operation", 2),
                                        ("bound_available", False), ("data_dependent_address", False),
                                        ("maximum_element_request_slots", 1024), ("has_ssa_mask", False),
                                        ("charged_payload_bytes", 512), ("maximum_payload_bytes", 2048),
                                        ("charged_wave_packets", 4), ("charged_wave_packets", 2),
                                        ("charged_wave_packets", None), ("segment_bytes", 32)])
def test_no_extrapolation_for_unpaired_or_unchanged_store(key, value):
    args = requests()
    args[0]["resource_fallback"]["scores"][1]["normal_resource_observation"]["store_requests"][0][key] = value
    assert review(args)["qualified"]


def test_tradeoffs_between_stores_not_classified_by_one_witness():
    args = requests()
    for arm, count in zip(args[0]["resource_fallback"]["scores"], (8, 4), strict=True):
        stores = arm["normal_resource_observation"]["store_requests"]
        stores.append(dict(stores[0], operation=1, charged_wave_packets=count))
    assert review(args)["qualified"]

"""A width nomination is only usable for the exact proof context and scenario set."""
from copy import deepcopy
import pytest
from triton.backends.hcu.layout_opt.policy.decision import _narrow_service
from triton.backends.hcu.layout_opt.models.control import width_service
from test_hcu_width_service_p17 import observation, profile


def fixture():
    old, new = observation(4, 4, 20., 2), observation(1, 1, 1., 3)
    proof = width_service.compare(old, new, profile(), 9)
    report = dict(fixed_program=dict(grid=[9, 1, 1], execution_context_sha256="same-launch"))
    item = dict(pressure_ratio=proof["minimum_speedup"], baseline_normal_sha256=old["normal"],
                normal_projection_sha256=new["normal"], width_reference_abi=old["abi"],
                width_candidate_abi=new["abi"])
    return report, item, proof


@pytest.mark.parametrize("field", ["logical_sha256", "candidate_abi_sha256", "reference_normal_sha256",
                                    "candidate_normal_sha256", "reference_abi_sha256", "context_sha256",
                                    "candidate_resident", "compute_units", "grid_ctas"])
def test_missing_binding(field):
    report, item, proof = fixture()
    assert _narrow_service(report, item, proof)
    proof.pop(field)
    assert not _narrow_service(report, item, proof)


def test_truncated_service_does_not_win():
    report, item, proof = fixture()
    points = proof["scenarios"]
    for replacement in [points[:-1], points + points[:1], list(reversed(points)), []]:
        assert not _narrow_service(report, item, proof | dict(scenarios=replacement))
    for replacement in [dict(delta=[0., 1.]), dict(batches=[[], []]),
                        dict(candidate=[1., float("inf")]), dict(margin_ns=-1.)]:
        altered = deepcopy(proof)
        altered["scenarios"][0].update(replacement)
        assert not _narrow_service(report, item, altered)

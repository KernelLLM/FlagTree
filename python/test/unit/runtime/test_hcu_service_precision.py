"""Near-equal floating service sums must not become evidence in either direction."""
from math import nextafter

import pytest

from triton.backends.hcu.layout_opt.policy.qualification import _service_objection as objection


@pytest.mark.parametrize("scale", [1e-6, 1, 1e6])
@pytest.mark.parametrize("offset", [0, -9e-13, 9e-13, -5e-10, 5e-10])
def test_roundoff_does_not_change_the_envelope(scale, offset):
    demand = 20 * scale
    assert objection(10 * scale, 9 * scale, demand, demand * (1 + offset), 80, 79, True, True) is None
    assert objection(10 * scale, 10 * scale * (1 + offset), demand, demand, 80, 79, True, False) == (
        "no-critical-path-relief")


def test_resource_and_count_obligations_stay_independent():
    assert objection(10, 9, 20, nextafter(20, 21), 3, 3, True, False) == "no-scheduled-work-relief"
    assert objection(10, 9, 20, nextafter(20, 21), 3, 4, True, False) == "no-scheduled-work-relief"
    assert objection(10, 9, 20, 20.0000001, 3, 2, False, True) == "exposed-service-bottleneck"
    assert objection(10, 9, 20, 20.0000001, 3, 4, True, False) == "uncovered-path-service-tradeoff"
    assert objection(10, 9, 3, 5, 3, 2, True, False) is None
    assert objection(10, 9, 3, 9, 3, 2, True, False) == "exposed-service-bottleneck"
    assert objection(10, 9, 3, nextafter(9, 8), 3, 2, True, False) == "exposed-service-bottleneck"
    assert objection(10, 11, 20, 25, 3, 3, False, False) is None

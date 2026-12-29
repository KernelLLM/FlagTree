"""Terminal versus retryable resource evidence for ordinary-width pricing."""
import pytest

from triton.backends.hcu import layout_width_cost as width
from triton.backends.hcu.layout_opt.core.cost import (
    RESOURCE_ADMISSION_SOURCE, RESOURCE_NOMINAL_MARGIN, RESOURCE_LOST_RESIDENT_WAVES,
)


def entry(**kwargs):
    return dict(dict(num_warps=2, trial=0, blocked=True, comparable=True, admitted=False,
                     source=RESOURCE_ADMISSION_SOURCE, rejection=RESOURCE_NOMINAL_MARGIN,
                     resource_rejections=[RESOURCE_NOMINAL_MARGIN]), **kwargs)


def test_nominal_proxy_does_not_censor_independent_equal_payload_proof():
    assert width.can_review_width(entry())
    before = dict(width=4, totals=[512, 8, 0, 12], regions={1: [512, 8, 0, 12]})
    after = dict(width=2, totals=[512, 6, 0, 8], regions={1: [512, 6, 0, 8]})
    assert width._equal_payload_issue(entry(), before, after, 1.) == pytest.approx(4. / 3.)
    assert width._secondary_width(entry(), 4, 1.07)
    assert width.can_review_width(entry(blocked=False, comparable=False, rejection=None, resource_rejections=[]))


@pytest.mark.parametrize("changes", [
    dict(rejection="hardware-launch-capacity", comparable=False),
    dict(rejection="shared-scenarios-regression"),
    dict(resource_rejections=[RESOURCE_NOMINAL_MARGIN, RESOURCE_LOST_RESIDENT_WAVES]),
    dict(rejection=RESOURCE_LOST_RESIDENT_WAVES, resource_rejections=[RESOURCE_LOST_RESIDENT_WAVES]),
    dict(resource_rejections=[RESOURCE_LOST_RESIDENT_WAVES], blocked=False, comparable=False),
    dict(source="unified-event-calendar"), dict(admitted=True), dict(trial=1),
])
def test_no_physical_or_closed_event_veto_can_be_reopened(changes):
    assert not width.can_review_width(entry(**changes))

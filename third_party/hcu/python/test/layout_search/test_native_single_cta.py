"""Check the local one-CTA evaluator against the general ready-time replay."""
import os
import random

import pytest

from _support import load_package


pytestmark = pytest.mark.skipif(os.environ.get('HCU_LAYOUT_NATIVE_TESTS') != '1',
                                reason='needs the private HCU calendar')


def test_single_cta_block_sharing_preserves_order_and_float_bits():
    load_package()
    from triton._C.libtriton import hcu
    from cost_model_ttgir.core.calendar import replay_cohort, single_cta_cost
    from cost_model_ttgir.core.clock_rows import ClockInputs, ClockRows, active_indices
    from cost_model_ttgir.execution import RequestAnalysisSession, execution_scope

    rng = random.Random(1637)
    # Non-contiguous IDs are left by clock compaction. A wide reader may
    # reuse the same physical predecessor block as many other events.
    for trial in range(32):
        n = 155 + trial
        ids = tuple(i * (1 + trial % 3) for i in range(n))
        clocks = ClockRows()
        rows = [{}]
        ports = [()]
        common = {origin: rng.choice((0., .125, .1, 1.3)) for origin in ids[:96]}
        for i in range(1, n - 1):
            row = {ids[j]: rng.choice((0., .1, 2., 7.125)) for j in rng.sample(range(i), min(i, 3))}
            if i >= 96:
                row.update(common)
            rows.append(clocks.widen(row))
            if i % 6 == 3:
                # A clock-only join must wake its consumers without taking
                # a port, including ties with actual admissions.
                ports.append(())
                continue
            families = rng.sample(['VMEM', ('VALU', 0), ('VALU', 1), 'LGKM'], 1 + (i % 7 == 0))
            ports.append(tuple((p, rng.choice((.25, .3, 1., 4.))) for p in families))
        rows.append(clocks.pack({v: 0. for v in ids[:-1]}))
        ports.append(())
        graph = ClockInputs(tuple(rows), ids, active_indices(ids, ids[-1] + 1)), list(map(len, rows)), ports
        reference, counts = replay_cohort([graph], [1.], 1, 1)
        assert counts == [1]
        assert single_cta_cost(graph) is None
        session = RequestAnalysisSession(device_calendar=hcu.layout.LocalCalendar)
        with execution_scope('fast', session=session):
            actual = single_cta_cost(graph)
        assert actual.hex() == reference.hex()


def test_single_cta_reservations_do_not_use_the_device_fifo():
    load_package()
    from triton._C.libtriton import hcu
    from cost_model_ttgir.core.calendar import replay_cohort
    from cost_model_ttgir.core.clock_rows import ClockInputs

    # Event 1 issues later than event 2, but both wait for event 3. After
    # retry at time 4, the common tie breaker is the original event ID.
    rows = ({}, {0: 2.}, {0: 1.}, {0: 0.}, {1: 8., 2: 0., 3: 0.})
    ids = tuple(range(len(rows)))
    ports = [(), (('A', 1.),), (('A', 1.),), (('A', 4.),), ()]
    graph = ClockInputs(rows, ids, ids), list(map(len, rows)), ports
    reference, _ = replay_cohort([graph], [1.], 1, 1)
    assert hcu.layout.LocalCalendar.replay_single(rows, ids, ports) == reference
    with pytest.raises(ValueError):
        hcu.layout.LocalCalendar.replay_single(({}, {1: 2.}), (0, 1), [(), ()])
    with pytest.raises(ValueError):
        hcu.layout.LocalCalendar.replay_single(rows, ids, [(), ()])

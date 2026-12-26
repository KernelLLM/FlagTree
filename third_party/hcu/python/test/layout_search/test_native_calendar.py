"""Check the HCU event executor against standalone TTGIR scheduling."""
import os
import random

import pytest

from _support import load_package


@pytest.mark.skipif(os.environ.get("HCU_LAYOUT_NATIVE_TESTS") != "1", reason="needs HCU extension")
def test_local_calendar_matches_python_at_device_boundaries():
    load_package()
    from triton._C.libtriton import hcu
    from cost_model_ttgir.core.algebra import Work
    from cost_model_ttgir.core.calendar import replay_streaming_device
    from cost_model_ttgir.core.dispatch import WavePlacement
    from cost_model_ttgir.core.source_cache_replay import Wire
    from cost_model_ttgir.core.source_read_reuse import ReadScope
    from cost_model_ttgir.execution import RequestAnalysisSession, execution_scope

    builds = []

    def build(*args):
        builds.append(True)
        return hcu.layout.LocalCalendar(*args)

    rng = random.Random(1752)
    for trial in range(24):
        domains = []
        for kind in range(1 + trial % 3):
            nodes = []
            for index in range(26):
                parents = tuple(rng.sample(range(index), min(index, rng.randrange(4))))
                if index % 6 == 0:
                    wire = Wire(64, 7., read_key=('line', index % 3),
                                read_scope=ReadScope.CTA if kind else ReadScope.LAUNCH)
                    nodes.append(Work(7., {'MEMORY_HBM': .25, 'VMEM': .1}, parents, (index,),
                                      reads=True, wire=wire))
                else:
                    family = rng.choice(('VALU', 'LGKM', 'SALU'))
                    services = {family: rng.choice((.125, .3, 1., 5.))}
                    if index % 4 == 1:
                        services['VMEM'] = .5
                    nodes.append(Work(rng.choice((0., .2, 3.)), services, parents, (index,)))
            domains.append((nodes, 1. + kind))
        opts = dict(placement=WavePlacement(4, 2, 1.), read_capacity=512, l2_rate=.125 / 64,
                    fair_hbm_ingress=bool(trial % 2))
        args = domains, 128, 1 + trial % 7, 1 + trial % 5
        reference = replay_streaming_device(*args, **opts)
        session = RequestAnalysisSession(device_calendar=build)
        with execution_scope('fast', session=session):
            actual = replay_streaming_device(*args, **opts)
        assert actual[0].hex() == reference[0].hex()
        assert actual[1] == reference[1]
    assert len(builds) == 24

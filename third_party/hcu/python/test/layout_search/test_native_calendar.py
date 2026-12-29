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


@pytest.mark.skipif(os.environ.get('HCU_LAYOUT_NATIVE_TESTS') != '1', reason='needs HCU extension')
@pytest.mark.parametrize('sign', [-1, 1])
def test_shifted_maxima_preserve_rounding_and_resident_state(monkeypatch, sign):
    load_package()
    from triton._C.libtriton import hcu
    from cost_model_ttgir.core import clock_factoring
    from cost_model_ttgir.core.calendar import _replay_device_graphs
    from cost_model_ttgir.core.clock_rows import ClockInputs, ClockRows, successor_links
    from cost_model_ttgir.core.dispatch_program import ClockProgram
    from cost_model_ttgir.execution import RequestAnalysisSession, execution_scope

    # Include a rounded near-tie and a very large common shift. A notification
    # supplies readiness, not a weight that can be added to an earlier maximum.
    n = 18
    clocks = ClockRows()
    source = clocks.pack({i: 1. + sign * i / 128 for i in range(1, n + 1)})
    outputs = [clocks.shift(source, t) for t in (.13, 2. ** 49, .19, .07, .17)]
    rows = ({}, *({0: i / 128} for i in range(1, n + 1)), *outputs,
            {n + j + 1: .013 for j in range(len(outputs))})
    ids = tuple(range(len(rows)))
    ports = [()] + [((('VALU', i), .131),) for i in range(1, n + 1)]
    ports.extend([(('VALU', .113),)] * len(outputs) + [()])
    pending = list(map(len, rows))
    compact = ClockInputs(rows, ids, ids), pending, ports
    flat = successor_links(rows), pending, ports
    monkeypatch.setattr(clock_factoring, '_MIN_EDGES', 1)
    monkeypatch.setattr(clock_factoring, '_DOMINANCE_MIN_EDGES', 1)
    program = ClockProgram.compile(compact, cut_events=(), reuse_shifted_values=True)
    assert program.shifted is not None
    builds = []

    def build(*args):
        builds.append(True)
        return hcu.layout.LocalCalendar(*args)

    def run(graph, instruction):
        tables = [(graph,)]
        return _replay_device_graphs(tables, [64], 8, 3, 0, [], programs=(tables, [instruction]))

    reference = run(flat, None)
    with execution_scope('fast', session=RequestAnalysisSession(device_calendar=build)):
        assert run(compact, program) == reference
        assert not builds
        build.supports_shifted = hcu.layout.LocalCalendar.supports_shifted
        observed = run(compact, program)
    assert builds == [True]
    assert observed[0].hex() == reference[0].hex()
    assert observed[1] == reference[1]

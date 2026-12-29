"""v13 packet and publication contracts on fixed, typed SSA inputs."""
from importlib import import_module

import pytest

from test_heuristics import BLOCKED, catalog, memory, op, p, port, proposed
from test_trial_frontier import probes


def cohort(shape=(8, 256), mask=8):
    value = port("x", BLOCKED, shape, element_bits=16)
    facts = dict(contiguity=[1, 256], alignment_elements=[1, 8], instruction_limit=8)
    load = memory('read', 'tt.load', value, **facts)
    store = memory('write', 'tt.store', value, mask_run=[1, mask], **facts)
    return dict(catalog(load, store), wave_size=64, structural_mode='identity')


def packets(data):
    rules = ('wave', 'memory', 'handoff', 'collective')
    return [row for row in proposed(data, *rules) if row.reason == 'coordinated-packet']


@pytest.mark.parametrize('mask,expected', [(8, {2, 4, 8}), (1, {1})])
def test_common_width_uses_all_masks(mask, expected):
    rows = packets(cohort(mask=mask))
    assert {row.witness[1] for row in rows} == expected
    assert all({root[0] for root in row.roots} == {'read', 'write'} for row in rows)


def test_cohorts_require_early_coordinate_edges():
    data = cohort()
    data['candidate_stage'] = {'snapshot': 'interfaces'}
    assert not packets(data)
    assert not packets(dict(cohort(), structural_mode='scalar-views'))
    assert not packets(cohort(shape=(7, 256)))
    data = cohort()
    data['operations'][1]['memory_access']['contiguity'] = [8, 1]
    assert not packets(data)
    data = cohort()
    data['operations'][1]['operands'] = [port('other', shape=(8, 256), element_bits=16)]
    assert not packets(data)
    data['operations'].pop()
    assert not packets(data)


@pytest.mark.parametrize('kind,name', [('hard-atomic', 'tt.atomic_rmw'), ('transfer', 'tt.scan')])
def test_exclusion_is_local(kind, name):
    data = cohort()
    data['operations'].append(op('bad', name, [port('isolated')], [port('other')], kind=kind))
    graph = p.GraphIndex(data)
    flow = import_module(probes.__package__ + '.structural_graph').TensorDataflow(graph)
    assert any(row.reason == 'coordinated-packet' for row in probes.cohort_probes(graph, flow))


def test_line_ownership_and_exact_line_cutoff():
    def reasons(shape, line):
        return {reason for _, reason in probes._packet_layouts(shape, (1, 0), 2, 4, None, line)}

    common = {'coordinated-packet', 'wave-local-rounds', 'line-local-rounds'}
    assert reasons((8, 256), 32) == common | {'independent-lines'}
    assert reasons((1, 1024), 32) == common | {'striped-lines'}
    assert reasons((8, 256), 128) == {'coordinated-packet', 'wave-local-rounds'}


def test_reduction_publishes_all_reachable_stores_together():
    data = cohort()
    read = data['operations'][0]
    value = read['results'][0]
    result = port('sum', shape=(8,))
    converted = port('copy', shape=(8,))
    reduce = op('reduce', 'tt.reduce', [value], [result], axis=1, kind='reduction-input',
                reduce_input=('operand', 0), reduce_result=('result', 0))
    data['operations'] = [read, reduce, op('convert', 'ttg.convert_layout', [result], [converted]),
                          memory('s0', 'tt.store', result), memory('s1', 'tt.store', converted),
                          memory('unrelated', 'tt.store', port('other', shape=(8,)))]
    graph = p.GraphIndex(data)
    flow = import_module(probes.__package__ + '.structural_graph').TensorDataflow(graph)
    rows = list(probes._packet_cohort(graph, flow, [(('read', 'result', 0), value)],
                                      [(('reduce', 'operand', 0), 1)], 4))
    publications = [row for row in rows if row.reason == 'packet-publication']
    assert publications
    for row in publications:
        assert {root[0] for root in row.roots[2:]} == {'convert', 's0', 's1'}
        parent = probes.parse_blocked(row.roots[0][-1])
        assert parent and parent.warps_per_cta[1] == 1
        assert all(root[-1] == probes._slice(row.roots[0][-1], 1) for root in row.roots[2:])

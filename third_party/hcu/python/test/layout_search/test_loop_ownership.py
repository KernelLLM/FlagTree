"""Only a closed pointwise recurrence can move off a conversion boundary."""
import importlib
from types import SimpleNamespace

import pytest
from _support import PACKAGE_NAME, load_package

load_package()
loop = importlib.import_module(PACKAGE_NAME + '.loop_ownership')

A = '#ttg.blocked<a>'
B = '#ttg.linear<b>'


def port(source, n=128):
    return dict(value_id=source, shape=[n], tensor=True)


def fixture():
    graph = SimpleNamespace(operations={
        'scale': dict(id='scale', name='tt.splat'),
        'loop': dict(id='loop', name='scf.for', results=[port('x'), port('y')]),
        'add': dict(id='add', parent_id='loop', name='arith.addf', kind='transfer', memory_effect_free=True,
                    operands=[port('arg'), port('c')], results=[port('v')]),
        'mul': dict(id='mul', parent_id='loop', name='arith.mulf', kind='transfer', memory_effect_free=True,
                    operands=[port('v'), port('arg')], results=[port('w')]),
        'yield': dict(id='yield', name='scf.yield', parent_id='loop')},
        producer=lambda value: ({'arg': 'loop', 'c': 'scale', 'v': 'add'}[value], 'result', 0))
    spec = dict(operations=[dict(id='loop', results=[A, A]), dict(id='add', results=[B]),
                            dict(id='mul', results=[B])])
    memo = SimpleNamespace(cache={(name, 'result', 0, A): dict(configurations=[
        dict(id=name, operands=[A, A], results=[A])]) for name in ('add', 'mul')})
    return graph, spec, memo


def test_loop_replay_is_complete_and_preserves_initial_assignment():
    graph, spec, memo = fixture()
    before = repr(spec)
    regions = tuple(loop.pointwise_regions(graph))
    assert loop.ownership_requests(regions, spec, memo) == tuple(memo.cache)
    assert before == repr(spec)
    memo.cache.pop(('mul', 'result', 0, A))
    assert not loop.ownership_requests(regions, spec, memo)


@pytest.mark.parametrize('reason', ['effect', 'external', 'shape', 'different-state', 'reduction', 'coupling'])
def test_failures_keep_the_prior_complete_plan(reason):
    graph, spec, memo = fixture()
    if reason == 'effect':
        graph.operations['add']['memory_effect_free'] = False
    elif reason == 'external':
        graph.operations['scale']['name'] = 'tt.load'
    elif reason == 'shape':
        graph.operations['mul']['results'][0]['shape'] = [256]
    elif reason == 'different-state':
        spec['operations'][0]['results'][0] = B
    elif reason == 'reduction':
        graph.operations['mul']['name'] = 'tt.reduce'
    else:
        memo.cache['mul', 'result', 0, A]['block_arguments'] = {'arg': B}
    assert not loop.ownership_requests(tuple(loop.pointwise_regions(graph)), spec, memo)

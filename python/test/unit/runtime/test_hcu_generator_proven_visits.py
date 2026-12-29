from decimal import Decimal, Inexact, localcontext

import pytest

from triton.backends.hcu.layout_opt.generator.memo_search import _product, _sum, solve_ranked
from triton.backends.hcu.layout_opt.generator.mixed_layout import LocalWork, visit_rank_weights
from triton.backends.hcu.layout_opt.generator.pricing_completion import complete_execution


def block(identity, owner, operation, loops=(), branches=()):
    return dict(id=identity, owner=owner, owner_op=operation, loops=list(loops),
                branches=list(branches), predecessors=[])


def test_independent_nested_visits_and_known_zero_from_the_same_native_regions(tmp_path):
    source = tmp_path / 'input.ttgir'
    source.write_text('''tt.func public @test(%m: i32, %n: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %thirty = arith.constant 30 : i32
  scf.for %t = %zero to %thirty step %one : i32 {
  }
  scf.for %i = %zero to %m step %one : i32 {
    scf.for %j = %zero to %n step %one : i32 {
    }
    scf.for %dead = %zero to %zero step %one : i32 {
    }
  }
  scf.for %u = %zero to %n step %one : i32 {
  }
}
''')
    graph = dict(for_count=5, blocks=[block(0, 0, 'tt.func'), block(1, 1, 'scf.for',(0,)),
                 block(2, 2, 'scf.for',(1,)), block(3, 3, 'scf.for',(2,1)),
                 block(4, 4, 'scf.for',(3,1)), block(5, 5, 'scf.for',(4,))])
    execution, report, poly = complete_execution(graph, source, {'2': (10,10), '3': (100,100)})
    assert execution['1'] == (30, 30) and report['blocks']['1']['bounds'] == (30, 30)
    assert report['blocks']['2']['bounds'] == (0, None)
    assert poly[2] == {('for/1',): (1, 1)}
    assert poly[3] == {('for/1','for/2'): (1, 1)}
    assert poly[4] == {} and report['blocks']['4']['bounds'] == (0,0)
    assert poly[5] == {('for/4',): (1,1)}
    assert all('runtime_loop_trips' not in row for row in report['blocks'].values())


def test_while_condition_keeps_one_mandatory_visit_and_separate_repeated_work(tmp_path):
    source = tmp_path / 'while.ttgir'
    source.write_text('''tt.func public @test() {
  scf.while : () -> () {
  } do {
  }
}
''')
    graph = dict(for_count=0, blocks=[block(0,0,'tt.func'), block(1,1,'scf.while',branches=(1,)),
                                      block(2,1,'scf.while',branches=(2,))])
    _, report, poly = complete_execution(graph, source)
    assert poly[1] == {(): (1,1), ('while/0',): (1,1)}
    assert poly[2] == {('while/0',): (1,1)}
    assert report['blocks']['1']['bounds'] == (1,None)
    assert report['blocks']['2']['bounds'] == (0,None)


def objective(values):
    return LocalWork(('choice',), {(label,): Decimal(value) for label, value in values.items()})


def test_rank_encoding_keeps_low_digits_and_does_not_invent_cross_loop_counts():
    terms = ((0,'work',objective({'A':'1e1000','B':'2e1000','C':'0'})),
             (1,'work',objective({'A':'1e-1000','B':'1e-1000','C':'2e-1000'})),
             (2,'work',objective({'A':'3','B':'2','C':'0'})))
    coeffs = {0: {(): (1,1)}, 1: {('for/0',): (1,1)}, 2: {('for/1',): (1,1)}}
    order, enc, precision = visit_rank_weights(terms, coeffs)
    assert order == [('for/0',),('for/1',),()]
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.traps[Inexact] = True
        factors = [term.factor(enc[block][1], exact=True) for block, _, term in terms]
        expected = ['B','A','C']
        values = {label: _sum(_product(enc[block][1], term.value({'choice': label}))
                             for block, _, term in terms) for label in expected}
        assert sorted(values, key=values.get) == expected
        result = solve_ranked({'choice': tuple(expected)}, factors, {'choice':'C'}, 2)
        assert [row['assignment']['choice'] for row in result[:2]] == expected[:2]
        assert [row['score'] for row in result[:2]] == [values[x] for x in expected[:2]]


def test_negative_prices_rejected_and_large_native_counts_stay_exact():
    negative = ((0,'work',objective({'A':'-1'})),)
    with pytest.raises(ValueError, match='Negative visit coefficient'):
        visit_rank_weights(negative, {0:{('for/0',):(1,1)}})
    coeff = 2 ** 83 + 1
    terms = ((0,'work',objective({'A':'1e-64','B':'2e-64'})),)
    _, encoded, _ = visit_rank_weights(terms, {0:{('for/0',):(coeff,coeff)}})
    assert encoded[0] == (Decimal(coeff),Decimal(coeff))


def test_native_visits_bind_raw_module_and_execution_context(tmp_path):
    import json

    from triton.backends.hcu.layout_opt.generator.live_widths import bound_visit_proof

    source = tmp_path / 'input.ttgir'
    source.write_text('''tt.func public @test(%length: i32) {
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  scf.for %i = %zero to %length step %one : i32 {
  }
}
''')
    graph = dict(for_count=1, blocks=[block(0,0,'tt.func'), block(1,1,'scf.for',(0,))])
    abi = tmp_path / 'bound.json'
    visit = dict(kind='scf.for',region='test/0.0',exact_trips=24)
    envelope = dict(schema='hcu-frozen-generator-visits-v1', input_sha256='material',
                    execution_context_sha256='canonical-bound-ABI', structured_control=[visit])
    abi.write_text(json.dumps(envelope))
    same = bound_visit_proof(abi, 'material', 'canonical-bound-ABI')
    visits, _, symbolic = complete_execution(graph, source, structured_visits=same)
    assert visits == {'0':(1,1), '1':(24,24)} and symbolic is None
    assert bound_visit_proof(abi, 'different-material', 'canonical-bound-ABI') is None
    assert bound_visit_proof(abi, 'material', 'different-ABI') is None
    for changed in ([], [visit | {'kind':'scf.if'}]):
        _, _, symbolic = complete_execution(graph, source, structured_visits=changed)
        assert symbolic[1] == {('for/0',): (1,1)}
    abi.write_text('incomplete JSON')
    assert bound_visit_proof(abi, 'material', 'canonical-bound-ABI') is None


def test_exact_sparse_lexicographic_replay_handles_many_decimal_digits():
    from triton.backends.hcu.layout_opt.generator.mixed_layout import Problem
    from triton.backends.hcu.layout_opt.generator.producer_coherent import _warm_score

    fixed = objective({'ordinary':'1e5000','narrow':'2e5000'})
    varying = objective({'ordinary':'1e-5000','narrow':'2e-5000'})
    terms = ((0,'fixed',fixed),(1,'varying',varying))
    coeff = {0:{(): (1,1)},1:{('for/0',): (1,1)}}
    order, enc, precision = visit_rank_weights(terms, coeff)
    ordinary = {'choice':'ordinary'}
    with localcontext() as ctx:
        ctx.prec = precision
        ctx.traps[Inexact] = True
        model = Problem(dict(choice=('ordinary','narrow')), (), ordinary, ordinary, (), [], terms, enc,
                        {}, (), {}, (), coeff, tuple(order), precision)
        warm = _warm_score(model)
        assert warm(()) == model.score(ordinary)
        assert warm((('choice','narrow'),)) == model.score({'choice':'narrow'})

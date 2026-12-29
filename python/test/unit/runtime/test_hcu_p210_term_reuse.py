"""Differential tests for ordered term reuse. All comparisons include Decimal exponent."""
from decimal import Decimal, Inexact, ROUND_HALF_UP, localcontext
from itertools import product

import pytest


def _graph(lexicographic, missing=False):
    from triton.backends.hcu.layout_opt.generator.mixed_layout import Problem, LocalWork, ConversionWork

    domains = {n: ("a", "b", "c") for n in "pqrs"}
    ordinary = dict.fromkeys(domains, "a")
    switch = {"a": "source", "b": "other", "c": "third"}
    target = {"a": "source", "b": "other", "c": "other"}
    price = {(x, y): Decimal("0.1234567890") + Decimal(i)
             for i, (x, y) in enumerate(product(switch.values(), repeat=2))}
    if missing:
        del price["third", "other"]
    terms = (
        (0, "site", LocalWork(("q", "s"), {(x, y): Decimal("9.00120001000032") * (i+1)
                                             for i, (x, y) in enumerate(product("abc", repeat=2))})),
        (1, "conversion", ConversionWork("p", switch, (("q", target), ("r", target), ("q", switch)), price)),
        (0, "constant", LocalWork((), {(): Decimal("3.000")})),
        (1, "fixed", LocalWork(("s",), {("a",): Decimal("1.20"), ("b",): Decimal("1e-14")})),
    )
    counts = {0: (Decimal(1), Decimal("1.024")), 1: (Decimal(1), Decimal("82351.101001001"))}
    symbolic = {0: {(): (1, 1)}, 1: {("for/0",): (1, 1)}} if lexicographic else None
    return Problem(domains, (), ordinary, ordinary, (), [], terms, counts, {}, (), {}, (), symbolic)


def _compare(model, score):
    for values in product("abc", repeat=4):
        g = dict(zip(model.domains, values))
        changed = tuple((k, v) for k, v in g.items() if v != model.ordinary[k])
        expected = model.score(g)
        assert score(changed).as_tuple() == expected.as_tuple()
        assert score(changed[::-1]).as_tuple() == expected.as_tuple()


@pytest.mark.parametrize("visits", [False, True])
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("prec", [7, 28, 80])
def test_weighted_terms_match_ordered_reference(visits, missing, prec):
    from triton.backends.hcu.layout_opt.generator.producer_coherent import _warm_score

    m = _graph(visits, missing)
    with localcontext() as ctx:
        ctx.prec = prec
        _compare(m, _warm_score(m, ordered=True))


def test_lexicographic_products_and_inexact_retry():
    from triton.backends.hcu.layout_opt.generator.producer_coherent import _warm_score

    m = _graph(True)
    m.execution[1] = (Decimal(1), Decimal("4.26e120"))
    with localcontext() as ctx:
        ctx.prec = 24
        ctx.traps[Inexact] = True
        _compare(m, _warm_score(m, ordered=True))


def test_precision_and_rounding_changes_use_current_context():
    from triton.backends.hcu.layout_opt.generator.producer_coherent import _warm_score

    m = _graph(False)
    scoring = _warm_score(m, ordered=True)
    with localcontext() as ctx:
        ctx.prec = 5
        ctx.rounding = ROUND_HALF_UP
        _compare(m, scoring)
    _compare(m, scoring)


def test_unavailable_baseline_does_not_discard_valid_edit():
    from triton.backends.hcu.layout_opt.generator.producer_coherent import _warm_score

    m = _graph(False)
    del m.terms[3][2].table[("a",)]
    score = _warm_score(m, ordered=True)
    assert score(()).is_infinite()
    assert score((("s", "b"),)).is_finite()
    _compare(m, score)


def test_foreign_score_and_term_are_preserved():
    from triton.backends.hcu.layout_opt.generator.producer_coherent import _warm_score

    class Alternate:
        ordinary = {"s": "a"}

        @staticmethod
        def score(plan):
            return Decimal(8 if plan["s"] == "b" else 13)

    assert _warm_score(Alternate(), ordered=True)((("s", "b"),)) == 8

    class Boundary:
        @staticmethod
        def value(plan):
            return Decimal(int(plan["p"] != plan["s"]))

    m = _graph(False)
    m.terms += ((1, "boundary", Boundary()),)
    _compare(m, _warm_score(m, ordered=True))

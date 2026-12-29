from decimal import Decimal
from types import SimpleNamespace

import pytest


diversity = pytest.importorskip("triton.backends.hcu.wave_generator.price_diversity")


def blocked_tile(elements, lanes=64):
    return (f"#ttg.blocked<{{sizePerThread = [{elements}], threadsPerWarp = [{lanes}], "
            "warpsPerCTA = [1], order = [0]}>")


def test_tight_pool_pairs_distinct_thread_tiles_on_same_memory_geometry(monkeypatch):
    ordinary = {name: blocked_tile(1) for name in ("read", "write", "reduce")}
    model = SimpleNamespace(
        ordinary=ordinary,
        domains={
            "read": (blocked_tile(1), blocked_tile(2), blocked_tile(4)),
            "write": (blocked_tile(1), blocked_tile(2), blocked_tile(4), blocked_tile(4, lanes=32)),
            "reduce": (blocked_tile(1), blocked_tile(2)),
        },
        native={"ops": {"read": {"op": "tt.load"}, "write": {"op": "tt.store"},
                        "reduce": {"op": "tt.reduce"}}, "groups": [], "types": {}},
    )

    def row(score, family, **edits):
        return dict(score=Decimal(score), family=family, assignment=ordinary | edits)

    cheapest = row(1, "price-ranked", read=blocked_tile(2))
    order = row(2, "component-order", read=blocked_tile(4))
    first_write = row(3, "coherent-retile", write=blocked_tile(2))
    second_write = row(6, "coherent-retile", write=blocked_tile(4))
    other_lane = row(4, "coherent-retile", write=blocked_tile(4, lanes=32))
    reduction = row(5, "coherent-retile", reduce=blocked_tile(2))
    monkeypatch.setattr(diversity, "coherent_retiled",
                        lambda *_args: [order, first_write, second_write, other_lane, reduction])

    before = diversity.candidate_portfolio(model, [cheapest], 8, reserve_order=True)
    after = diversity.candidate_portfolio(model, [cheapest], 8, reserve_order=True, paired_memory_tiles=True)
    assert before[:4] == [cheapest, order, first_write, reduction]
    assert after[:4] == [cheapest, order, first_write, second_write]
    assert len(after) == len(before)

"""Generate a full pool at one launch geometry, then select by time."""
from dataclasses import dataclass, field

from . import space
from .model import explain

EPS_US = 1e-6


@dataclass(frozen=True)
class Candidate:
    layout: space.Layout
    ir: str = field(repr=False)
    cost_us: float
    request_us: float
    exchange_us: float
    active: str
    initial: bool


def generate(ir, *, shape, grid, scalars=None, device="C550", alignment=128, disjoint=True, timer="throughput"):
    """Score the seed and each alternative. An unsupported member rejects the pool."""
    pool = space.from_ir(ir, shape=shape, grid=grid, scalars=scalars)
    rows = []
    for choice in sorted(pool.choices, key=lambda item: (item != pool.seed, item)):
        text = pool.render(choice)
        report = explain(text, shape=shape, grid=grid, scalars=scalars, device=device, alignment=alignment,
                         disjoint=disjoint, timer=timer)
        rows.append(
            Candidate(choice, text, report["us"], report["request"], report["exchange_us"], report["active"],
                      choice == pool.seed))
    return tuple(rows)


def select(pool):
    """Break numerical ties by memory requests, exchange demand, seed and layout."""
    best = min(item.cost_us for item in pool)
    return min((item for item in pool if item.cost_us <= best + EPS_US), key=lambda item:
               (item.request_us, item.exchange_us, not item.initial, item.layout))


def optimize_layout(ir, **ctx):
    """Return the best candidate in the generated pool. Raise ValueError on refusal."""
    return select(generate(ir, **ctx))

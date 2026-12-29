"""Canonical ownership of logical values in a blocked or projected CTA."""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import prod


@dataclass(frozen=True, slots=True)
class Slot:
    warp: int
    reg: tuple
    # Row-major logical indices in one SIMD register, one per distinct value.
    ids: tuple


def strides(shape):
    return tuple(prod(shape[i + 1:]) for i in range(len(shape)))


def coordinates(shape):
    return product(*(range(x) for x in shape))


def linear(coord, order, extent):
    result = 0
    for d in reversed(order):
        result = result * extent[d] + coord[d]
    return result


def geometry(t):
    """Project away a slice dimension while retaining physical warp IDs."""
    layout = t.layout
    if layout is None:
        if t.shape:
            raise ValueError('tensor without a blocked layout')
        return (), (), (), ()
    axes = [a for a in range(len(layout.size)) if a != layout.dim]
    if len(axes) != len(t.shape):
        raise ValueError('encoding rank mismatch')
    return (tuple(layout.size[a] for a in axes), tuple(layout.threads[a] for a in axes),
            tuple(layout.warps[a] for a in axes), tuple(axes.index(a) for a in layout.order if a in axes))


@lru_cache(maxsize=256)
def slots(t, num_warps):
    if not t.shape:
        return tuple(Slot(w, (), (0, )) for w in range(num_warps))
    layout = t.layout
    if prod(t.shape) > 65536 or min(t.shape) < 1:
        raise ValueError('unsupported CTA tensor size')
    size, threads, warps, order = geometry(t)
    if prod(layout.warps) != num_warps or prod(layout.threads) != 64:
        raise ValueError('inconsistent CTA geometry')
    axes = [a for a in range(len(layout.size)) if a != layout.dim]
    # A sliced dimension or a short extent replicates values across warps.
    # Retain copies for reads / ALU. Stores elect the first owner per element.
    active = tuple(min(w, (d + v * l - 1) // (v * l)) for d, v, l, w in zip(t.shape, size, threads, warps))
    groups = defaultdict(list)
    for coord in coordinates(layout.warps):
        w = linear(coord, layout.order, layout.warps)
        groups[tuple(coord[a] % n for a, n in zip(axes, active))].append(w)
    regs = defaultdict(list)
    for i, idx in enumerate(coordinates(t.shape)):
        owner = tuple(x // (l * v) % u for x, l, v, u in zip(idx, threads, size, warps))
        reg = tuple((x // (l * v * u)) * v + x % v for x, l, v, u in zip(idx, threads, size, warps))
        for w in groups[owner]:
            regs[w, reg].append(i)

    def sort_key(k):
        w, reg = k
        return w, tuple(reg[a] for a in reversed(order))

    return tuple(Slot(w, r, tuple(regs[w, r])) for w, r in sorted(regs, key=sort_key))


@lru_cache(maxsize=128)
def broadcast(source, target):
    if not source:
        return (0, ) * prod(target)
    if len(source) != len(target) or any(x not in (1, y) for x, y in zip(source, target)):
        raise ValueError('invalid broadcast')
    scale = tuple(s if d > 1 else 0 for d, s in zip(source, strides(source)))
    return tuple(sum(i * s for i, s in zip(coord, scale)) for coord in coordinates(target))


def bundles(t, num_warps, offsets, item_bytes, store, *, width_limit=None):
    """A vector can only combine consecutive, equally masked and aligned lanes."""
    if not t.shape:
        yield 0, (0, ), 1
        return
    size, _, _, order = geometry(t)
    axis = order[0]
    width = min(size[axis], 16 // item_bytes)
    if width_limit is not None:
        if type(width_limit) is not int or width_limit not in (1, 2, 4, 8):
            raise ValueError('expected a positive SIMD vector width up to 8')
        width = min(width, width_limit)
    grouped = defaultdict(list)
    seen = set()
    for slot in slots(t, num_warps):
        r = list(slot.reg)
        r[axis] //= width
        ids = slot.ids
        if store:
            ids = tuple(i for i in ids if i not in seen)
            seen.update(ids)
        if ids:
            grouped[slot.warp, tuple(r)].append(ids)
    for (w, _), parts in grouped.items():
        vector = len(parts)
        valid = (vector in (1, 2, 4, 8) and len(set(map(len, parts))) == 1)
        if valid and vector > 1:
            for lane in zip(*parts):
                first = offsets[lane[0]]
                expected = ([None] * vector if first is None else [first + k * item_bytes for k in range(vector)])
                if ((first is not None and first % (vector * item_bytes)) or expected != [offsets[i] for i in lane]):
                    valid = False
                    break
        if valid:
            yield w, tuple(i for part in parts for i in part), vector
        else:
            for ids in parts:
                yield w, ids, 1


def masks(addresses, width, scale):
    """One mask per touched window, including partial and repeated accesses."""
    found = defaultdict(int)
    for a in addresses:
        if a < 0 or a % width:
            raise ValueError('negative or unaligned element offset')
        k, start = divmod(a, scale)
        found[k] |= ((1 << width) - 1) << start
    return tuple(sorted(found.items()))

"""Bounded index sampling for offline diagnostic probes."""

def budgeted_choice_indices(sizes, *, budget, protected=()):
    """Allocate a finite proposal budget before constructing any proposals.

    ``sizes`` describes indexable semantic/source families, including implicit
    products. Protected families preserve existing coverage carriers. Remaining
    slots rotate across the other families; selected indices span each family's
    domain rather than taking its first N members. The returned ranges/tuples
    cost O(families + budget), even for a huge implicit product.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError('budget must be a non-negative integer')
    if any(type(size) is not int or size < 0 for size in sizes.values()):
        raise ValueError('family sizes must be non-negative integers')
    protected = set(protected)
    counts = {key: size if key in protected else 0 for key, size in sizes.items()}
    remaining = max(0, budget - sum(counts.values()))
    active = [key for key, size in sizes.items() if counts[key] < size]
    while remaining and active:
        if remaining < len(active):
            # Cover the entire family domain when it has more classes than
            # slots. In particular, late kernels are not starved.
            positions = (0,) if remaining == 1 else tuple(
                i * (len(active) - 1) // (remaining - 1) for i in range(remaining))
            for position in positions:
                counts[active[position]] += 1
            break
        step = min(remaining // len(active), min(sizes[key] - counts[key] for key in active))
        for key in active:
            counts[key] += step
        remaining -= step * len(active)
        active = [key for key in active if counts[key] < sizes[key]]
    selected = {}
    for key, count in counts.items():
        size = sizes[key]
        if count == size:
            selected[key] = range(size)
        elif count == 1:
            selected[key] = (0,)
        elif count:
            selected[key] = tuple(i * (size - 1) // (count - 1) for i in range(count))
        else:
            selected[key] = ()
    total, kept = sum(sizes.values()), sum(counts.values())
    events = []
    if kept < total:
        events.append({'phase': 'proposal-family-budget', 'budget': budget,
                       'stream': total, 'kept': kept,
                       'dropped_by_family': {repr(key): sizes[key] - counts[key]
                                             for key in sizes if counts[key] < sizes[key]}})
    protected_size = sum(sizes[key] for key in sizes if key in protected)
    if protected_size > budget:
        events.append({'phase': 'legacy-domain-exceeds-budget', 'budget': budget,
                       'legacy_proposals': protected_size})
    return selected, {'stream': total, 'kept': kept, 'truncated': kept < total, 'events': events}

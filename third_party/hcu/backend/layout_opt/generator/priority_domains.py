"""Seed by priced work, then close on compatible physical producer/use ports."""
from collections import defaultdict, deque


def propagate(domains, ordinary, terms, native=None):
    available = {n: set(labels) for n, labels in domains.items()}
    reached = {n: set() for n in domains}
    queue = deque()
    adjacent = defaultdict(set)
    for _, kind, term in terms:
        if kind == 'conversion':
            continue
        node = term.scope[0]
        if len(domains[node]) == 1 or not term.table:
            continue
        # A conditional factor can seed the load with the best observed price
        # per own label. Only the search decides the adjacent pointer assignment.
        floor = {}
        for labels, value in term.table.items():
            floor[labels[0]] = min(floor.get(labels[0], value), value)
        minimum = min(floor.values())
        for label in domains[node]:
            if floor.get(label) == minimum and label not in reached[node]:
                reached[node].add(label)
                queue.append((node, label))
    if native is None:
        edges = ((t.producer,t.result,t.uses) for _, k, t in terms if k == 'conversion')
    else:
        edges = ((g['producer'], g['result'], ((u['op'],u['port']) for u in g['uses']))
                 for g in native['groups'])
    for producer, outputs, uses in edges:
        if len(domains[producer]) == 1:
            continue
        supplied = defaultdict(list)
        for a in domains[producer]:
            supplied[outputs[a]].append(a)
        for consumer, port in uses:
            if consumer == producer or len(domains[consumer]) == 1:
                continue
            for b in domains[consumer]:
                for a in supplied.get(port[b], ()):
                    adjacent[producer,a].add((consumer,b))
                    adjacent[consumer,b].add((producer,a))
    while queue:
        here = queue.popleft()
        for node, label in adjacent[here]:
            if label not in reached[node]:
                reached[node].add(label)
                queue.append((node,label))
    return {n: tuple(l for l in labels if l == ordinary[n] or l in reached[n])
            for n, labels in domains.items()}

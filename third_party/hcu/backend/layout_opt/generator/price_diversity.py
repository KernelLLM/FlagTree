"""Cover different physical layout changes with a price-ranked TTGIR pool."""

from collections import Counter, defaultdict, deque
from functools import lru_cache
import re


FIELDS = ("sizePerThread", "threadsPerWarp", "warpsPerCTA", "order")
ANCHORS = {"tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas", "tt.reduce",
           "tt.scan", "tt.dot", "tt.gather"}


@lru_cache(maxsize=16384)
def blocked(label):
    if not label.startswith("#ttg.blocked<"):
        return None
    fields = dict(re.findall(r"(\w+)\s*=\s*\[([0-9, ]+)\]", label))
    if not all(field in fields for field in FIELDS):
        return None
    return tuple(tuple(int(n) for n in fields[field].split(",")) for field in FIELDS)


def order_neighbor(label, baseline):
    layout, ordinary = blocked(label), blocked(baseline)
    return bool(layout and ordinary and len(ordinary[3]) == 2 and
                layout[:3] == ordinary[:3] and layout[3] == ordinary[3][::-1])


def spread_labels(ranked, baseline, limit, reserve_order=False):
    """Keep the cheapest half, then reserve seeds for overlooked axis choices."""
    targets = [label for label in ranked if label != baseline]
    if len(targets) <= limit:
        return targets
    head = targets[:max(1, limit // 2)]
    if reserve_order and len(head) < limit:
        order = next((label for label in targets if order_neighbor(label, baseline)), None)
        if order is not None and order not in head:
            head.append(order)
    features = {label: set(enumerate(blocked(label) or (label,))) for label in targets}
    seen = set(enumerate(blocked(baseline) or (baseline,)))
    for label in head:
        seen.update(features[label])
    rest = [label for label in targets if label not in head]
    for _ in range(limit - len(head)):
        best = max(rest, key=lambda label: len(features[label] - seen))
        rest.remove(best)
        head.append(best)
        seen.update(features[best])
    return head


def neighboring_layouts(model, nodes):
    neighbors = defaultdict(set)
    for group in model.native["groups"]:
        producer = group["producer"]
        if producer not in nodes:
            continue
        for use in group["uses"]:
            consumer = use["op"]
            if consumer in nodes and consumer != producer:
                neighbors[producer].add(consumer)
                neighbors[consumer].add(producer)
    return neighbors


def coherent_retiled(model, label_order=False):
    """Retile compatible dependency regions with one native Blocked geometry."""
    ops, ordinary = model.native["ops"], model.ordinary
    geometry = {node: {blocked(label): label for label in labels if blocked(label)}
                for node, labels in model.domains.items() if len(labels) > 1}
    neighbors = neighboring_layouts(model, geometry)
    anchors = [node for node in geometry if ops[node]["op"] in ANCHORS]
    if not anchors:
        anchors = list(geometry)
    seen = set()
    covered = defaultdict(set)
    for start in anchors:
        for layout in geometry[start]:
            if start in covered[layout]:
                continue
            reached, queue = {}, deque([start])
            while queue:
                node = queue.popleft()
                if node in reached or layout not in geometry[node]:
                    continue
                reached[node] = geometry[node][layout]
                queue.extend(sorted(neighbors[node] - reached.keys()))
            covered[layout].update(reached)
            edits = tuple((node, label) for node, label in sorted(reached.items()) if ordinary[node] != label)
            if not edits or edits in seen:
                continue
            seen.add(edits)
            assignment = ordinary | dict(edits)
            if any(term.lower(assignment) > term.limit for term in model.constraints):
                continue
            score = model.score(assignment)
            if score.is_finite():
                family = "component-order" if label_order and all(
                    order_neighbor(label, ordinary[node]) for node, label in edits) else "coherent-retile"
                yield dict(assignment=assignment, score=score, exact=False,
                           lower_bound=None, stats={}, family=family)


def candidate_portfolio(model, ranked, limit, propagated=(), reserve_order=False, *,
                        paired_memory_tiles=False, visible_limit=None):
    """Always retain the leading price solution and cover physical variations."""
    from .producer_coherent import FoldOnlyVariations

    variations = FoldOnlyVariations(model)
    ordinary = model.ordinary
    candidates = {}
    baseline = variations.signature(ordinary)
    coherent = list(coherent_retiled(model, reserve_order))
    for row in (*ranked, *coherent, *propagated):
        sig = variations.signature(row["assignment"])
        if sig != baseline and (sig not in candidates or row["score"] < candidates[sig]["score"]):
            candidates[sig] = row
    by_price = sorted(candidates.values(), key=lambda row: row["score"])
    if not by_price:
        return []
    important = [node for node in variations.scope if model.native["ops"][node]["op"] in ANCHORS]
    focus = important or variations.scope
    weights = {"tt.load": 3, "tt.store": 3, "tt.reduce": 2, "tt.dot": 3}

    def features(row):
        a = row["assignment"]
        values = {node: blocked(a[node]) for node in focus if a[node] != ordinary[node]}
        return {(node, field, dimension) for node, layout in values.items()
                for field, dimension in enumerate(layout or (a[node],))}

    head, remaining = by_price[:1], by_price[1:]
    if ranked and ranked[0] != head[0] and ranked[0] in remaining:
        remaining.remove(ranked[0])
        head.insert(0, ranked[0])
    if reserve_order and len(head) < limit:
        orders = [row for row in remaining if row.get("family") == "component-order"]
        if orders:
            def changed_memory(row):
                return sum(model.native["ops"][n]["op"] in {"tt.load", "tt.store"} and
                           row["assignment"][n] != ordinary[n] for n in focus)

            row = min(orders, key=lambda item: (-changed_memory(item), item["score"]))
            remaining.remove(row)
            head.append(row)
    features_by_id = {id(row): features(row) for row in by_price}
    seen = set().union(*(features_by_id[id(row)] for row in head))
    families = Counter(row.get("family", "price-ranked") for row in head)

    def novelty(row):
        new = features_by_id[id(row)] - seen
        return sum(weights.get(model.native["ops"][feature[0]]["op"], 1) for feature in new)

    def memory_geometry(row):
        if row.get("family") != "coherent-retile":
            return None
        assignment = row["assignment"]
        tiles = [(node, blocked(assignment[node])) for node in focus
                 if assignment[node] != ordinary[node]
                 and model.native["ops"][node]["op"] in {"tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas"}]
        if not tiles or any(layout is None for _, layout in tiles):
            return None
        # Pair per-thread tiles only when the memory sites, lane ownership,
        # and axis order match. Keep the other layout families in the pool.
        return (tuple((node, layout[1:]) for node, layout in tiles),
                tuple(layout[0] for _, layout in tiles))

    def include(row):
        remaining.remove(row)
        head.append(row)
        seen.update(features_by_id[id(row)])
        families[row.get("family", "price-ranked")] += 1

    while remaining and len(head) < limit:
        row = max(remaining, key=lambda item: (
            novelty(item), not families[item.get("family", "price-ranked")], -item["score"]))
        include(row)
        if paired_memory_tiles and len(head) == 3 and len(head) < limit:
            geometry = memory_geometry(row)
            if geometry is not None:
                peers = [item for item in remaining if (peer := memory_geometry(item)) is not None
                         and peer[0] == geometry[0] and peer[1] != geometry[1]]
                if peers:
                    include(min(peers, key=lambda item: item["score"]))
    from .settings import register_reduction_pool_enabled
    # Reserve at most one visible slot. The longer shortlist only backs up failed writebacks.
    slots = min(limit, visible_limit) if visible_limit is not None else limit
    if slots >= 2 and len(head) >= slots and register_reduction_pool_enabled():
        from .register_reduction import representative
        alternate = representative(model, coherent)
        if alternate is not None:
            signature = variations.signature(alternate["assignment"])
            if all(variations.signature(row["assignment"]) != signature for row in head[:slots]):
                tail = [row for row in head[slots - 1:] if variations.signature(row["assignment"]) != signature]
                head = [*head[:slots - 1], alternate, *tail]
    return head[:limit]

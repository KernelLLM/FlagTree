"""Static admission of single-call edits after native equivalence is known."""
from collections import defaultdict


def _recipe(name):
    # Direct proposals can have a trailing frontier or a shared descriptor.
    # A coherent propagation can reach one policy through several root labels.
    name = name.removeprefix('post-pipeline:')
    if name.startswith('propagated:') and ':structured:' in name:
        return name.partition(':structured:')[2].partition(':')[0]
    return ':'.join(name.split(':', 2)[:2])


def _local_reason(recipe, waves, original, shared):
    if recipe == 'compute-io-direction':
        return recipe
    if recipe == 'record:shared-atomic-interface' and waves != original:
        return recipe
    if recipe == 'wave:split-m' and (waves == 16 or shared):
        return recipe
    if recipe == 'wave:split-n' and waves >= 8:
        return recipe
    if recipe == 'wave:balanced-mn' and shared:
        return recipe
    return None


def _assignment(variant):
    plan = variant.plan
    tensor = plan.topology, plan.choices, plan.block_argument_encodings
    if variant.late_pipeline:
        # Archived late snapshots used distinct catalogs for each descriptor.
        return tensor, plan.view_choices
    # _plan_supplies adds only the route to the sealed tensor assignment.
    # Only the unprojected plan from this very snapshot can be its control.
    return tensor, variant.structural_mode, plan.catalog_id, plan.compilation_identity


def _recipes(variant, aliases):
    names = {variant.family, *aliases}
    if 'dot_supply' in variant.specification:
        # The representative label names the route. Its input recipes survive
        # in the aliases as <recipe>:dot-supply:<mode>. An ordinary alias is
        # an independent path to the same verified result.
        names = {name for name in names if not name.startswith('dot-supply:')}
        if any(':dot-supply:' not in name for name in names):
            return set()
    return {_recipe(name.partition(':dot-supply:')[0]) for name in names}


def _handoff_edge(intents):
    pins = {intent.boundary.pins for intent in intents
            if intent.variant.strategy == 'handoff:producer-consumer'}
    if len(pins) != 1:
        return None
    roots = pins.pop()
    if len(roots) != 2:
        return None
    producer, consumer = roots
    if len(producer) != 4 or len(consumer) != 4 or producer[3] != consumer[3]:
        return None
    return producer[3], (producer[:3], consumer[:3])


def _port_order(port):
    # Order op2 before op10, keeping distinct ports on the same op separate.
    return len(port[0]), port


def _edge_cover(edges, check_budget):
    """Stable maximum matching, then cover each remaining endpoint once."""
    ordered = sorted(edges, key=lambda e: (_port_order(e[0]), _port_order(e[1])))
    neighbors = defaultdict(list)
    for producer, consumer in ordered:
        neighbors[producer].append(consumer)
    owners = {}
    for start in neighbors:
        check_budget()
        seen = set()
        # The incoming matched edge lets us flip an entire augmenting path
        # without bounding the number of operations by Python's recursion limit.
        stack = [(start, iter(neighbors[start]), None)]
        while stack:
            consumer = next(stack[-1][1], None)
            if consumer is None:
                stack.pop()
                continue
            if consumer in seen:
                continue
            seen.add(consumer)
            if consumer not in owners:
                for producer, _, incoming in reversed(stack):
                    owners[consumer] = producer
                    consumer = incoming
                break
            other = owners[consumer]
            stack.append((other, iter(neighbors[other]), consumer))

    chosen = {(producer, consumer) for consumer, producer in owners.items()}
    covered_producers = set(owners.values())
    covered_consumers = set(owners)
    for producer, consumer in ordered:
        if producer not in covered_producers or consumer not in covered_consumers:
            chosen.add((producer, consumer))
            covered_producers.add(producer)
            covered_consumers.add(consumer)
    return chosen


def _reduce_dense_groups(groups, deferred, distant, check_budget):
    for edges in groups.values():
        producers = {a for a, _ in edges}
        consumers = {b for _, b in edges}
        if len(edges) <= 4 * (len(producers) + len(consumers)):
            continue
        cover = _edge_cover(edges, check_budget)
        for edge, candidates in edges.items():
            for key, sole_recipe in candidates:
                # The distant-LDS rule must not undo endpoint coverage.
                if edge in cover:
                    distant.pop(key, None)
                elif sole_recipe:
                    deferred[key] = 'handoff:dense-pairing'


def deferred_singletons(variants, original, aliases, intents, check_budget, *, reduce_dense_handoffs):
    """Return canonical kernel IDs to omit only when used as a single edit.

    The caller supplies one source's accepted representatives, excluding its
    baseline. Repeated calls share this decision but retain separate bindings.
    """
    deferred = {}
    controls = defaultdict(list)
    distant = {}
    groups = defaultdict(lambda: defaultdict(list))
    for variant in variants:
        check_budget()
        plan = variant.plan
        waves = plan.topology.num_warps
        mode = variant.structural_mode
        projected = 'dot_supply' in variant.specification
        shared = projected or mode.startswith('shared-')
        recipes = _recipes(variant, aliases.get(plan.id, ()))
        if not recipes:
            continue
        if len(recipes) == 1:
            family, = recipes
            reason = _local_reason(family, waves, original, shared)
            if reason:
                deferred[plan.id] = reason
                continue

        if max(waves, original) >= 8 * min(waves, original):
            if shared:
                if not any(r.startswith('planning-baseline') for r in recipes):
                    distant[plan.id] = _assignment(variant)
            elif (variant.native_verification or {}).get('final_layout_verified'):
                ordinary = mode == 'identity' if variant.late_pipeline else not plan.view_choices
                if ordinary:
                    controls[_assignment(variant)].append(plan.id)

        if reduce_dense_handoffs and 'handoff:producer-consumer' in recipes:
            endpoint = _handoff_edge(intents.get(plan.id, ()))
            if endpoint is not None:
                encoding, edge = endpoint
                # Equal mode names can select different supplyN masks.
                group = groups[waves, mode, variant.late_pipeline, plan.view_choices, encoding]
                group[edge].append((plan.id, len(recipes) == 1))

    _reduce_dense_groups(groups, deferred, distant, check_budget)
    for key, assignment in distant.items():
        matches = controls.get(assignment, ())
        if len(matches) == 1 and matches[0] not in deferred and key not in deferred:
            deferred[key] = 'shared:distant-topology'
    return deferred

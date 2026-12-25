"""Static admission of verified edits and speculative handoff covers."""
from collections import defaultdict


def _recipe(name):
    # Direct proposals can have a trailing frontier or a shared descriptor.
    # A coherent propagation can reach one policy through several root labels.
    name = name.removeprefix('post-pipeline:')
    if name.startswith('propagated:') and ':structured:' in name:
        return name.partition(':structured:')[2].partition(':')[0]
    return ':'.join(name.split(':', 2)[:2])


def assignment_key(plan):
    # Match the complete late assignment across descriptor rewrites. The
    # compilation and catalog IDs deliberately differ between these snapshots.
    return plan.topology, plan.choices, plan.block_argument_encodings, plan.view_choices


def _recipes(variant, aliases):
    names = aliases.get(variant.plan.id, ())
    return frozenset((_recipe(variant.family), *(_recipe(name) for name in names)))


def identity_controls(variants, original, aliases, check_budget):
    """Index unique late controls before scheduling descriptor trials."""
    controls = defaultdict(list)
    for variant in variants:
        check_budget()
        if not variant.late_pipeline or variant.structural_mode != 'identity':
            continue
        if not (variant.native_verification or {}).get('final_layout_verified'):
            continue
        family = _recipe(variant.family)
        # Leave controls subject to post-verification handoff coverage
        # to the canonical pass where the complete edge set is available.
        if family == 'handoff:producer-consumer':
            continue
        controls[assignment_key(variant.plan)].append(variant.plan.id)
    return {key for key, ids in controls.items() if len(ids) == 1}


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


def _covers(groups, check_budget):
    for group, edges in groups.items():
        producers = {a for a, _ in edges}
        consumers = {b for _, b in edges}
        if len(edges) <= 4 * (len(producers) + len(consumers)):
            continue
        cover = _edge_cover(edges, check_budget)
        required, optional = set(), set()
        for edge, candidates in edges.items():
            for key, sole_recipe in candidates:
                if edge in cover:
                    required.add(key)
                elif sole_recipe:
                    optional.add(key)
        yield group, required, optional


def handoff_trials(pending, aliases, intents, graph, check_budget):
    """Partition one early, single-call snapshot before native verification.

    Every deferred group carries the witnesses that must survive verification.
    Alias collapse or a failed witness triggers verification of the whole group.
    """
    groups = defaultdict(lambda: defaultdict(list))
    singles = defaultdict(list)
    for key, variant in pending.items():
        check_budget()
        family = _recipe(variant.family)
        if family not in ('handoff:producer-consumer', 'memory:ordered-lane'):
            continue
        sole = all(_recipe(name) == family for name in aliases.get(key, ()))
        actions = intents.get(key, ())
        if family == 'handoff:producer-consumer':
            endpoint = _handoff_edge(actions)
            if endpoint is not None:
                encoding, edge = endpoint
                groups[encoding][edge].append((key, sole))
        elif sole:
            pins = {a.boundary.pins for a in actions if a.variant.strategy == family}
            if len(pins) == 1:
                roots = pins.pop()
                if len(roots) == 1 and len(roots[0]) == 4:
                    singles[roots[0]].append(key)

    for encoding, required, optional in _covers(groups, check_budget):
        # With replicated waves a lane permutation of a short vector
        # already appears at every port of the paired experiment.
        lanes = graph.catalog.get('wave_size', 0) * graph.catalog.get('num_warps', 0)
        for edge in groups[encoding]:
            for port in edge:
                shape = graph.port(*port).get('shape', ())
                if len(shape) == 1 and shape[0] < lanes:
                    optional.update(singles.get((*port, encoding), ()))
        if optional:
            yield required, optional


def _interface_order(row):
    # Exercise the descriptor with the least unrelated changes. Break
    # ties by ordered assignments independently of discovery order.
    extent, variant = row
    plan = variant.plan
    return (extent, variant.family, tuple(p._identity_json for p in plan.choices),
            plan.block_argument_encodings, plan.view_choices)


def _shared_groups(pairs, controls, check_budget):
    """Yield a reduction reason, a required local witness, and its alternatives."""
    groups = defaultdict(list)
    for variant, recipes, snapshot in pairs:
        check_budget()
        plan = variant.plan
        if assignment_key(plan) not in controls:
            continue
        mode = variant.structural_mode
        if snapshot is None:
            continue
        root = mode.partition('@')[2]
        interface = snapshot.interfaces.get((id(variant.specification), root))
        if interface is None:
            continue
        local, replicated, extent = interface
        if replicated:
            yield 'shared:replicated-matrix', None, {plan.id}
            continue
        # In a multi-stage dot pipeline, a partition and a supply recipe
        # can expose exactly the same local reader/writer contract. Keep
        # distinct reduction, natural and other independent experiments.
        if snapshot.multistage and all(name.startswith(('matrix:', 'wave:', 'matrix-', 'mma-'))
                                       or name == 'compute-transport' for name in recipes):
            recipes = frozenset({'matrix-supply'})
        groups[snapshot, mode, recipes, local].append((extent, variant))

    for rows in groups.values():
        if len(rows) < 2:
            continue
        check_budget()
        kept = min(rows, key=_interface_order)[1]
        yield 'shared:repeated-interface', kept.plan.id, {v.plan.id for _, v in rows if v is not kept}


def shared_trials(pending, aliases, snapshot, controls, check_budget):
    """Schedule paired trials only in a single-call descriptor snapshot."""
    pairs = []
    descriptor = None
    for key, variant in pending.items():
        check_budget()
        if variant.specification is snapshot.space.baseline:
            descriptor = key
            continue
        recipes = _recipes(variant, aliases)
        if any(r.startswith('planning-baseline') or r == 'handoff:producer-consumer' for r in recipes):
            continue
        pairs.append((variant, recipes, snapshot))
    if descriptor is None:
        return
    for reason, witness, optional in _shared_groups(pairs, controls, check_budget):
        required = {descriptor} if witness is None else {descriptor, witness}
        yield reason, required, optional


def deferred_singletons(variants, original, aliases, intents, check_budget, *, reduce_dense_handoffs,
                        shared_snapshots=None):
    """Return canonical kernel IDs to omit only when used as a single edit.

    The caller supplies one source's accepted representatives, excluding its
    baseline. Repeated calls share this decision but retain separate bindings.
    """
    deferred = {}
    controls = defaultdict(list)
    pairs = {}
    snapshots = shared_snapshots or {}
    groups = defaultdict(lambda: defaultdict(list))
    for variant in variants:
        check_budget()
        plan = variant.plan
        waves = plan.topology.num_warps
        mode = variant.structural_mode
        shared = mode.startswith('shared-')
        family = _recipe(variant.family)
        recipes = _recipes(variant, aliases)
        verified = (variant.native_verification or {}).get('final_layout_verified')
        if variant.late_pipeline:
            if mode == 'identity' and verified:
                controls[assignment_key(plan)].append(plan.id)
            elif shared and not any(r.startswith('planning-baseline') for r in recipes):
                if verified:
                    pairs[plan.id] = variant, recipes, snapshots.get((waves, mode))

        if reduce_dense_handoffs and family == 'handoff:producer-consumer':
            endpoint = _handoff_edge(intents.get(plan.id, ()))
            if endpoint is not None:
                encoding, edge = endpoint
                group = groups[waves, mode, variant.late_pipeline, encoding]
                group[edge].append((plan.id, len(recipes) == 1))

    for _, required, optional in _covers(groups, check_budget):
        for key in required:
            pairs.pop(key, None)
        for key in optional:
            deferred[key] = 'handoff:dense-pairing'
    available = {key for key, ids in controls.items() if len(ids) == 1 and ids[0] not in deferred}
    eligible = (pair for key, pair in pairs.items() if key not in deferred)
    for reason, _, optional in _shared_groups(eligible, available, check_budget):
        for key in optional:
            deferred[key] = reason
    return deferred


def dense_direct_proposals(proposals, check_budget):
    """Pick a sampling cover before propagation, only with a complete cohort.

    Retain the full simultaneous action and an incident pair per port. Each
    pair still requires propagation and native verification. This is a source
    policy decision and supplies no materialization-equivalence certificate.
    """
    pairs = defaultdict(dict)
    cohorts = []
    for p in proposals:
        if p.origins or p.intent is not None or p.preserve or p.preserve_ports or not p.isolate:
            continue
        if p.reason == 'producer-consumer' and len(p.roots) == 2:
            left, right = p.roots
            if left[3] == right[3]:
                pairs[left[3]][left[:3], right[:3]] = p
        elif p.reason == 'coherent-payload' and len({k[3] for k in p.roots}) == 1:
            cohorts.append(p)
    omitted = set()
    for group in cohorts:
        check_budget()
        left = {p[:3] for p in group.roots if p[1] == 'result'}
        right = {p[:3] for p in group.roots if p[1] == 'operand'}
        if len(left)*len(right) <= 4*(len(left)+len(right)):
            continue
        candidates = pairs[group.roots[0][3]]
        edges = {edge for edge in candidates if edge[0] in left and edge[1] in right}
        if len(edges) != len(left)*len(right):
            continue
        kept = _edge_cover(edges, check_budget)
        omitted.update(id(candidates[edge]) for edge in edges - kept)
    return omitted

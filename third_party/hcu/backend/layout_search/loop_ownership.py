"""Keep pure, shape-preserving loop bodies in their carried layout.

A memory edit can propagate part way around a recurrence. Its resulting
handoffs would then execute at every loop iteration, even though all fields
already enter and leave with the same ownership. Restore only the interior.
"""


def pointwise_regions(graph):
    groups = {op['id']: [] for op in graph.operations.values() if op['name'] == 'scf.for'}
    if not groups:
        return
    for op in graph.operations.values():
        parent = op.get('parent_id')
        if parent in groups and op['name'] != 'scf.yield':
            groups[parent].append(op)
    for loop, body in groups.items():
        shapes = {tuple(p['shape']) for p in graph.operations[loop]['results'] if p.get('tensor')}
        if len(shapes) != 1 or not body:
            continue
        members = {op['id'] for op in body} | {loop}
        inside = []
        for op in body:
            if (op['kind'] != 'transfer' or not op.get('memory_effect_free')
                    or not op['name'].startswith(('arith.', 'math.'))
                    or len(op['results']) != 1 or not op['results'][0].get('tensor')):
                break
            inputs = [p for p in op['operands'] if p.get('tensor')]
            if any(tuple(p['shape']) not in shapes for p in [*inputs, *op['results']]):
                break
            # Other live tensor inputs can have their own profitable
            # placement. Only scalar splats and constants can be replicated
            # here independently of the loop's memory interfaces.
            sources = [graph.producer(p['value_id']) for p in inputs]
            if any(not src or (src[0] not in members and graph.operations[src[0]]['name']
                               not in ('arith.constant', 'tt.splat')) for src in sources):
                break
            inside.append(op['id'])
        else:
            yield loop, tuple(inside)


def ownership_requests(regions, specification, memo):
    """Retain the current plan unless every move has a complete native relation."""
    if not regions or memo is None:
        return ()
    assignments = {op['id']: op for op in specification['operations']}
    pins = []
    for loop, inside in regions:
        targets = {x for x in assignments[loop]['results'] if x}
        if len(targets) != 1:
            continue
        target, = targets
        if not target.startswith(('#ttg.blocked<', '#ttg.linear<')):
            continue
        moves = []
        for oid in inside:
            if assignments[oid]['results'][0] == target:
                continue
            pin = (oid, 'result', 0, target)
            relation = memo.cache.get(pin)
            if not relation or relation.get('block_arguments') or len(relation['configurations']) != 1:
                break
            config, = relation['configurations']
            if config['id'] != oid or any(x and x != target for x in (*config['operands'], *config['results'])):
                break
            moves.append(pin)
        else:
            pins.extend(moves)
    return tuple(pins)

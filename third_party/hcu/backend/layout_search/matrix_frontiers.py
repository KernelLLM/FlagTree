"""Use the dot producer's native parent on its actual downstream fields.

Keep the original conversion edges in the graph. A propagated parent is an
alternative on an existing specification, never a replacement for that base.
"""
from collections import defaultdict

from .candidate_rules import Rule
from .heuristics import _axis, _projected_parents
from .proposal import Proposal, role_ports
from .structural_graph import TensorDataflow


def matrix_fields(graph, rules, memo):
    """Match through data edges and tied SCF fields, never by operation order."""
    if not set(rules).intersection(('matrix', 'collective')):
        return
    producers = {op['id']: p for op in graph.operations.values()
                 if op['name'] == 'tt.dot'
                 for _, p in role_ports(op, 'mma-result') if p.get('matrix_geometry')}
    if not producers:
        return
    flow = TensorDataflow(graph)
    for op in graph.operations.values():
        name = op['name']
        if name == 'tt.reduce' and 'collective' in rules:
            fields = role_ports(op, 'reduce-input')
        elif name == 'scf.for' and 'matrix' in rules:
            fields = (((op['id'], 'result', i), p) for i, p in enumerate(op['results']) if p.get('tensor'))
        elif name in ('tt.store', 'hcug.buffer_store') and 'matrix' in rules:
            fields = role_ports(op, 'store-value')
        else:
            continue
        for key, port in fields:
            value = port['value_id']
            for dot in flow.producers(value, lambda node, side, i: node['id'] in producers):
                parent = producers[dot]
                if (parent['shape'] != port['shape'] or
                        flow.coordinate_component(value) != flow.coordinate_component(parent['value_id'])):
                    continue
                # This request must have reached the field on the immutable
                # graph. A common shape alone is not a transfer proof.
                pin = (*key, parent['encoding'])
                if pin in memo.cache:
                    yield dot, pin, name


def discover_matrix_fields(catalog, graph, rules, memo):
    """One bounded round of survivor projection before the worker freezes."""
    fields = catalog['matrix_fields'] = []
    seen = set()
    for dot, pin, name in matrix_fields(graph, rules, memo):
        fields.append((dot, pin, name))
        if name != 'tt.reduce' or 'collective' not in rules:
            continue
        physical = memo.cache[pin].get('survivor_physical')
        op = graph.operations[pin[0]]
        if not physical or not op['results'] or not op['results'][0].get('tensor'):
            continue
        shape = op['operands'][pin[2]]['shape']
        result = dict(op['results'][0], physical=physical)
        for encoding, priority in _projected_parents(shape, _axis(op, shape), result):
            request = (pin[0], 'result', 0, encoding)
            if request not in seen:
                seen.add(request)
                yield Proposal((request,), 'collective', 'matrix-survivor-projection',
                               isolate=True, witness=(dot, priority))


def replay_matrix_fields(space, candidate):
    """Try individual field choices and one coherent choice per producer."""
    spec = candidate.specification
    assignments = {op['id']: op for op in spec['operations']}
    related = defaultdict(dict)
    for dot, pin, name in space.catalog['matrix_fields']:
        op, side, index, parent = pin
        # Keep the reached parent as a transfer option even when this base
        # changed the instruction. Also try its actual parent if certified.
        for enc in dict.fromkeys((parent, assignments[dot]['results'][0])):
            request = (op, side, index, enc)
            if (request not in space.inference.cache or
                    assignments[op][side + 's'][index] == enc):
                continue
            related[dot, enc][request] = Rule.COLLECTIVE if name == 'tt.reduce' else Rule.MATRIX
    for (dot, _), group in related.items():
        requests = [(key,) for key in group]
        if len(group) > 1:
            requests.append(tuple(group))
        for roots in requests:
            rule = group[roots[0]]
            action = Proposal(roots, rule.code, 'matrix-field', isolate=True)
            try:
                result = space._derive(action, spec)
            except ValueError as error:
                space.statistics['propagation_rejections'] += 1
                reason = str(error)
                space.rejection_reasons[reason] = space.rejection_reasons.get(reason, 0) + 1
                continue
            projected = candidate.frontier(result, 'matrix-field', rule=rule)
            attribution = projected.attribution
            for root in roots:
                attribution = attribution.trace(group[root], 'matrix-field', (root,), witness=(dot,))
            yield space._built(result, projected.aliases, projected.intent.step(
                ('matrix-field', dot, roots)), attribution)

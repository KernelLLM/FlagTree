"""Freeze one native relation graph. Only natural arrivals feed guidance."""
from contextlib import nullcontext
from dataclasses import asdict

from .budget import check_deadline
from .candidate_intents import adapt_source
from .candidate_rules import HEURISTIC_RULES, Rule, source_rule
from .coordinates import coordinate_requests
from .guidance import propose_from_arrivals
from .heuristics import natural_roots, proposals
from .proposal import Proposal, role_ports
from . import program_packets
from .propagation import GraphIndex, InferenceMemo, close_layout_candidates
from .structural_graph import compute_ownership, restrict_compute_sources


def _sources(catalog, graph, natural, rules, guide):
    """Catalog and arrival values supply typed slots, including replay-only pins."""
    if guide and set(rules).intersection(('memory', 'collective', 'record', 'matrix', 'handoff')):
        guided = propose_from_arrivals(catalog, natural, guide)
    else:
        guided = []
    terminals = set(catalog['source_ownership']['owned_stores']) if 'matrix' in rules else set()
    for op in catalog['operations']:
        if op['id'] in terminals:
            for key, port in role_ports(op, 'store-value'):
                if target := port.get('terminal_canonical'):
                    guided.append(dict(request=[*key, target], family='matrix-terminal-canonical',
                                       arrivals=[port['encoding']], mode='direct', encoding_kind='blocked',
                                       physical=port.get('terminal_canonical_physical')))
        for side, field in (('operand', 'operands'), ('result', 'results')):
            for index, port in enumerate(op[field]):
                if 'candidates' not in port:
                    continue
                retained = []
                for item in port['candidates']:
                    root = op['id'], side, index, item['encoding']
                    if item['family'] == 'baseline':
                        retained.append(item)
                        continue
                    rule = source_rule(adapt_source(op, port, root, item['family']))
                    # Native field packing emits the record width (and the
                    # store transaction width) as transport seeds. They are
                    # required inputs of the closed record template even
                    # when independent memory sweeps are off in this view.
                    if (op.get('packing_fields', 0) > 1 and op.get('packing_ids') and
                            catalog.get('structural_mode') in ('inputs', 'outputs', 'all') and
                            item['family'].startswith('memory-register-group-') and 'record' in rules):
                        rule = Rule.RECORD
                    if rule.code in rules:
                        retained.append(item)
                        yield Proposal((root,), rule.code, item['family'], template_source=True)
                port['candidates'] = retained
    for item in guided:
        root = tuple(item['request'])
        op, port = graph.operations[root[0]], graph.port(*root[:3])
        families = []
        for family in item.get('families', (item['family'],)):
            rule = source_rule(adapt_source(op, port, root, 'guided-' + family, (item,)))
            if rule.code in rules:
                families.append(family)
                yield Proposal((root,), rule.code, family, template_source=True)
        if families:
            catalog['experience_requests'].append(dict(item, families=families, family=families[0]))


def discover_closure(catalog, infer, request_cap, *, rules=HEURISTIC_RULES,
                     wave_requests=(), guide=None, memo=None, graph=None,
                     ownership=None, checkpoint=None, deadline=None):
    check = (lambda: check_deadline(deadline)) if deadline is not None else None
    if check:
        check()
    graph = graph or GraphIndex(catalog)
    catalog['source_ownership'] = ownership or compute_ownership(catalog, graph)
    catalog['heuristic_rules'] = list(rules)
    catalog['experience_requests'] = []
    if rules:
        restrict_compute_sources(catalog, catalog['source_ownership'])
    memo = memo or InferenceMemo(infer, coupled_reductions=(
        op['id'] for op in catalog['operations'] if op.get('kind') == 'reduction-input'))
    checkpoint = checkpoint or (lambda _: nullcontext())

    def extend(initial, roots):
        return close_layout_candidates(catalog, memo, domain_cap=None, request_cap=request_cap,
            include_candidates=False, seed_kinds=(), graph=graph, initial=initial,
            additional_requests=roots, check_budget=check)

    with checkpoint('natural-closure'):
        natural = extend(None, ((root, 'natural-anchor') for root in natural_roots(catalog)))
    closure = natural
    from .matrix_probes import masked_publications
    frontiers = (('reduction_order_pins', 'collective', catalog.get('reduction_order_requests', ())),
                 ('masked_matrix_stores', 'matrix', tuple(masked_publications(catalog))))
    for key, rule, requests in frontiers:
        if requests and not closure.truncated:
            closure = extend(closure, ((tuple(pin), rule) for pin in requests))
            catalog[key] = [tuple(pin) for pin in requests if tuple(pin) in memo.cache]
    requested = []
    if not natural.truncated:
        with checkpoint('heuristic-proposals'):
            if catalog.get('structural_mode') in program_packets.SCOPED:
                requested.extend(program_packets.proposals(catalog, rules))
            else:
                requested.extend(_sources(catalog, graph, natural, rules, guide))
                requested.extend(proposals(catalog, graph, natural, rules, wave_requests=wave_requests, deadline=deadline))
                if {'collective', 'memory'} <= set(rules):
                    from .reduction_order import state_row_owners
                    requested.extend(state_row_owners(catalog))
        with checkpoint('heuristic-closure'):
            pins = {}
            for action in requested:
                for pin in action.roots:
                    pins.setdefault(pin, action.rule)
            if pins:
                closure = extend(closure, pins.items())
        if 'record' in rules and not closure.truncated:
            with checkpoint('coordinate-closure'):
                projected = coordinate_requests(catalog, closure, coordinates=graph.coordinates)
                if projected:
                    catalog['experience_requests'].extend(projected)
                    extra = [Proposal((tuple(row['request']),), 'record', row['family'], template_source=True)
                             for row in projected]
                    requested.extend(extra)
                    closure = extend(closure, ((p.roots[0], p.rule) for p in extra))

    counts = {rule: {'proposed': 0, 'locally_accepted': 0} for rule in rules}
    accepted = {}
    for action in requested:
        counts[action.rule]['proposed'] += 1
        if all(pin in memo.cache and pin[3] in closure.port_domains.get(pin[:3], ()) for pin in action.roots):
            counts[action.rule]['locally_accepted'] += 1
            if not action.template_source:
                accepted.setdefault((action.roots, action.policy), []).append(action)
    # Keep every witness. Only ordered pins and their cut share a local request.
    catalog['heuristic_proposals'] = [asdict(group[0]) | {'origins': [asdict(p) for p in group[1:]]}
                                      for group in accepted.values()]
    report = {'rules': counts, 'natural_requests': natural.requests, 'requests': closure.requests,
              'distinct_requests': len(accepted), 'native_inference_calls': memo.native_calls,
              'inference_cache_hits': memo.cache_hits, 'truncated': closure.truncated}
    if closure.truncated:
        report['incomplete_reason'] = 'native-request-cap'
    return closure, memo, report

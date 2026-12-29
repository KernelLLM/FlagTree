"""Finite experience requests fed by the natural-anchor bidirectional closure.

No operator names, references, latency scores or complete plans enter here.
Native guidance proposes encodings; only native inference and the existing
bidirectional closure can make them legal. Guidance is applied once to natural
arrivals, never recursively to its own descendants.
"""
from .contracts import ContractError
from .physical_layout import PhysicalLayoutIndex
from .candidate_intents import adapt_family, SourceKind
from .candidate_regions import CandidateFacts


def propose_from_arrivals(catalog, closure, guide):
    physical = PhysicalLayoutIndex(catalog)
    facts = CandidateFacts(catalog)
    ownership = facts.compute
    dominated = set(ownership.get('owned_loads', ())) | set(ownership.get('owned_stores', ()))
    computed = set(ownership.get('owned_reductions', ())) | set(ownership.get('partial_sum_roots', ()))
    proposals = {}
    for op in catalog['operations']:
        if op['id'] in computed: continue
        roles = op.get('semantic_roles', {})
        for role in ('load-value', 'store-value', 'reduce-input'):
            for ref in roles.get(role, ()):
                side, index = ref['side'], ref['index']
                key = op['id'], side, index
                port = op['operands' if side == 'operand' else 'results'][index]
                if not port.get('tensor'): continue
                arrivals = closure.port_domains.get(key, {})
                seen = set()
                for encoding in sorted(arrivals):
                    arrival_key = physical.port_key(port, encoding)
                    if arrival_key in seen: continue
                    seen.add(arrival_key)
                    for proposal in guide(*key, encoding):
                        if not isinstance(proposal.get('encoding'), str) or not proposal.get('family'):
                            raise ContractError('Malformed native guidance proposal')
                        byte_frontier = adapt_family(proposal['family']).kind == SourceKind.MATRIX_BYTE
                        if byte_frontier and not ownership.get('matrix_roots'): continue
                        if op['id'] in dominated and adapt_family(proposal['family']).kind not in (SourceKind.ADDRESS_AXIS, SourceKind.COMPUTE_AXIS) and not byte_frontier:
                            continue
                        if proposal['encoding'] == encoding and proposal['family'] != 'compute-axis-warp-baseline': continue
                        request = (*key, proposal['encoding'])
                        # Keep every source, even when two rules arrive at the
                        # same request. Native closure validates it only once.
                        entry = proposals.setdefault(request, {
                            'request': list(request), 'family': proposal['family'],
                            'arrivals': [], 'families': [],
                            'physical': proposal.get('physical'),
                            'encoding_kind': proposal.get('encoding_kind'),
                            'mode': proposal.get('mode', 'direction' if (adapt_family(proposal['family']).kind == SourceKind.FOOTPRINT or
                                adapt_family(proposal['family']).kind == SourceKind.ADDRESS_AXIS and adapt_family(proposal['family']).parameters[:1] == ('direction',)) else 'direct'),
                        })
                        source = dict(proposal, parent_request=proposal.get('parent_request', [*key, encoding]),
                                      proof_origin='native-guidance')
                        if source not in entry.setdefault('native_sources', []):
                            entry['native_sources'].append(source)
                        for field in ('projection_parent', 'projection_axis', 'geometry', 'matrix_input_roles'):
                            if field in proposal:
                                entry[field] = proposal[field]
                        if encoding not in entry['arrivals']: entry['arrivals'].append(encoding)
                        if proposal['family'] not in entry['families']:
                            entry['families'].append(proposal['family'])
    return list(proposals.values())

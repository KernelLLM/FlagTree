"""Structural exploration: projection synthesis and conversion-cut policies.

Two mechanisms of the propagation engine (E) live here:

* Slice-parent synthesis (E projection edges): for a reduction whose result
  carries a slice encoding, enumerate canonical parents of the *input* shape
  and attach the projected slice encodings to the result port.  The child
  constraint back-solves the parent; the projected axis is read from the
  port's own native slice encoding, so no shape guessing occurs.
* Conversion-cut policies (E conflict clause): an ordered, deduplicated
  family of boundary placements so a propagation conflict becomes
  alternative plans (preserve the producer, preserve the consumer, convert
  on the low-precision side) rather than a rejection.

Atomic-value endpoints need no dedicated machinery: they are plain blocked
ports and are covered by the anchor domain's (R1) role filter.
"""
from __future__ import annotations

from ..propagation import PropagationPolicy
from .canonical_grid import iter_canonical_bucket_grid
from ..layout_encodings import parse_slice, slice_encoding, SliceSpec


def slice_parent_request_streams(catalog, *, num_warps=None, max_points=24):
    """Requests for slice results whose parents come from the input grid.

    Only reduction pairs are synthesized: the input port supplies the parent
    shape and the result port supplies the projected axis.  Other slice
    occurrences are left to their native closure (recorded as unknown, never
    guessed).
    """
    wave_size = catalog.get('wave_size', 64) or 64
    if num_warps is None:
        num_warps = catalog.get('candidate_stage', {}).get('topology') or \
            catalog.get('num_warps', 1)
    seen = set()
    for op in catalog['operations']:
        if op.get('kind') != 'reduction-input':
            continue
        roles = op.get('semantic_roles', {})
        inputs = [(ref['side'], ref['index']) for ref in roles.get('reduce-input', ())]
        outputs = [(ref['side'], ref['index']) for ref in roles.get('reduce-result', ())]
        if not inputs or not outputs:
            continue
        in_side, in_index = inputs[0]
        input_port = op['operands' if in_side == 'operand' else 'results'][in_index]
        shape = tuple(input_port.get('shape', ()))
        if len(shape) - 1 < 1:
            continue
        for out_side, out_index in outputs:
            ports = op['operands' if out_side == 'operand' else 'results']
            if out_index >= len(ports):
                continue
            port = ports[out_index]
            if not port.get('tensor'):
                continue
            natural = parse_slice(port.get('encoding', ''))
            if natural is None or port.get('encoding_kind') not in (None, 'slice'):
                continue
            dim = natural.dim
            if not 0 <= dim < len(shape):
                continue
            key = op['id'], out_side, out_index
            if key in seen:
                continue
            seen.add(key)
            def requests(key=key, shape=shape, dim=dim):
                for spec in iter_canonical_bucket_grid(shape, num_warps=num_warps,
                        wave_size=wave_size, max_points=max_points):
                    yield ((*key, slice_encoding(SliceSpec(dim, spec))), 'structure-slice-parent')
            yield key, requests()


def slice_parent_requests(catalog, *, num_warps=None, max_points=24, request_cap=2048):
    requests = []
    if request_cap < 1:
        return requests
    for _key, stream in slice_parent_request_streams(catalog,
            num_warps=num_warps, max_points=max_points):
        for request in stream:
            requests.append(request)
            if len(requests) >= request_cap:
                return requests
    return requests


def conversion_cut_policies():
    """Ordered boundary-placement family for exploration roots (E conflict).

    Deduplication by effective preserved set happens in the candidate space
    through the existing ``_distinct_policies`` machinery; the order fixes a
    deterministic expansion preference: free propagation first, then frozen
    anchors, then store-side and low-precision-side conversion cuts.
    """
    return (
        ('cut:free', PropagationPolicy()),
        ('cut:preserve-anchors', PropagationPolicy(preserve_other_anchors=True)),
        ('cut:preserve-stores', PropagationPolicy(preserve_stores=True)),
        ('cut:preserve-low-precision', PropagationPolicy(preserve_narrowing_casts=True)),
    )

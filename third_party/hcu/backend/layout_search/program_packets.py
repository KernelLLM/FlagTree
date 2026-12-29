"""Rebuild compatible packet owners after changing a program's footprint.

Use the new data ports, never the coordinates of a previous snapshot. This
frontier is intentionally joint. It does not cross an independent per-port
sweep with each grid transformation.
"""

from math import prod

from . import cta_partition
from .layout_encodings import BlockedSpec, blocked_encoding, parse_blocked
from .proposal import Proposal, data_ports, global_memory, role_ports
from .trial_geometry import _site

SCOPED = frozenset((*cta_partition.GROUPS, *cta_partition.FOLDS, *cta_partition.WORK_TILES)) - {cta_partition.BRANCH_PAIR}


def _owners(shape, bits, vector, waves, wave_size, *, reduce_rows=False):
    """Cover the row in one packet per lane or two adjacent segments."""
    if bits not in (8, 16, 32) or len(shape) not in (1, 2):
        return
    threads = wave_size * waves
    size = prod(shape)
    if not size or size % threads:
        return
    per_lane = size // threads
    for width in (128, 64, 32):
        grain = width // bits
        if not grain or grain > min(vector, per_lane) or per_lane % grain:
            continue
        if len(shape) == 1:
            yield BlockedSpec((grain,), (wave_size,), (waves,), (0,))
            continue
        rows, columns = shape
        if columns % grain:
            continue
        lanes = min(wave_size, columns // grain)
        for span in (lanes, lanes // 2):
            if not span or wave_size % span or columns % (grain * span):
                continue
            if span * width < min(512, columns * bits):
                continue
            row_lanes = wave_size // span
            # Independent streams may split a wide row between waves.
            # A reduction keeps all of its partial values in one wave.
            horizontal = min(waves, columns // (grain * span))
            for across in (1,) if reduce_rows or horizontal == 1 else (1, horizontal):
                if waves % across:
                    continue
                row_waves = waves // across
                if rows % (row_lanes * row_waves):
                    continue
                remaining = rows // (row_lanes * row_waves)
                # A row reduction can keep all of its independent outputs
                # adjacent in registers, even on a narrow read packet.
                heights = (1, 2, remaining) if reduce_rows and remaining % 2 == 0 else (1,)
                for height in dict.fromkeys(heights):
                    yield BlockedSpec((height, grain), (row_lanes, span), (row_waves, across), (1, 0))


def proposals(catalog, rules):
    mode = catalog['structural_mode']
    if mode not in SCOPED:
        return
    proof = catalog.get('structural_proof', {}).get('partition', {})
    if proof.get('kind') == 'rows' and proof.get('program_order'):
        return
    if mode in cta_partition.GROUPS:
        # Retain the smaller serial controls. Study packet alternatives
        # where one physical CTA can actually amortize a dispatch.
        volume = proof.get('programs_per_cta', 0) * proof.get('transfer_bytes', 0)
        if volume < cta_partition.DISPATCH_BYTES or proof.get('branched'):
            return
        if (
            proof.get('mapping') == 'rows'
            and volume < 2 * cta_partition.DISPATCH_BYTES
            and proof['largest_tile'] <= catalog['wave_size']
        ):
            return
    if any(op.get('kind') in ('coupled-compute', 'hard-atomic') for op in catalog['operations']):
        return
    sites = []
    for op in catalog['operations']:
        if not global_memory(op):
            continue
        for key, port in data_ports(op):
            role = 'load-value' if key[1] == 'result' else 'store-value'
            site = _site(op, role, port, False)
            if site.size > 1 and not site.broadcast:
                sites.append((key, site))
    size = max((site.size for _, site in sites), default=0)
    payload = [(key, site) for key, site in sites if site.size == size]
    if not payload or len({(site.shape, site.axis, site.bits) for _, site in payload}) != 1:
        return
    first = payload[0][1]
    if first.axis != len(first.shape) - 1 or any(not parse_blocked(site.natural) for _, site in payload):
        return
    limit = min(site.vector for _, site in payload)
    reductions = []
    for op in catalog['operations']:
        for key, port in role_ports(op, 'reduce-input'):
            site = _site(op, 'reduce-input', port, False)
            if site.shape == first.shape and site.axis == first.axis:
                reductions.append((key, site))
            break
    for owner in _owners(
        first.shape, first.bits, limit, catalog['num_warps'], catalog['wave_size'], reduce_rows=bool(reductions)
    ):
        encoding = blocked_encoding(owner)
        for rule, ports in (('memory', payload), ('collective', reductions)):
            if rule not in rules or not any(site.natural != encoding for _, site in ports):
                continue
            roots = tuple((*key, encoding) for key, _ in ports)
            witness = (first.shape, owner.size_per_thread, owner.threads_per_warp, owner.warps_per_cta)
            yield Proposal(roots, rule, 'program-packet', witness=witness)
            if not reductions and len(sites) > len(payload) and rule == 'memory':
                # A short scale/bias vector has a separate transaction width.
                # Compare propagating through it with keeping its own loads.
                yield Proposal(roots, rule, 'program-packet-boundary', isolate=True, witness=witness)

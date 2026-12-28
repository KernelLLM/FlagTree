"""Compact transport for an ordered, frozen native layout closure."""

from collections import Counter
from dataclasses import dataclass, field

from .contracts import ContractError


@dataclass(frozen=True)
class TopologySeed:
    """All input from the reference topology needed by one independent job."""
    wave: int
    matrix_tiles: int = 0
    controls_reason: str | None = None
    early: tuple = ()
    late: tuple = ()

    def requests(self, late_pipeline, mode):
        if mode == 'identity' or mode.startswith('shared-'):
            return self.late if late_pipeline else self.early
        return ()


@dataclass
class TopologyResult:
    """One topology's private discovery log, merged in proposal order."""
    contexts: list = field(default_factory=list)
    responses: list = field(default_factory=list)
    diagnostics: list = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)
    followups: tuple = ()
    original: object = None
    discovery_complete: bool = True
    native_verification_complete: bool = True
    final_layout_verification_complete: bool = True

    def commit(self, report, totals, spaces):
        report['native_discovery_responses'].extend(self.responses)
        report['diagnostics'].extend(self.diagnostics)
        report['discovery_complete'] &= self.discovery_complete
        report['native_verification_complete'] &= self.native_verification_complete
        report['final_layout_verification_complete'] &= self.final_layout_verification_complete
        totals.update(self.stats)
        for _, context, _ in self.contexts:
            if context.shared is not None:
                # Descriptor trials run later on the ordered coordinator.
                context.shared.stats = totals
        spaces.extend(self.contexts)


def pack_discovery(response):
    symbols = {}
    ports = {}

    def symbol(value):
        return None if value is None else symbols.setdefault(value, len(symbols))

    def port(operation, side, index):
        key = symbol(operation), symbol(side), index
        return ports.setdefault(key, len(ports))

    def request(fields):
        return [port(*fields[:3]), symbol(fields[3])]

    def relation(record):
        packed = dict(record)
        packed['configurations'] = [
            [symbol(config['id']), list(map(symbol, config['operands'])), list(map(symbol, config['results']))]
            if set(config) == {'id', 'operands', 'results'} else config
            for config in record['configurations']
        ]
        if 'equivalent_requests' in record:
            packed['equivalent_requests'] = [request(fields) for fields in record['equivalent_requests']]
        if 'block_arguments' in record:
            packed['block_arguments'] = [[symbol(arg), symbol(encoding)]
                                         for arg, encoding in sorted(record['block_arguments'].items())]
        return packed

    closure = response['closure']
    domains = [[port(row['operation'], row['side'], row['index']),
                [[symbol(encoding), symbol(family)] for encoding, family in sorted(row['encodings'].items())]]
               for row in closure['port_domains']]
    packed = dict(response, closure=dict(closure, port_domains=domains,
                                        local_configurations=[relation(row) for row in closure['local_configurations']]))
    packed['inference_requests'] = [[request(key), index] for key, index in response['inference_requests']]
    packed['inference_rejections'] = [[request(key), symbol(reason)]
                                     for key, reason in response.get('inference_rejections', ())]
    packed['closure_encoding'] = {'version': 1, 'symbols': list(symbols), 'ports': list(ports)}
    return packed


def unpack_discovery(response):
    encoding = response.get('closure_encoding')
    if encoding is None:
        return response
    if encoding.get('version') != 1:
        raise ContractError('Unsupported discovery closure encoding')
    symbols = encoding['symbols']
    ports = [(symbols[operation], symbols[side], index) for operation, side, index in encoding['ports']]

    def symbol(index):
        return None if index is None else symbols[index]

    def request(fields):
        port, layout = fields
        return [*ports[port], symbol(layout)]

    def relation(record):
        expanded = dict(record)
        expanded['configurations'] = [
            {'id': symbol(config[0]), 'operands': list(map(symbol, config[1])),
             'results': list(map(symbol, config[2]))} if isinstance(config, list) else config
            for config in record['configurations']
        ]
        if 'equivalent_requests' in record:
            expanded['equivalent_requests'] = [request(fields) for fields in record['equivalent_requests']]
        if 'block_arguments' in record:
            expanded['block_arguments'] = {symbol(arg): symbol(layout) for arg, layout in record['block_arguments']}
        return expanded

    closure = response['closure']
    domains = []
    for index, layouts in closure['port_domains']:
        operation, side, ordinal = ports[index]
        domains.append({'operation': operation, 'side': side, 'index': ordinal,
                        'encodings': {symbol(layout): symbol(family) for layout, family in layouts}})
    expanded = dict(response, closure=dict(closure, port_domains=domains,
                                           local_configurations=[relation(row) for row in closure['local_configurations']]))
    expanded['inference_requests'] = [[request(key), index] for key, index in response['inference_requests']]
    expanded['inference_rejections'] = [[request(key), symbol(reason)]
                                       for key, reason in response['inference_rejections']]
    expanded.pop('closure_encoding')
    return expanded


def shared_snapshot_key(compiler, request):
    """Post-materialization recipes see exactly the same unmodified late graph."""
    mode = request.get('structural_mode', 'identity')
    if not request.get('late_pipeline') or (mode != 'identity' and not mode.startswith('shared-')):
        return None
    from .contracts import identity
    return identity((compiler.catalog['module_fingerprint'], compiler.codegen_identity,
                     request['source_sha256'], request['options'],
                     tuple(request.get(k) for k in ('candidate_policy', 'controls_only', 'catalog_seeds', 'wave_requests', 'request_cap', 'original_num_warps', 'dedicated_matrix'))))


class SharedDiscovery:
    """One topology at a time. Never reuse a structural certificate or compilation ID."""
    def __init__(self):
        self.key = None
        self.response = None

    def expand(self, result, mode):
        if result.get('reuse_shared_closure'):
            if self.key is None or self.key != result.get('shared_snapshot_key'):
                raise ContractError('Stale shared discovery response')
            catalog = self.response['catalog']
            stage = dict(catalog['candidate_stage'], representation=mode)
            return dict(self.response, **result, catalog=dict(catalog, candidate_stage=stage, structural_mode=mode))
        response = unpack_discovery(result)
        if result.get('shared_snapshot_key'):
            self.key = result['shared_snapshot_key']
            self.response = response
        return response

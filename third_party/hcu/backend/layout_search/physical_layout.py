"""Conservative keys from native ordered LinearLayout evidence.

This is not a layout parser or a performance estimate. Unknown encodings retain
text identity. Only Blocked/Linear representations with the same fully ordered
resource mapping can alias; Slice/dot/MMA relationships remain explicit.
"""
from __future__ import annotations
import hashlib
import json
from .contracts import ContractError, canonical_value
from .configurations import FrozenConfiguration, configuration_key

_RESOURCES = ('register', 'lane', 'warp', 'block')
_PLAIN = frozenset(('blocked', 'linear'))


def ordered_physical_key(shape, physical):
    """Preserve basis position, zeros, replication, and every logical axis."""
    shape = tuple(shape)
    if any(type(n) is not int or n < 1 for n in shape):
        raise ContractError('Physical layout evidence requires a positive tensor shape')
    if set(physical) != set(_RESOURCES):
        raise ContractError('Physical layout evidence must contain all resource dimensions')
    dimensions = []
    for name in _RESOURCES:
        bases = []
        for basis in physical[name]:
            if len(basis) != len(shape) or any(type(x) is not int or x < 0 for x in basis):
                raise ContractError('Physical layout basis does not match its tensor domain')
            bases.append(tuple(basis))
        dimensions.append(tuple(bases))
    return shape, tuple(dimensions)


class PhysicalLayoutIndex:
    """Index only native-proven mappings, never extrapolate across shapes."""
    def __init__(self, catalog):
        self.encodings = {}
        self.kinds = {}
        self.geometries = {}
        self.ports = {}
        self.nominal_ports = set()
        self.arguments = {}
        self._key_namespace = object()
        self._configuration_tokens = {}
        self._physical_configuration_tokens = {}
        self._argument_tokens = {}
        self._physical_argument_tokens = {}
        self._configuration_json = {}
        for op in catalog['operations']:
            for side, role in (('operand', 'operands'), ('result', 'results')):
                for i, port in enumerate(op[role]):
                    if not port.get('tensor'): continue
                    self.ports[(op['id'], side, i)] = port
                    if op.get('name') in ('tt.scan', 'tt.dot', 'tt.dot_scaled'):
                        self.nominal_ports.add(id(port))
                    value = port.get('value_id', '')
                    if '.region' in value and '.arg' in value:
                        self.arguments[value] = port
                    for entry in (port, *port.get('candidates', ())):
                        if entry.get('geometry'):
                            self.geometries[(self._domain(port), entry['encoding'])] = entry['geometry']
                        if entry.get('encoding_kind'):
                            self.kinds[(self._domain(port), entry['encoding'])] = entry['encoding_kind']
                        if entry.get('encoding_kind') not in _PLAIN or 'physical' not in entry:
                            continue
                        key = self._domain(port), entry['encoding']
                        mapping = ordered_physical_key(port['shape'], entry['physical'])
                        previous = self.encodings.setdefault(key, mapping)
                        if previous != mapping:
                            raise ContractError('Native physical evidence is inconsistent for one typed encoding')
        for entry in catalog.get('experience_requests', ()):
            op, side, index, encoding = entry['request']
            port = self.ports[(op, side, index)]
            if entry.get('geometry'):
                self.geometries[(self._domain(port), encoding)] = entry['geometry']
            if entry.get('encoding_kind'):
                self.kinds[(self._domain(port), encoding)] = entry['encoding_kind']
            if entry.get('encoding_kind') not in _PLAIN or entry.get('physical') is None:
                continue
            mapping = ordered_physical_key(port['shape'], entry['physical'])
            previous = self.encodings.setdefault((self._domain(port), encoding), mapping)
            if previous != mapping:
                raise ContractError('Guidance physical evidence disagrees with native catalog')

    @staticmethod
    def _domain(port):
        return tuple(port.get('shape', ())), port.get('element_type', port.get('type'))

    def port_key(self, port, encoding):
        if id(port) in self.nominal_ports:
            return 'encoding', encoding
        mapping = self.encodings.get((self._domain(port), encoding))
        return ('physical', mapping) if mapping is not None else ('encoding', encoding)

    def request_key(self, request):
        op, side, index, encoding = request
        return op, side, index, self.port_key(self.ports[(op, side, index)], encoding)

    def specification_key(self, spec):
        operations = []
        for op in spec['operations']:
            roles = []
            for side, role in (('operand', 'operands'), ('result', 'results')):
                values = []
                for i, encoding in enumerate(op[role]):
                    port = self.ports.get((op['id'], side, i))
                    values.append(self.port_key(port, encoding) if port else ('scalar', encoding))
                roles.append(tuple(values))
            operations.append((op['id'], *roles))
        arguments = tuple((name, self.port_key(self.arguments[name], encoding)
                           if name in self.arguments else ('encoding', encoding))
                          for name, encoding in sorted(spec['block_arguments'].items()))
        return spec['module_fingerprint'], spec['num_warps'], tuple(operations), arguments

    def local_specification_key(self, spec):
        """Lossless interning of the full key within this immutable index.

        Every operation and port remains represented, including transfer
        operations, unknown encodings and ordered zero/replica slots. Tokens
        replace equal immutable subtrees; no anchor-only signature or hash
        collision is used as an equivalence proof. The namespace prevents
        comparing these local tokens across independently built indices.
        """
        operations = []
        for op in spec['operations']:
            raw = configuration_key(op)
            if raw is None:
                raw = op['id'], tuple(op['operands']), tuple(op['results'])
            token = self._configuration_tokens.get(raw)
            if token is None:
                roles = []
                for side, role in (('operand', 'operands'), ('result', 'results')):
                    values = []
                    for i, encoding in enumerate(op[role]):
                        port = self.ports.get((op['id'], side, i))
                        values.append(self.port_key(port, encoding) if port else ('scalar', encoding))
                    roles.append(tuple(values))
                full = op['id'], *roles
                token = self._physical_configuration_tokens.setdefault(
                    full, len(self._physical_configuration_tokens))
                self._configuration_tokens[raw] = token
            operations.append(token)
        arguments = []
        for name, encoding in sorted(spec['block_arguments'].items()):
            raw = name, encoding
            token = self._argument_tokens.get(raw)
            if token is None:
                full = (name, self.port_key(self.arguments[name], encoding)
                        if name in self.arguments else ('encoding', encoding))
                token = self._physical_argument_tokens.setdefault(full, len(self._physical_argument_tokens))
                self._argument_tokens[raw] = token
            arguments.append(token)
        return self._key_namespace, spec['module_fingerprint'], spec['num_warps'], tuple(operations), tuple(arguments)

    def specification_identity(self, spec):
        """The existing complete JSON identity with exact subtree reuse.

        Physical equivalence is still decided by local_specification_key.
        This method only avoids repeatedly canonicalizing unchanged port
        assignments while retaining compatibility with identity(spec).
        """
        digest = hashlib.sha256()
        digest.update(b'{"mapping":{')
        for position, name in enumerate(sorted(spec)):
            if position:
                digest.update(b',')
            digest.update(json.dumps(name).encode())
            digest.update(b':')
            if name == 'operations':
                digest.update(b'{"list":[')
                for index, config in enumerate(spec[name]):
                    if index:
                        digest.update(b',')
                    if isinstance(config, FrozenConfiguration):
                        encoded = config.identity_json
                    elif set(config) == {'id', 'operands', 'results'}:
                        key = configuration_key(config)
                        encoded = self._configuration_json.get(key) if key is not None else None
                        if encoded is None:
                            encoded = json.dumps(canonical_value(config), sort_keys=True,
                                                 separators=(',', ':'), allow_nan=False).encode()
                            if key is not None:
                                self._configuration_json[key] = encoded
                    else:
                        encoded = json.dumps(canonical_value(config), sort_keys=True,
                                             separators=(',', ':'), allow_nan=False).encode()
                    digest.update(encoded)
                digest.update(b']}')
            else:
                digest.update(json.dumps(canonical_value(spec[name]), sort_keys=True,
                                         separators=(',', ':'), allow_nan=False).encode())
        digest.update(b'}}')
        return digest.hexdigest()

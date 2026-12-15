"""Immutable root requests and typed interface access shared by all rules."""
from dataclasses import dataclass

from .candidate_intents import TemplateIntent
from .propagation import PropagationPolicy

GLOBAL_MEMORY = frozenset(('tt.load', 'tt.store', 'hcug.buffer_load', 'hcug.buffer_store'))


@dataclass(frozen=True)
class Proposal:
    roots: tuple
    rule: str
    reason: str
    preserve: tuple = ()
    isolate: bool = False
    contributors: tuple = ()
    witness: tuple = ()
    template_source: bool = False
    matched_topology: bool = False
    intent: TemplateIntent | None = None
    contract_policy: PropagationPolicy | None = None
    aliases: tuple = ()
    origins: tuple = ()
    replay: tuple = ()
    preserve_ports: tuple = ()

    @property
    def policy(self):
        return self.contract_policy or PropagationPolicy(preserve_other_anchors=self.isolate,
                                 preserve_operations=self.preserve, preserve_ports=self.preserve_ports)

    @classmethod
    def from_record(cls, record):
        return cls(tuple(tuple(root) for root in record['roots']), record['rule'], record['reason'],
                   tuple(record['preserve']), record['isolate'], tuple(record['contributors']),
                   tuple(record['witness']), matched_topology=record.get('matched_topology', False),
                   origins=tuple(cls.from_record(p) for p in record.get('origins', ())),
                   preserve_ports=tuple(tuple(pin) for pin in record.get('preserve_ports', ())))


def role_ports(op, role):
    for ref in op.get('semantic_roles', {}).get(role, ()):
        side, index = ref['side'], ref['index']
        ports = op['operands' if side == 'operand' else 'results']
        if ports[index].get('tensor') and ports[index].get('encoding'):
            yield (op['id'], side, index), ports[index]


def global_memory(op):
    roles = op.get('semantic_roles', {})
    if 'shared-source' in roles or 'shared-destination' in roles:
        return False
    if any(port.get('pointer_address_space') == 3 for port in op['operands']):
        return False
    name = op['name']
    return name in GLOBAL_MEMORY or (
        bool(op.get('memory_access')) and name.rsplit('.', 1)[-1] in ('buffer_load', 'buffer_store'))


def data_ports(op):
    return tuple((*role_ports(op, 'load-value'), *role_ports(op, 'store-value')))

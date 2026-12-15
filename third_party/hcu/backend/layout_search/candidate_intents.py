"""Candidate policy values. Labels are provenance, never executable identity.

Only the legacy Native adapter in this module interprets family names. Native
requests and ordered geometry remain attached to the particular encoding that
supplied them; unknown provenance is retained, never treated as a proof.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from enum import Enum
from functools import lru_cache, cached_property
import hashlib
import json


class SourceKind(str, Enum):
    NATURAL = 'natural'
    TRANSPORT = 'transport'
    TRANSPORT_ORDER = 'transport-order'
    RECORD = 'record'
    REDUCTION = 'reduction'
    MATRIX = 'matrix'
    MATRIX_REPLICA = 'matrix-replica'
    MATRIX_BYTE = 'matrix-byte'
    ATOMIC = 'atomic'
    ORDERED = 'ordered'
    RESOURCE = 'resource'
    FOOTPRINT = 'footprint'
    NEIGHBOUR = 'neighbour'
    COMPUTE_AXIS = 'compute-axis'
    ADDRESS_AXIS = 'address-axis'
    COORDINATE = 'coordinate'
    TERMINAL = 'terminal'
    METADATA = 'metadata'
    GRID = 'grid'
    ALGEBRA = 'algebra'
    STRUCTURE = 'structure'
    UNKNOWN = 'unknown'


class TemplateKind(str, Enum):
    TRANSPORT = 'transport'
    COLLECTIVE = 'collective'
    MATRIX = 'matrix'
    PROTOCOL = 'protocol'
    STRUCTURAL = 'structural'
    BASELINE = 'baseline'


class SourceNature(str, Enum):
    PRIMITIVE = 'primitive'
    DERIVED_RELATION = 'derived-relation'
    INTERFACE_ENDPOINT = 'interface-endpoint'
    UNKNOWN = 'unknown'


class Outcome(str, Enum):
    ACCEPTED = 'accepted'
    NOT_APPLICABLE = 'not-applicable'
    NATIVE_REJECTED = 'native-rejected'
    CONFLICT = 'conflict'
    UNKNOWN_EVIDENCE = 'unknown-evidence'
    INCOMPLETE = 'incomplete'
    POLICY_OMITTED = 'policy-omitted'
    STRICT_EQUIVALENT = 'strict-equivalent'


@dataclass(frozen=True)
class FamilyDescriptor:
    kind: SourceKind
    parameters: tuple[str, ...] = ()
    guided: bool = False
    compatibility_id: str = ''

    @property
    def grain(self):
        return next((int(p) for p in self.parameters if p.isdigit()), None)


@lru_cache(maxsize=None)
def adapt_family(label):
    """Compatibility boundary for v35 Native JSON (not recipe strings)."""
    name = label.removeprefix('guided-')
    guided = name != label
    if 'resource-register-warp-replica-exchange' in name:
        return FamilyDescriptor(SourceKind.RESOURCE, tuple(name.split('-')), guided)
    exact = {'natural-anchor': SourceKind.NATURAL, 'baseline': SourceKind.NATURAL,
             'index-coalescing': SourceKind.METADATA,
             'mma-replication-warp-step': SourceKind.MATRIX_REPLICA}
    if name in exact:
        return FamilyDescriptor(exact[name], (), guided)
    prefixes = (
        ('memory-register-group-', SourceKind.TRANSPORT),
        ('metadata-collective-transport-', SourceKind.METADATA),
        ('memory-register-order-', SourceKind.TRANSPORT_ORDER),
        ('memory-record-subgroup', SourceKind.RECORD),
        ('reduction-record-subgroup', SourceKind.RECORD),
        ('reduction-axis-local-pair', SourceKind.NEIGHBOUR),
        ('reduction-kept-grain-local-pair', SourceKind.NEIGHBOUR),
        ('reduction-', SourceKind.REDUCTION), ('mma-', SourceKind.MATRIX),
        ('matrix-byte-', SourceKind.MATRIX_BYTE), ('atomic-', SourceKind.ATOMIC),
        ('ordered-', SourceKind.ORDERED), ('footprint-', SourceKind.FOOTPRINT),
        ('compute-axis-', SourceKind.COMPUTE_AXIS), ('address-axis-', SourceKind.ADDRESS_AXIS),
        ('coordinate-projection', SourceKind.COORDINATE),
        ('canonical-grid', SourceKind.GRID),
        ('algebra-', SourceKind.ALGEBRA),
        ('structure-', SourceKind.STRUCTURE),
        ('terminal-', SourceKind.TERMINAL))
    for prefix, kind in prefixes:
        if name.startswith(prefix):
            # Record role is part of the semantic identity.
            tail = name[len(prefix):].strip('-')
            if kind == SourceKind.RECORD:
                tail = ('reduction-' if name.startswith('reduction-') else 'memory-') + tail
            return FamilyDescriptor(kind, tuple(tail.split('-')) if tail else (), guided)
    return FamilyDescriptor(SourceKind.UNKNOWN, (), guided, name)


def frozen(value):
    if isinstance(value, dict):
        return tuple((k, frozen(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(frozen(v) for v in value)
    return value


@dataclass(frozen=True)
class SourceIntent:
    request: tuple
    family: FamilyDescriptor
    geometry: tuple = ()
    parent_request: tuple | None = None
    transform: tuple = ()
    role: str = 'unknown'
    qualification: str = 'native-validated'
    label: str = ''
    native_family: str = ''
    origin: tuple = ()
    nature: SourceNature = SourceNature.UNKNOWN
    proof_origin: str = 'unknown'
    parent_evidence: str = 'unknown'

    @property
    def semantic_key(self):
        return self.family, self.role, self.geometry, self.transform, self.origin


def adapt_source(op, port, request, family, guidance=(), *, validated=False):
    seed = next((s for s in port.get('candidates', ())
                 if s.get('family') == family and s.get('encoding') == request[3]), None)
    if seed is None:
        seed = next((s for s in guidance if tuple(s.get('request', ())) == request and
                     family.removeprefix('guided-') in s.get('families', (s.get('family'),))), {})
        seed = next((s for s in seed.get('native_sources', ())
                     if s.get('family') == family.removeprefix('guided-')), seed)
    roles = tuple(sorted(role for role, refs in op.get('semantic_roles', {}).items()
                         if any((r['side'], r['index']) == request[1:3] for r in refs)))
    parent = seed.get('parent_request')
    if parent is None and seed.get('projection_parent'):
        parent = (*request[:3], seed['projection_parent'])
    geometry = seed.get('geometry', port.get('geometry', {}) if request[3] == port.get('encoding') else {})
    descriptor = adapt_family(family)
    endpoints = {SourceKind.COMPUTE_AXIS, SourceKind.ADDRESS_AXIS, SourceKind.COORDINATE,
                 SourceKind.TERMINAL, SourceKind.MATRIX_BYTE, SourceKind.METADATA}
    derived = {SourceKind.FOOTPRINT, SourceKind.NEIGHBOUR, SourceKind.ORDERED, SourceKind.RESOURCE}
    nature = (SourceNature.INTERFACE_ENDPOINT if descriptor.kind in endpoints else
              SourceNature.DERIVED_RELATION if descriptor.kind in derived else
              SourceNature.UNKNOWN if descriptor.kind == SourceKind.UNKNOWN else SourceNature.PRIMITIVE)
    qualification = 'validated-port-domain' if validated else 'native-proposed'
    if descriptor.kind == SourceKind.UNKNOWN:
        qualification += ':unknown-family'
    return SourceIntent(request, descriptor, frozen(geometry), tuple(parent) if parent else None,
                        frozen({k: seed[k] for k in ('projection_axis', 'transform') if k in seed}),
                        '+'.join(roles) or op.get('kind', 'unknown'),
                        qualification, seed.get('label', family), family, nature=nature,
                        proof_origin=seed.get('proof_origin', 'baseline-port' if descriptor.kind == SourceKind.NATURAL else
                                              'native-guidance' if descriptor.guided else 'native-seed'),
                        parent_evidence='native-request' if parent else 'not-applicable' if nature == SourceNature.PRIMITIVE else 'unknown')


@dataclass(frozen=True)
class StageKey:
    source: str
    snapshot: str
    topology: int
    representation: str


@dataclass(frozen=True)
class BoundaryContract:
    closed: bool = False
    publication: bool = False
    coordinate: bool = True
    address: bool = False
    storage_peers: bool = False
    canonical_sums: bool = False
    pins: tuple = ()
    fixed_operations: tuple = ()
    required_steps: tuple[str, ...] = ()
    failure: str = 'reject'


@dataclass(frozen=True)
class VariantKey:
    kind: TemplateKind
    strategy: str
    sources: tuple = ()
    parameters: tuple = ()
    representation: str = 'identity'
    snapshot: str = 'early'

    def without_accumulator_width(self):
        def erase(value):
            if isinstance(value, FamilyDescriptor) and value.kind == SourceKind.REDUCTION and value.parameters[:2] == ('register', 'vector'):
                return replace(value, parameters=('register', 'vector'))
            if isinstance(value, tuple):
                return tuple(erase(v) for v in value)
            return value
        return replace(self, sources=erase(self.sources))


def adapt_legacy_variant(recipe):
    """Read-only adapter for external v35 composition/probe clients."""
    fields = recipe.split(':')
    sources = tuple(adapt_family(field) for field in fields
                    if adapt_family(field).kind != SourceKind.UNKNOWN)
    return VariantKey(TemplateKind.COLLECTIVE, 'legacy', sources,
                      tuple(field for field in fields if adapt_family(field).kind == SourceKind.UNKNOWN))


@dataclass(frozen=True)
class TemplateIntent:
    variant: VariantKey
    boundary: BoundaryContract

    def step(self, role):
        return replace(self, variant=replace(self.variant, parameters=(*self.variant.parameters, role)))


@dataclass(frozen=True)
class OwnerClaim:
    decision: str
    owner: str
    operations: tuple[str, ...]
    stage: StageKey
    evidence: tuple
    scope: str = 'dataflow'
    failure: str = 'retain-local'
    replacement_available: bool = False

    @cached_property
    def id(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class PlanOccurrence:
    plan_id: str
    intent: TemplateIntent
    outcome: Outcome
    canonical_plan_id: str | None = None
    aliases: tuple[str, ...] = ()

    def record(self):
        return asdict(self)


@dataclass(frozen=True)
class OperatorContract:
    matrix_operator: bool
    active_calls: tuple[str, ...]
    matrix_calls: tuple[str, ...]
    fixed_calls: tuple[str, ...]
    relation: str = 'actual-storage-components'
    topology: str = 'same-topology; mixed-accumulator-width boundary retains one original topology'
    ambiguity: str = 'retain-local'

    def __iter__(self):
        # Compatibility with the existing call-policy inspection API.
        return iter((self.matrix_operator, set(self.active_calls), set(self.matrix_calls)))

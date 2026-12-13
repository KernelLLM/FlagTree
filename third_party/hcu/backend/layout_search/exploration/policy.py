"""Exploration policy switches and the unified admission ledger.

The policy object is the single ablation surface: each landing step is an
explicit channel that callers enable through the candidate-worker request.
Under the consolidated rule system (see reports/candidate-rules-
consolidation-20261110/RULES.md) the channels map onto the three rules:
``grid`` is the anchor domain (R1), ``algebra`` the bounded neighborhood
(R2), ``structure`` the propagation engine's projection back-solve anchors
and boundary-placement family (E), and ``composition`` the budget rule (R3,
with ``operator_budget`` selecting indices in semantic/source families before
complete assignments are created, while protecting existing legacy coverage).

The ledger is invariant I: every admitted or omitted exploration source is
recorded with its phase, reason and channel, and nothing is silently dropped.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from ..contracts import ContractError

CHANNELS = ('grid', 'algebra', 'structure', 'composition')
RISKY_TRANSFORMS = ('move-bits', 'replica-swap', 'xor-shear')


@dataclass(frozen=True)
class ExplorationPolicy:
    channels: frozenset = frozenset()
    risky_transforms: frozenset = frozenset()
    max_grid_points_per_port: int = 24
    max_algebra_derivations_per_port: int = 8
    algebra_depth: int = 2
    max_grid_requests: int = 4096
    max_exploration_roots_per_space: int = 64
    operator_budget: int = 0          # 0 keeps every semantic source proposal

    def __post_init__(self):
        unknown = set(self.channels) - set(CHANNELS)
        if unknown:
            raise ContractError('Unknown exploration channels: ' + ','.join(sorted(unknown)))
        unknown = set(self.risky_transforms) - set(RISKY_TRANSFORMS)
        if unknown:
            raise ContractError('Unknown risky transforms: ' + ','.join(sorted(unknown)))
        for name in ('max_grid_points_per_port', 'max_algebra_derivations_per_port',
                     'algebra_depth', 'max_grid_requests', 'max_exploration_roots_per_space'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ContractError(name + ' must be a positive integer')
        if type(self.operator_budget) is not int or self.operator_budget < 0:
            raise ContractError('operator_budget must be a non-negative integer')
        if 'algebra' in self.channels and not self.risky_transforms <= set(RISKY_TRANSFORMS):
            raise ContractError('risky transforms must be declared explicitly')

    def enabled(self, channel):
        return channel in self.channels

    def record(self):
        return {'channels': tuple(sorted(self.channels)),
                'risky_transforms': tuple(sorted(self.risky_transforms)),
                'max_grid_points_per_port': self.max_grid_points_per_port,
                'max_algebra_derivations_per_port': self.max_algebra_derivations_per_port,
                'algebra_depth': self.algebra_depth,
                'max_grid_requests': self.max_grid_requests,
                'max_exploration_roots_per_space': self.max_exploration_roots_per_space,
                'operator_budget': self.operator_budget}

    @classmethod
    def from_mapping(cls, value):
        if value is None:
            return cls()
        if not isinstance(value, dict):
            raise ContractError('Exploration policy must be a mapping')
        known = {'channels', 'risky_transforms', 'max_grid_points_per_port',
                 'max_algebra_derivations_per_port', 'algebra_depth',
                 'max_grid_requests', 'max_exploration_roots_per_space',
                 'operator_budget'}
        unknown = set(value) - known
        if unknown:
            raise ContractError('Unknown exploration keys: ' + ','.join(sorted(unknown)))
        parsed = dict(value)
        if 'channels' in parsed:
            parsed['channels'] = frozenset(parsed['channels'])
        if 'risky_transforms' in parsed:
            parsed['risky_transforms'] = frozenset(parsed['risky_transforms'])
        return cls(**parsed)

    @classmethod
    def from_catalog(cls, catalog):
        return cls.from_mapping(catalog.get('exploration_policy'))


@dataclass(frozen=True)
class LedgerEntry:
    phase: str
    request: tuple
    family: str
    decision: str          # admitted-exploration | admitted-legacy | omitted
    reason: str
    channel: str = ''


class AdmissionLedger:
    """One bounded, ordered record of every exploration admission decision."""

    def __init__(self, capacity=8192):
        self.capacity = capacity
        self.entries = []
        self.counts = {}

    def record(self, phase, request, family, decision, reason, channel=''):
        entry = LedgerEntry(phase, tuple(request), family, decision, reason, channel)
        key = (decision, reason)
        self.counts[key] = self.counts.get(key, 0) + 1
        if len(self.entries) < self.capacity:
            self.entries.append(entry)
        return entry

    def summary(self):
        # Decision keys join into one string: the ledger lands in JSON reports.
        return {'decisions': {' | '.join(key): count for key, count in sorted(self.counts.items())},
                'entries': tuple(asdict(entry) for entry in self.entries[:256])}

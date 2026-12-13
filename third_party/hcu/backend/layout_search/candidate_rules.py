"""Reporting-only attribution for complete HCU operator candidates."""
from dataclasses import dataclass, replace
from enum import Enum

from .candidate_intents import SourceKind


class Rule(Enum):
    WAVE = 'wave', 'WavePartition'
    MEMORY = 'memory', 'GlobalMemoryPacking'
    RECORD = 'record', 'RecordCoordinates'
    COLLECTIVE = 'collective', 'CollectiveOwnership'
    MATRIX = 'matrix', 'MatrixSupply'
    HANDOFF = 'handoff', 'ConversionBoundary'
    SHARED = 'shared', 'SharedAddressLayout'
    # Framework events are reported but cannot be configured as heuristics.
    ORIGINAL_BASELINE = 'original', 'OriginalBaseline'
    PLANNING_BASELINE = 'planning', 'PlanningBaseline'
    ANCHOR = 'natural', 'AnchorPropagation'
    COMPOSITION = 'composition', 'OperatorComposition'
    UNCLASSIFIED = 'unknown', 'Unclassified'

    @property
    def code(self):
        return self.value[0]

    def record(self):
        return {'id': self.code, 'name': self.value[1]}


HEURISTIC_RULES = tuple(r.code for r in (Rule.WAVE, Rule.MEMORY, Rule.RECORD, Rule.COLLECTIVE,
                                          Rule.MATRIX, Rule.HANDOFF, Rule.SHARED))
BY_CODE = {rule.code: rule for rule in Rule}


def source_rule(source):
    """Assign a single initiator by endpoint semantics, independent of provenance."""
    family = source.family.kind
    roles = set(source.role.split('+'))
    if family == SourceKind.NATURAL:
        return Rule.ANCHOR
    if family in (SourceKind.RECORD, SourceKind.ATOMIC, SourceKind.COORDINATE, SourceKind.METADATA):
        return Rule.RECORD
    if (family in (SourceKind.MATRIX, SourceKind.MATRIX_REPLICA, SourceKind.MATRIX_BYTE, SourceKind.COMPUTE_AXIS)
            or roles.intersection(('mma-lhs', 'mma-rhs', 'mma-result', 'mma-accumulator'))
            or source.native_family == 'guided-matrix-terminal-canonical'):
        return Rule.MATRIX
    if family in (SourceKind.REDUCTION, SourceKind.STRUCTURE) or roles.intersection(
            ('reduce-input', 'reduce-result', 'scan-input', 'scan-result')):
        return Rule.COLLECTIVE
    if family in (SourceKind.TERMINAL, SourceKind.NEIGHBOUR):
        return Rule.HANDOFF
    if roles.intersection(('load-value', 'store-value', 'address', 'offsets')) or family in (
            SourceKind.TRANSPORT, SourceKind.TRANSPORT_ORDER, SourceKind.ADDRESS_AXIS, SourceKind.FOOTPRINT):
        return Rule.MEMORY
    return Rule.HANDOFF


@dataclass(frozen=True)
class RuleOrigin:
    rule: Rule
    mechanism: str
    roots: tuple = ()
    boundary: tuple = ()
    kernel_plan_id: str = ''
    witness: tuple = ()

    def record(self):
        record = {'rule': self.rule.code, 'mechanism': self.mechanism,
                  'roots': self.roots, 'boundary': self.boundary}
        if self.witness:
            record['witness'] = self.witness
        if self.kernel_plan_id:
            record['kernel_plan_id'] = self.kernel_plan_id
        return record


@dataclass(frozen=True)
class RuleAttribution:
    primary: Rule
    rules: frozenset[Rule]
    origins: frozenset[RuleOrigin] = frozenset()

    @classmethod
    def only(cls, rule):
        return cls(rule, frozenset((rule,)))

    def combine(self, other):
        """Merge equally accepted evidence without changing the first source."""
        rules = self.rules | other.rules
        origins = self.origins | other.origins
        return self if rules == self.rules and origins == self.origins else RuleAttribution(self.primary, rules, origins)

    def via(self, rule, *, primary=True):
        if rule is None:
            return self
        return RuleAttribution(rule if primary else self.primary, self.rules | {rule}, self.origins)

    def trace(self, rule, mechanism, roots=(), boundary=(), *, witness=()):
        origin = RuleOrigin(rule, mechanism, tuple(roots), tuple(boundary), witness=witness)
        return RuleAttribution(self.primary, self.rules | {rule}, self.origins | {origin})

    def bind(self, kernel_plan_id):
        return replace(self, origins=frozenset(replace(origin, kernel_plan_id=kernel_plan_id)
                                               for origin in self.origins))

    def record(self):
        result = {'primary_rule': self.primary.record(),
                  'all_rules': [rule.record() for rule in Rule if rule in self.rules]}
        if self.origins:
            result['origins'] = [origin.record() for origin in sorted(
                self.origins, key=lambda source: (source.rule.code, source.kernel_plan_id, source.mechanism,
                                                  source.roots, source.boundary, repr(source.witness)))]
        return result


class CandidateRuleLedger:
    """Accept only published paths or their proven equivalents. Never select plans."""
    def __init__(self):
        self._raw = {}
        self._representatives = {}
        self._operators = {}
        self._operator_rules = {}

    @staticmethod
    def _merge(index, key, attribution):
        previous = index.get(key)
        current = attribution if previous is None else previous.combine(attribution)
        index[key] = current
        return current != previous

    def accept(self, raw_id, representative_id, attribution):
        attribution = (attribution or RuleAttribution.only(Rule.UNCLASSIFIED)).bind(raw_id)
        self._merge(self._raw, raw_id, attribution)
        return self._merge(self._representatives, representative_id, attribution)

    def kernel(self, representative_id):
        return self._representatives[representative_id]

    def emit(self, operator_id, changed_calls, rule=None, *, baseline_representatives=()):
        # These pairs are in call-graph order. The first emitted raw path
        # establishes the primary; later kernel equivalents only extend the set.
        if changed_calls:
            raw = self._raw.get(changed_calls[0][0])
            primary = raw.primary if raw else Rule.UNCLASSIFIED
        else:
            primary = Rule.ORIGINAL_BASELINE
        if changed_calls and rule is not None:
            primary = rule
            self._merge(self._operator_rules, operator_id, RuleAttribution.only(rule).trace(
                rule, 'operator-composition', boundary=tuple(raw for raw, _ in changed_calls)))
        representatives = tuple(dict.fromkeys(rep for _, rep in changed_calls)) or baseline_representatives
        self._operators.setdefault(operator_id, (primary, representatives))

    def operator(self, operator_id):
        primary, representatives = self._operators[operator_id]
        attribution = RuleAttribution.only(primary)
        for plan_id in representatives:
            evidence = self._representatives.get(plan_id)
            if evidence is not None:
                # Detailed paths have snapshot-local port IDs. The operator
                # bindings point to the kernel records that scope those IDs.
                attribution = attribution.combine(RuleAttribution(evidence.primary, evidence.rules))
        if operator_id in self._operator_rules:
            attribution = attribution.combine(self._operator_rules[operator_id])
        return attribution

    def summary(self, operator_ids):
        primary = {rule.code: 0 for rule in Rule}
        all_rules = primary.copy()
        unclassified = []
        for plan_id in operator_ids:
            attribution = self.operator(plan_id)
            primary[attribution.primary.code] += 1
            for rule in attribution.rules:
                all_rules[rule.code] += 1
            if Rule.UNCLASSIFIED in attribution.rules:
                unclassified.append(plan_id)
        return {'schema': 'hcu-candidate-rule-attribution.v2',
                'registry': [rule.record() for rule in Rule],
                'primary_counts': primary, 'all_counts': all_rules,
                'unclassified_plan_ids': unclassified}

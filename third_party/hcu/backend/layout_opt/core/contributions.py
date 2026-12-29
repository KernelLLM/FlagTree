"""Static model outputs. Only the portfolio can turn paired evidence into a proposal."""

import json
from dataclasses import dataclass

from .cost import WaveCost, valid_cost
from .identity import candidate_key, digest


@dataclass(frozen=True)
class Contribution:
    """One provider and one frozen layout, before any admission comparison.

    Coverage names semantic regions, not candidate-specific SSA addresses.
    A bound is useful on its own basis but is never a whole-kernel duration.
    Facts and constraints cannot quietly gain a numeric estimate.
    """

    key: tuple[int, int]
    kind: str
    scope: str
    facts: dict
    scenarios: tuple[tuple[str, float], ...] = ()
    normal_sha: str | None = None
    coverage: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    def __post_init__(self):
        if (not isinstance(self.key, tuple) or len(self.key) != 2
                or any(type(k) is not int for k in self.key) or self.key[0] <= 0 or self.key[1] < 0):
            raise ValueError("invalid contribution candidate")
        if self.kind not in ("fact", "constraint", "bound", "region", "kernel"):
            raise ValueError("invalid contribution kind")
        if not isinstance(self.scope, str) or not self.scope or not isinstance(self.facts, dict):
            raise ValueError("missing scope or static evidence")
        if self.normal_sha is not None and (not isinstance(self.normal_sha, str) or not self.normal_sha):
            raise ValueError("invalid normal layout identity")
        if any(not isinstance(v, str) or not v for v in (*self.coverage, *self.limitations)):
            raise ValueError("invalid region or limitation")
        if len(set(self.coverage)) != len(self.coverage):
            raise ValueError("duplicate contribution region")
        if self.kind in ("fact", "constraint") and self.scenarios:
            raise ValueError("non-price contribution carries a duration")
        if self.kind in ("region", "kernel") and (not self.coverage or not self.scenarios):
            raise ValueError("priced contribution requires explicit coverage and scenarios")
        names = [k for k, _ in self.scenarios]
        if (any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names)
                or any(not valid_cost(v) for _, v in self.scenarios)):
            raise ValueError("invalid contribution scenarios")
        # Also reject non-serializable objects or nonfinite values in provenance.
        json.dumps(self.facts, sort_keys=True, allow_nan=False)

    def as_cost(self, source, calibration_sha):
        if self.kind not in ("region", "kernel") or not source or not calibration_sha:
            raise ValueError("only a bound calibration and complete region can quote a price")
        basis = digest(json.dumps([source, calibration_sha, self.kind, self.scope, sorted(self.coverage)]))
        return WaveCost(basis, self.scenarios)

    def report(self, row):
        if self.key != candidate_key(row):
            raise ValueError("contribution belongs to a different layout")
        return dict(num_warps=self.key[0], trial=self.key[1], kind=self.kind, scope=self.scope,
                    materialized_input_sha256=row["materialized_input_sha256"], input_sha256=row.get("input_sha256"),
                    normal_sha256=self.normal_sha, coverage=list(self.coverage), facts=self.facts,
                    scenarios_ns=list(self.scenarios), limitations=list(self.limitations))


def check_partition(terms, required):
    """Verify an exclusive decomposition, never sum regions with unknown overlap."""
    required = tuple(required)
    if not required or len(set(required)) != len(required) or not terms:
        raise ValueError("expected explicit disjoint service ownership")
    owned = set()
    key = terms[0].key
    for term in terms:
        if term.kind != "region" or term.key != key or owned.intersection(term.coverage):
            raise ValueError("overlapping or incompatible contribution")
        owned.update(term.coverage)
    if owned != set(required):
        raise ValueError("incomplete region replacement")
    return key

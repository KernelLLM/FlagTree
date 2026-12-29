"""Typed per-invocation transport differences on a frozen Normal pair."""

from math import fsum, isfinite

from .transport_estimate import scoped_transport

_FIELDS = ("issue_ns", "dependency_ns")
_ZERO = (0.0, 0.0)


def _inventory(arm, closure, profile):
    if (not closure or closure.get("available") is not True
            or closure.get("schema") != "bounded-shared-transport-closure"
            or closure.get("input_sha256", arm["normal_sha256"]) != arm["normal_sha256"]
            or closure.get("analysis_clone_only") is not True):
        raise ValueError("unbound-normal-transport")
    parts = min(profile["partitions"], arm["width"])
    barrier = profile["parameters"]["barrier_latency"]
    ledger = scoped_transport(closure, profile, parts, arm["shared"], allow_explicit_intervals=True)
    if ledger.keys() - arm["regions"].keys():
        raise ValueError("unbound-normal-transport-region")
    inventory = {}
    for region, stages in ledger.items():
        terms = {field: [] for field in _FIELDS}
        for stage in stages:
            lower, upper = stage["bounds"]
            for field in _FIELDS:
                bounds = [lower[field], upper[field]]
                extra = stage.get("possible_membar_sites", 0) * barrier if field == "dependency_ns" else 0.0
                terms[field].append((min(bounds), max(bounds) + extra))
        inventory[region] = {field: tuple(fsum(end) for end in zip(*values, strict=True))
                             for field, values in terms.items()}
    if any(not isfinite(value) or value < 0
           for fields in inventory.values() for bounds in fields.values() for value in bounds):
        raise ValueError("invalid-normal-transport-price")
    return inventory


def compare(before, after, before_closure, after_closure, profile):
    """Keep issue and dependency intervals separate, including potential fences."""
    result = dict(reference_sha256=before["normal_sha256"], candidate_sha256=after["normal_sha256"],
                  decision_authority=False, whole_kernel_time=False)
    try:
        if before["regions"].keys() != after["regions"].keys():
            raise ValueError("unpaired-normal-transport-regions")
        left = _inventory(before, before_closure, profile)
        right = _inventory(after, after_closure, profile)
        regions = {}
        for region in sorted(left.keys() | right.keys()):
            fields = regions[region] = {}
            for field in _FIELDS:
                x = left.get(region, {}).get(field, _ZERO)
                y = right.get(region, {}).get(field, _ZERO)
                fields[field] = dict(reference=x, candidate=y, delta=(x[0] - y[1], x[1] - y[0]))
        return result | dict(regions=regions)
    except (ArithmeticError, AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
        return result | dict(unavailable=str(error))

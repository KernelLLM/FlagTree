"""Identify verified profiles with identical non-phase prices and lookup domains."""

from copy import deepcopy
from functools import lru_cache
import json

from ..core.profiles import bundled_layout_price
from ..core.identity import digest


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _domain(phase):
    """Only the source scenario name and calibrated times may change."""
    domain = deepcopy(phase)
    del domain["scenario"]

    def strip(prices):
        for price in prices:
            del price["issue_ns"], price["completion_ns"]

    strip(domain["cases"])
    for family in domain["row_calibration"]["families"]:
        strip(family["anchors"])
    return digest(_canonical(domain))


@lru_cache(maxsize=1)
def _verified_phases():
    # An arbitrary, possibly invalid comparison profile must still reach the
    # native parser. Skip the optimization unless its entire price layer comes
    # from a pinned catalog. The rest of the profile is compared separately.
    from ..config.experiment import (CATALOG, EXPERIMENTS, InstructionDomain,
                                     _catalog, _phase_archive_composition)
    from ..core.profiles import unified_event_profile

    base = _catalog(bundled_layout_price(CATALOG))
    domain = InstructionDomain(base["compiler_sha256"], base["ocml_sha256"], True, True)
    regular = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))["buffer_concurrency"]["cases"]
    result = {}
    for experiment in EXPERIMENTS:
        try:
            phases, _ = _phase_archive_composition(base, regular, domain, experiment)
            result.update({digest(_canonical(p)): _domain(p) for p in phases.values()})
        except (KeyError, OSError, TypeError, ValueError):
            # An absent or corrupt optional archive cannot disable the verified
            # older experiment's phase-domain optimization.
            continue
    return result


def verified_phase_basis(hashes):
    """Use only identities derived from canonical bytes by the profile builder."""
    if hashes is None:
        return None
    common, phase = hashes
    try:
        if domain := _verified_phases().get(phase):
            return common, domain
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


@lru_cache(maxsize=12)
def phase_basis(payload):
    """Keep hardware, instruction prices, LDS capacity and all other flags."""
    if '"buffer_phase_supplement"' not in payload:
        return None
    try:
        profile = json.loads(payload)
        phase = profile.pop("buffer_phase_supplement")
        domain = _verified_phases().get(digest(_canonical(phase)))
        if domain:
            return digest(_canonical(profile)), domain
    except (KeyError, OSError, TypeError, ValueError):
        # Existing profile validation owns errors, including missing catalogs.
        pass
    return None

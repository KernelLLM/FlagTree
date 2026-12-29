"""Static scoring profiles, eligibility and score validation shared by estimators."""

from functools import lru_cache
import json
import math
from typing import NamedTuple
from types import MappingProxyType

from .identity import digest
from .resources import price_path


# Version one is a reproducible compatibility path. Version two additionally
# binds changed ordinary references and supports verified linear row reductions.
UNIFIED_V1 = "unified-v1"
UNIFIED_V2 = "unified-v2"
UNIFIED_POLICIES = (UNIFIED_V1, UNIFIED_V2)
STAGE = 'after-f32-dot-tc-remove-layout-conversions-before-optimize-thread-locality-v1'
MODEL_VERSION = 'per-wave-resource-calendar-v5-cu-partitions'
OWNERSHIP_MODEL_VERSION = 'hcu-ownership-resource-calendar-v7'
DEFAULT_ADVANTAGE_RATIO = 1 / 1.02
BUFFER_COMPOSITION_LIMIT = 'buffer-address-basis-composition'
BUFFER_READ_WINDOW_LIMIT = 'buffer-read-window-scenario-unvalidated'
# From independent BW1000 empty-kernel graph replays.
BW1000_LAUNCH_FLOOR_NS = 2000.
UNVALIDATED_SCAN_SERVICES = "decomposed-scan-services-unvalidated"


def model_version(profile):
    schema = profile.get("schema")
    return OWNERSHIP_MODEL_VERSION if schema == "early-analytic-service-profile-v3" else MODEL_VERSION


def evaluator_fields(payload):
    """Fresh policy and hardware data. Never cache a parsed user dictionary."""
    event = _current_preset.get(payload) if type(payload) is str else None
    return json.loads(event.evaluator_json if event else payload)


def model_version_for(payload):
    return model_version(evaluator_fields(payload))


class EventProfile(NamedTuple):
    """Keep only immutable data across compilations, never a parsed user dictionary."""

    payload: str
    evaluator_json: str
    phase_hashes: tuple | None


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=16)
def _event_profile(payload):
    """Serialize each normalized top-level field once, including the phase table.

    JSON object keys are strings. The documents below are byte-identical
    to serializing each corresponding dictionary with sorted keys. Build
    the evaluator view from these same bytes, so the caller cannot supply
    a stale schema or a mismatched price table.
    """
    profile = json.loads(payload)
    concurrency = profile.get("buffer_concurrency")
    if isinstance(concurrency, dict):
        concurrency.pop("read_windows", None)
        concurrency.pop("compact_cases", None)
    encoded = {k: _encode(profile[k]) for k in sorted(profile)}
    return _assemble_event(encoded)


def _assemble_event(encoded):
    fields = {k: _encode(k) + ":" + v for k, v in encoded.items()}

    def document(names):
        return "{" + ",".join(fields[k] for k in names) + "}"

    # Read only by ServiceCatalog, active_policy and UnifiedEvaluator.
    small = {"schema", "layout_opt_policy", "hardware_profile", "compute_partitioning",
             "semantic_services", "semantic_local_pricing", "launch_argument_pricing"}
    evaluator = document(k for k in fields if k in small)
    supplement = "buffer_phase_supplement"
    hashes = None
    if supplement in fields:
        hashes = (digest(document(k for k in fields if k != supplement)), digest(encoded[supplement]))
    return EventProfile(document(fields), evaluator, hashes)


# A single immutable snapshot. Exact canonical strings are the keys, including
# both phase and accounting. A concurrent preset switch can only cause a miss.
_current_preset = MappingProxyType({})


def is_preset_payload(payload):
    return type(payload) is str and payload in _current_preset


def _prepare_preset(profile, phases, scenarios, max_bytes):
    """Encode trusted in-process profile variants without a JSON round trip.

    The nominal input has already passed unified_event_profile. Only the
    supplement and accounting field vary across the producer's scenarios.
    No caller-supplied field hashes or decomposed evaluator view are accepted.
    """
    global _current_preset
    group = profile.get("buffer_concurrency")
    if isinstance(group, dict) and ("read_windows" in group or "compact_cases" in group):
        raise ValueError("preset requires a normalized event base")
    if any(type(k) is not str for k in profile):
        raise ValueError("invalid preset field name")
    base = {k: _encode(v) for k, v in profile.items()}
    tables = {phase: _encode(phases[str(phase)]) for phase in dict.fromkeys(p for p, _ in scenarios)}
    prepared = {}
    for phase, accounting in scenarios:
        fields = dict(base, buffer_phase_supplement=tables[phase],
                      layout_exchange_capacity_accounting=_encode(accounting))
        event = _assemble_event({k: fields[k] for k in sorted(fields)})
        if len(event.payload.encode()) > max_bytes:
            raise ValueError("compiled layout price profile exceeds native limit")
        if event.payload in prepared:
            raise ValueError("duplicate calibration scenarios")
        prepared[event.payload] = event
    _current_preset = MappingProxyType(prepared)
    return tuple(prepared)


def _lookup_event(payload):
    event = _current_preset.get(payload) if type(payload) is str else None
    return event or _event_profile(payload)


def unified_event_profile(payload):
    return _lookup_event(payload).payload


def event_profile_inputs(primary, comparisons):
    # Two profiles differing only by removed overrides are one scenario.
    unique = {}
    for payload in (primary, *comparisons):
        event = _lookup_event(payload)
        unique.setdefault(event.payload, event)
    return tuple(unique.values())


def unified_profile_set(primary, comparisons):
    return tuple(x.payload for x in event_profile_inputs(primary, comparisons))


@lru_cache(maxsize=8)
def bundled_layout_price(name):
    return price_path(name).read_text(encoding="utf-8")


def read_window_is_eligible(score):
    window = score.get('buffer_read_window', {})
    return (score.get('deployment_ineligible_reason') == BUFFER_READ_WINDOW_LIMIT and
            window.get('scalar_contract_checked') is True and window.get('storage_disjoint_proved') is True and
            window.get('packets_per_wave') in (8, 16, 32))


def absolute_score(report, profile_sha, context_sha, model_version=MODEL_VERSION):
    if (report.get('schema')!='early-analytic-score-v1' or report.get('score_available') is not True or
        report.get('available') is not True or report.get('time_unit')!='ns' or
        report.get('pipeline_stage')!=STAGE or report.get('model_version')!=model_version or
        report.get('profile_payload_sha256')!=profile_sha or report.get('execution_context_sha256')!=context_sha or
        report.get('learned_model_used') is not False or report.get('ISA_instructions_counted') is not False or
        report.get('target_candidate_timings_used') is not False or report.get('passes_executed')!=0):
        raise ValueError('incomplete or mixed analytic score contract')
    value=report.get('predicted_kernel_time_ns')
    if type(value) not in (int,float) or not math.isfinite(value) or value<0:
        raise ValueError('invalid absolute analytic kernel time')
    return float(value)


def deployment_limits(score):
    reasons = set(score.get("deployment_ineligible_reasons") or ())
    if main := score.get("deployment_ineligible_reason"):
        reasons.add(main)
    return reasons


def uses_unvalidated_scan_services(score):
    return UNVALIDATED_SCAN_SERVICES in deployment_limits(score)

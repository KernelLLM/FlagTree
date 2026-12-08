"""Fixed-TTIR analytic layout/warp search with a frozen backend eligibility order."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from .layout_num_warps import canonical_num_warps,divide_budget
from .layout_mmac_ranking import apply_measured_mmac_windows
from .layout_wave_supply import SUPPLY_DEPLOYMENTS, freeze_native_supply

STAGE='after-f32-dot-tc-remove-layout-conversions-before-optimize-thread-locality-v1'
MODEL_VERSION='per-wave-resource-calendar-v5-cu-partitions'
OWNERSHIP_MODEL_VERSION = 'hcu-ownership-resource-calendar-v6'
SERVICE_PROFILE_MAX_BYTES = 8 * 1024 * 1024
DEFAULT_ADVANTAGE_RATIO = 1 / 1.02
BUFFER_COMPACT_MASK_LIMIT = 'buffer-compact-mask-composition'
BUFFER_COMPOSITION_LIMIT = 'buffer-address-basis-composition'
BUFFER_READ_WINDOW_LIMIT = 'buffer-read-window-scenario-unvalidated'
MASKED_VMEM_LIMITS = frozenset({BUFFER_COMPACT_MASK_LIMIT, BUFFER_COMPOSITION_LIMIT,
    'buffer-mixed-resident-cta-windows', 'buffer-grouped-predicate-scenario-unvalidated',
    'runtime-scalar-bf16-mask-scenario-unvalidated'})
READ_WINDOW_SCENARIOS = 3
READ_WINDOW_FIELDS = {(False, 'batch-drain'), (False, 'uniform-progress'),
                      (True, 'batch-drain'), (True, 'uniform-progress')}
_BUFFER_WINDOW_OPS = re.compile(
    r'^[ \t]*(buffer_(?:load|store)_\w+|s_waitcnt(?:_vmcnt)?\b[^\n]*\bvmcnt\(\d+\))(?=[ \t]|$)', re.M)
# From independent BW1000 empty-kernel graph replays.
BW1000_LAUNCH_FLOOR_NS = 2000.
# Predeclared for the BW1000 independent whole-kernel holdout.
COMPOSITION_ADVANTAGE = 1.25


def model_version_for(payload):
    schema = json.loads(payload).get('schema')
    return OWNERSHIP_MODEL_VERSION if schema == 'early-analytic-service-profile-v3' else MODEL_VERSION


def digest(payload):
    return hashlib.sha256(payload.encode()).hexdigest()


def fixed_program_identity(ttir, options, grid):
    fixed_options = {
        name: value for name, value in options.__dict__.items()
        if name not in ("num_warps", "warp_size", "layout_num_warps",
                        "layout_execution_context", "layout_workload_context")
        and not name.startswith("layout_analytic_")
    }
    fixed = dict(schema="early-fixed-ttir-program-v1", ttir_sha256=digest(ttir),
                 execution_context_sha256=digest(options.layout_execution_context),
                 grid=grid, fixed_options=fixed_options)
    return fixed, digest(json.dumps(fixed, sort_keys=True, separators=(",", ":"), default=str))


@lru_cache(maxsize=2)
def validate_comparison_payloads(profiles):
    for payload in profiles:
        if not isinstance(json.loads(payload), dict):
            raise ValueError('analytic comparison profile must be a JSON object')


@lru_cache(maxsize=2)
def validate_composition_profiles(primary, comparisons):
    if len(comparisons) != 3 or len({primary, *comparisons}) != 4:
        raise ValueError('buffer composition requires three price scenarios and a replica counterfactual')
    calibrated, counterfactual = (json.loads(payload) for payload in (primary, comparisons[-1]))
    first_cache = calibrated.pop('replicated_read_cache', None)
    last_cache = counterfactual.pop('replicated_read_cache', None)
    if not isinstance(first_cache, dict) or not isinstance(last_cache, dict) or calibrated != counterfactual:
        raise ValueError('buffer composition counterfactual may only change shared replica service')
    first_bandwidth = first_cache.pop('bandwidth_byte_per_ns_device', None)
    last_bandwidth = last_cache.pop('bandwidth_byte_per_ns_device', None)
    first_cache.pop('source', None)
    last_cache.pop('source', None)
    if (first_cache != last_cache or type(first_bandwidth) not in (float, int) or
        not 0 < first_bandwidth <= 10000 or last_bandwidth != 1.e8):
        raise ValueError('invalid shared replica service counterfactual')


def read_window_option(options):
    value = options.get('layout_analytic_buffer_read_window',
                        os.environ.get('FLAGTREE_EARLY_ANALYTIC_BUFFER_READ_WINDOW', '0'))
    if isinstance(value, str) and value in ('0', '1'):
        value = value == '1'
    if type(value) is not bool:
        raise ValueError('analytic buffer read window option must be bool')
    return value


def without_read_window(payload):
    profile = json.loads(payload)
    concurrency = profile.get('buffer_concurrency') if isinstance(profile, dict) else None
    window = concurrency.pop('read_windows', None) if isinstance(concurrency, dict) else None
    if not isinstance(window, dict) or window.get('require_scalar_contract') is not True:
        raise ValueError('buffer read window deployment requires the scalar and storage contract')
    return profile, window


@lru_cache(maxsize=2)
def validate_read_window_profiles(primary, comparisons):
    if len(comparisons) != READ_WINDOW_SCENARIOS:
        raise ValueError('buffer read window deployment requires four calibrated scenarios')
    base, window = without_read_window(primary)
    reference = window.get('cases')
    def keys(cases):
        try:
            return [tuple(row[k] for k in ('grid_ctas', 'waves', 'packets',
                                           'words_per_segment', 'unique_waves')) for row in cases]
        except (KeyError, TypeError) as error:
            raise ValueError('invalid read window endpoint keys') from error
    if not isinstance(reference, list) or not reference:
        raise ValueError('buffer read window profile requires measured endpoints')
    fingerprints = {(False, window.get('readiness'))}
    price_sets = {json.dumps(reference, sort_keys=True)}
    for payload in comparisons:
        remainder, scenario = without_read_window(payload)
        rows = scenario.get('cases') or []
        if remainder != base or keys(rows) != keys(reference):
            raise ValueError('buffer read window comparison may change only the window endpoints and readiness')
        price_sets.add(json.dumps(rows, sort_keys=True))
        fingerprints.add((rows != reference, scenario.get('readiness')))
    if len(price_sets) != 2 or fingerprints != READ_WINDOW_FIELDS:
        raise ValueError('buffer read window requires two endpoint sets and two readiness policies')
    return json.dumps(base, separators=(',', ':'), sort_keys=True)


def read_window_is_eligible(score):
    window = score.get('buffer_read_window', {})
    return (score.get('deployment_ineligible_reason') == BUFFER_READ_WINDOW_LIMIT and
            window.get('scalar_contract_checked') is True and window.get('storage_disjoint_proved') is True and
            window.get('packets_per_wave') in (8, 16, 32))


def scalar_window_matches(assembly, expected):
    """Verify the first physical read burst after the early ranking is frozen."""
    scratch = re.findall(r'^[ \t]*\.amdhsa_private_segment_fixed_size[ \t]+(\d+)', assembly, re.M)
    if scratch != ['0']:
        return False
    ops = _BUFFER_WINDOW_OPS.findall(assembly)
    first_buffer = next((i for i, op in enumerate(ops) if op.startswith('buffer_')), len(ops))
    window = ops[first_buffer:first_buffer + expected]
    after = first_buffer + expected
    return window == ['buffer_load_dword'] * expected and after < len(ops) and ops[after].startswith('s_waitcnt')


def whole_wave_masks(values):
    full_wave = (1 << 64) - 1
    return bool(values) and all(int(mask, 16) in (0, full_wave) for mask in values)


def masked_vmem_option(options):
    value = options.get('layout_analytic_masked_vmem', os.environ.get('FLAGTREE_EARLY_ANALYTIC_MASKED_VMEM', '0'))
    if isinstance(value, str) and value in ('0', '1'):
        value = value == '1'
    if type(value) is not bool:
        raise ValueError('analytic masked VMEM experiment option must be bool')
    return value


@lru_cache(maxsize=2)
def validate_masked_vmem_profiles(profiles):
    if len(profiles) < 4 or len(profiles) != len(set(profiles)):
        raise ValueError('masked VMEM comparison requires distinct independent price endpoints')
    for payload in profiles:
        profile = json.loads(payload)
        group = profile.get('buffer_concurrency', {}).get('grouped_predicate_reads', {})
        scalar = profile.get('scalar_memory', {}).get('runtime_bf16_mask', {})
        if (group.get('group_lanes') != 8 or group.get('active_groups') != 2 or
                scalar.get('active') is not True or
                any('BW1000 masked read/write completion envelope' not in service.get('source', '')
                    for service in (group, scalar))):
            raise ValueError('masked VMEM comparison requires independently calibrated active endpoints')


def masked_vmem_is_eligible(score):
    reasons = set(score.get('deployment_ineligible_reasons', ()))
    if (score.get('deployment_ineligible_reason') not in reasons or not reasons <= MASKED_VMEM_LIMITS):
        return False
    scope = score.get('masked_vmem_read_write_scope', {})
    if (scope.get('read_write_storage_disjoint') is not True or
            scope.get('ordered_header_scalar_and_terminal_writes') is not True or
            not 320 <= score.get('grid_ctas', 0) <= 1040 or
            not 0 < scope.get('max_header_buffer_reads_per_cta', 0) <= 3 or
            not 0 < scope.get('max_output_buffer_writes_per_cta', 0) <= 2 or
            not 0 < scope.get('max_scalar_reads_per_cta', 0) <= 8):
        return False
    group = score.get('buffer_grouped_predicate', {})
    scalar = score.get('runtime_scalar_bf16_mask', {})
    if (group.get('group_lanes') != 8 or group.get('active_groups') != 2 or
            group.get('proved_matching_load_instances') != group.get('load_instances') or
            not group.get('load_instances') or scalar.get('scenario') != 'active' or
            scalar.get('proved_matching_dispatches') != scalar.get('wave_dispatches') or
            not scalar.get('wave_dispatches')):
        return False
    waves = score.get('num_warps')
    if waves not in (1, 2, 4, 8):
        return False
    batches = score.get('buffer_concurrency', {}).get('batches', ())
    if not batches:
        return False
    for batch in batches:
        if batch.get('packets') != 1 or batch.get('active_ctas_per_cu') not in (4, 5, 6, 8, 12, 13):
            return False
        if batch['direction'] == 'store':
            if (batch['lane_bytes'] != 4 or batch['packet_order'] != 'compact-mask' or
                    batch.get('wave_masks') != ['ff'] + ['0'] * (waves - 1)):
                return False
        elif (batch['lane_bytes'] != 2 or batch.get('lane_pattern') != 'full' or
              batch.get('packets_per_stripe') != 1 or batch.get('origin_phase_bytes', 0) != 0):
            return False
        elif batch['packet_order'] == 'address-basis':
            basis = batch.get('address_basis_bytes', ())
            while basis and basis[-1] == 0:
                basis = basis[:-1]
            if basis not in ([2, 4, 8], [2, 4, 8, 16, 32, 64]):
                return False
        elif waves != 1 or batch['packet_order'] != 'wave-major':
            return False
    return True


def masked_vmem_suffix_matches(assembly, scope):
    if re.findall(r'^\s*\.amdhsa_private_segment_fixed_size\s+(\d+)', assembly, re.M) != ['0']:
        return False
    actual = re.findall(r'^\s+((?:buffer|global|flat)_(?:load|store)_\w+)\s', assembly, re.M)
    expected = (['buffer_load_ushort'] * scope['max_header_buffer_reads_per_cta'] +
                ['global_load_ushort'] * scope['max_scalar_reads_per_cta'] +
                ['buffer_store_dword'] * scope['max_output_buffer_writes_per_cta'])
    return actual == expected


@lru_cache(maxsize=2)
def validate_compact_profiles(profiles):
    if len(profiles) != 7 or len(set(profiles)) != 7:
        raise ValueError('compact mask comparison requires seven distinct resident profiles')
    for payload in profiles:
        profile = json.loads(payload)
        buffer = profile.get('buffer_concurrency') if isinstance(profile, dict) else None
        if not isinstance(buffer, dict) or not buffer.get('compact_cases'):
            raise ValueError('compact mask comparison requires compact buffer endpoints in each profile')


def compact_baseline_is_eligible(score):
    if score.get('deployment_ineligible_reason') != BUFFER_COMPACT_MASK_LIMIT:
        return False
    compact = [batch for batch in score.get('buffer_concurrency', {}).get('batches', ())
               if 'wave_masks' in batch]
    return bool(compact) and all(
        batch['packet_order'] == 'compact-mask' and batch['packets'] == 1
        and whole_wave_masks(batch['wave_masks']) for batch in compact
    )


@lru_cache(maxsize=7)
def compact_completion_scenarios(payload):
    """Keep issue costs and test removing excess compact completion delays."""
    result = []
    for directions in (('load',), ('store',), ('load', 'store')):
        profile = json.loads(payload)
        for entry in profile['buffer_concurrency']['compact_cases']:
            if (entry['direction'] in directions and 'address_basis' not in entry
                    and whole_wave_masks(entry['wave_masks'])):
                for point in entry['wave_endpoints']:
                    # The profile reader requires a strictly positive endpoint.
                    point['completion_ns'] = max(point['issue_ns'], 1e-6)
        scenario = json.dumps(profile, separators=(',', ':'))
        result.append(scenario)
    return tuple(result)


def composition_advantage(default_scores, candidate_scores):
    fastest_default = min(default_scores) + BW1000_LAUNCH_FLOOR_NS
    slowest_candidate = max(candidate_scores) + BW1000_LAUNCH_FLOOR_NS
    return fastest_default / slowest_candidate


UNIFIED_DISABLED_OPTIONS = dict(
    layout_analytic_fallback_profile="",
    layout_analytic_fallback_ties=False,
    layout_analytic_sector_prices="",
    layout_analytic_collective_fallback=False,
    layout_analytic_mmac_fallback=False,
    layout_analytic_mmac_issue_supply="",
    layout_analytic_loop_exchange=False,
    layout_analytic_sector_issue_supply="",
    layout_analytic_wave_pair=False,
    layout_analytic_buffer_composition=False,
    layout_analytic_compact_mask=False,
    layout_analytic_masked_vmem=False,
    layout_analytic_buffer_read_window=False,
)


def validate_read_window_review_profiles(profiles):
    if (not isinstance(profiles, tuple) or len(profiles) != 1 + READ_WINDOW_SCENARIOS
            or any(not isinstance(p, str) or not 0 < len(p.encode()) <= SERVICE_PROFILE_MAX_BYTES
                   for p in profiles)):
        raise ValueError("cross-W read window review requires four calibrated profile payloads")
    validate_read_window_profiles(profiles[0], profiles[1:])


def unified_deployment(options):
    return options.get("layout_analytic_deployment",
                       os.environ.get("FLAGTREE_EARLY_ANALYTIC_DEPLOYMENT", "unified")) == "unified"


@lru_cache(maxsize=16)
def unified_event_profile(payload):
    """Keep resident endpoint prices and remove legacy override scenarios."""
    profile = json.loads(payload)
    concurrency = profile.get("buffer_concurrency")
    if isinstance(concurrency, dict):
        concurrency.pop("read_windows", None)
        concurrency.pop("compact_cases", None)
    return json.dumps(profile, sort_keys=True, separators=(",", ":"), allow_nan=False)


def unified_profile_set(primary, comparisons):
    # R17 read-window variants can become identical after removing overrides.
    return tuple(dict.fromkeys(map(unified_event_profile, (primary, *comparisons))))


@lru_cache(maxsize=8)
def validate_resource_fallback_profile(payload):
    if not isinstance(payload, str) or not 0 < len(payload.encode()) <= SERVICE_PROFILE_MAX_BYTES:
        raise ValueError("invalid structural resource fallback profile payload")
    profile = json.loads(payload)
    if (not isinstance(profile, dict) or profile.get("structural_service_demand") != "rank-only-v1"
            or profile.get("structural_wave_exposure") != "bw1000-issue-dependency-v1"):
        raise ValueError("resource fallback requires the R17 BW1000 service-demand profile")


@lru_cache(maxsize=8)
def bundled_layout_price(name):
    return (Path(__file__).parent / "layout_prices" / name).read_text(encoding="utf-8")


def bind_analytic_options(options):
    deployment = options.get('layout_analytic_deployment',
                             os.environ.get('FLAGTREE_EARLY_ANALYTIC_DEPLOYMENT', 'unified'))
    if deployment == 'unified':
        # These are legacy selectors, not native hardware price parameters.
        # Mask inherited production environment options before binding.
        options = {**options, **UNIFIED_DISABLED_OPTIONS}
    resource_fallback = options.get("layout_analytic_resource_fallback_profile")
    if resource_fallback is None:
        filename = os.environ.get("FLAGTREE_EARLY_ANALYTIC_RESOURCE_FALLBACK_PROFILE") if deployment == "unified" else ""
        if filename is None and deployment == "unified":
            resource_fallback = bundled_layout_price("PROFILE.json")
        else:
            resource_fallback = Path(filename).read_text() if filename else ""
    if resource_fallback != "":
        validate_resource_fallback_profile(resource_fallback)
        if deployment != "unified":
            raise ValueError("resource fallback requires unified analytic deployment")
    special = options.get("layout_analytic_r17_special_prices")
    if special is None:
        filename = os.environ.get("FLAGTREE_EARLY_ANALYTIC_R17_SPECIAL_PRICES") if deployment == "unified" else ""
        if filename is None and deployment == "unified" and resource_fallback:
            special = bundled_layout_price("PRICE.json")
        else:
            special = Path(filename).read_text() if filename else ""
    if special != "":
        if deployment != "unified" or not resource_fallback or not isinstance(special, str):
            raise ValueError("R17 mechanism fallbacks require unified scoring and the structural resource profile")
        if len(special.encode()) > SERVICE_PROFILE_MAX_BYTES:
            raise ValueError("invalid R17 sector price payload size")
        from .layout_sector_search import validate_prices

        validate_prices(special)
    window_review = options.get("layout_analytic_read_window_review_profiles")
    if window_review is None:
        paths = os.environ.get("FLAGTREE_EARLY_ANALYTIC_READ_WINDOW_REVIEW_PROFILES") if deployment == "unified" else ""
        if paths is None and resource_fallback:
            window_review = tuple(bundled_layout_price(stem + ".json") for stem in
                                  ("median-batch-drain", "median-uniform-progress", "p90-batch-drain", "p90-uniform-progress"))
        else:
            window_review = tuple(Path(path).read_text() for path in (paths or "").split(os.pathsep) if path)
    if window_review != ():
        if deployment != "unified" or not resource_fallback:
            raise ValueError("cross-W read window review requires unified scoring and the resource profile")
        validate_read_window_review_profiles(window_review)
    payload=options.get('layout_analytic_profile','')
    if not payload:
        filename=os.environ.get('FLAGTREE_EARLY_ANALYTIC_PROFILE','')
        if filename:
            payload = Path(filename).read_text()
        elif deployment == "unified":
            payload = bundled_layout_price("nominal.json")
        else:
            raise ValueError("early analytic search requires FLAGTREE_EARLY_ANALYTIC_PROFILE or an explicit profile payload")
    if not isinstance(payload, str) or not 0 < len(payload.encode()) <= SERVICE_PROFILE_MAX_BYTES:
        raise ValueError('invalid analytic service profile payload size')
    initial=options.get('num_warps',4)
    domain=canonical_num_warps(options.get('layout_num_warps',os.environ.get('FLAGTREE_LAYOUT_TUNING_NUM_WARPS',(1,2,4,8))),initial)
    def integer(field,env,default,limit):
        value=options.get(field,os.environ.get('FLAGTREE_LAYOUT_TUNING_'+env,str(default)))
        if isinstance(value,str) and value.isdigit():value=int(value)
        if type(value) is not int or not 1<=value<=limit:raise ValueError('invalid '+field)
        return value
    allow=options.get('layout_analytic_allow_assumptions',os.environ.get('FLAGTREE_EARLY_ANALYTIC_ALLOW_ASSUMPTIONS','1' if deployment == 'unified' else '0'))
    if isinstance(allow,str):
        if allow not in ('0','1'):raise ValueError('analytic assumption mode must be 0 or 1')
        allow=allow=='1'
    if type(allow) is not bool:raise ValueError('analytic assumption option must be bool')
    project = options.get('layout_analytic_project_layouts',
                          os.environ.get('FLAGTREE_EARLY_ANALYTIC_PROJECT_LAYOUTS', '1' if deployment == 'unified' else '0'))
    if isinstance(project, str) and project in ('0', '1'):
        project = project == '1'
    if type(project) is not bool:
        raise ValueError('analytic layout cleanup option must be bool')
    hoist_loop_offsets = options.get('layout_analytic_hoist_loop_offsets',
                                     os.environ.get('FLAGTREE_EARLY_ANALYTIC_HOIST_LOOP_OFFSETS', '0' if deployment == 'unified' and project else '1'))
    if isinstance(hoist_loop_offsets, str) and hoist_loop_offsets in ('0', '1'):
        hoist_loop_offsets = hoist_loop_offsets == '1'
    if type(hoist_loop_offsets) is not bool or (not hoist_loop_offsets and not project):
        raise ValueError('changing early loop offset hoisting requires pre-score layout cleanup')
    locality = options.get('layout_analytic_thread_locality',
                           os.environ.get('FLAGTREE_EARLY_ANALYTIC_THREAD_LOCALITY', '0'))
    if isinstance(locality, str) and locality in ('0', '1'):
        locality = locality == '1'
    if type(locality) is not bool or (locality and not project):
        raise ValueError('early thread locality requires pre-score layout cleanup')
    composition = options.get('layout_analytic_buffer_composition',
                              os.environ.get('FLAGTREE_EARLY_ANALYTIC_BUFFER_COMPOSITION', '0'))
    if isinstance(composition, str) and composition in ('0', '1'):
        composition = composition == '1'
    if type(composition) is not bool:
        raise ValueError('analytic buffer composition option must be bool')
    compact_mask = options.get('layout_analytic_compact_mask',
                               os.environ.get('FLAGTREE_EARLY_ANALYTIC_COMPACT_MASK', '0'))
    if isinstance(compact_mask, str) and compact_mask in ('0', '1'):
        compact_mask = compact_mask == '1'
    if type(compact_mask) is not bool:
        raise ValueError('analytic compact mask option must be bool')
    comparison = options.get('layout_analytic_comparison_profiles')
    if comparison is None:
        filenames = os.environ.get('FLAGTREE_EARLY_ANALYTIC_COMPARISON_PROFILES', '')
        comparison = tuple(Path(filename).read_text() for filename in filenames.split(os.pathsep) if filename)
    if isinstance(comparison, list):
        comparison = tuple(comparison)
    fallback = options.get("layout_analytic_fallback_profile")
    if fallback is None:
        path = os.environ.get("FLAGTREE_EARLY_ANALYTIC_FALLBACK_PROFILE")
        fallback = Path(path).read_text() if path else ""
    ties = options.get("layout_analytic_fallback_ties", os.environ.get("FLAGTREE_EARLY_ANALYTIC_FALLBACK_TIES", "0"))
    if isinstance(ties, str) and ties in ("0", "1"):
        ties = ties == "1"
    if type(ties) is not bool or (ties and not fallback):
        raise ValueError("shared-traffic tie selection requires a fallback profile")
    sector_prices = options.get("layout_analytic_sector_prices", "")
    if deployment != "unified" and not sector_prices and (price_file := os.environ.get("FLAGTREE_EARLY_ANALYTIC_SECTOR_PRICES")):
        sector_prices = Path(price_file).read_text()
    collective_fallback = options.get("layout_analytic_collective_fallback",
                                      os.environ.get("FLAGTREE_EARLY_ANALYTIC_COLLECTIVE_FALLBACK", "0"))
    if isinstance(collective_fallback, str) and collective_fallback in ("0", "1"):
        collective_fallback = collective_fallback == "1"
    if type(collective_fallback) is not bool or (collective_fallback and not fallback):
        raise ValueError("projected collective selection requires an ordinary fallback profile")
    mmac_fallback = options.get("layout_analytic_mmac_fallback",
                                os.environ.get("FLAGTREE_EARLY_ANALYTIC_MMAC_FALLBACK", "0"))
    if isinstance(mmac_fallback, str) and mmac_fallback in ("0", "1"):
        mmac_fallback = mmac_fallback == "1"
    if type(mmac_fallback) is not bool or (mmac_fallback and not collective_fallback):
        raise ValueError("projected MMAC selection requires the projected collective path")
    mmac_issue_supply = options.get("layout_analytic_mmac_issue_supply",
                                    os.environ.get("FLAGTREE_EARLY_ANALYTIC_MMAC_ISSUE_SUPPLY", ""))
    if type(mmac_issue_supply) is not str:
        raise ValueError("projected MMAC issue supply mode must be a string")
    if mmac_issue_supply:
        from .layout_mmac_issue_supply import ISSUE_SUPPLY_DEPTH
        if not mmac_fallback or mmac_issue_supply not in ISSUE_SUPPLY_DEPTH:
            raise ValueError("projected MMAC issue supply requires an enabled replica fallback and a known mode")
    loop_exchange = options.get("layout_analytic_loop_exchange", os.environ.get("FLAGTREE_EARLY_ANALYTIC_LOOP_EXCHANGE", "0"))
    if isinstance(loop_exchange, str) and loop_exchange in ("0", "1"):
        loop_exchange = loop_exchange == "1"
    if type(loop_exchange) is not bool or (loop_exchange and not mmac_issue_supply):
        raise ValueError("loop collective exchange requires the ordinary issue-supply path")
    wave_pair = options.get("layout_analytic_wave_pair", os.environ.get("FLAGTREE_EARLY_ANALYTIC_WAVE_PAIR", "0"))
    if isinstance(wave_pair, str) and wave_pair in ("0","1"):
        wave_pair = wave_pair == "1"
    if type(wave_pair) is not bool or (wave_pair and not collective_fallback):
        raise ValueError("wave-pair comparison requires the ordinary projected-layout pool")
    sector_issue = options.get("layout_analytic_sector_issue_supply", os.environ.get("FLAGTREE_EARLY_ANALYTIC_SECTOR_ISSUE_SUPPLY", ""))
    if sector_issue:
        from .layout_mmac_issue_supply import ISSUE_SUPPLY_DEPTH
    if type(sector_issue) is not str or (sector_issue and (not sector_prices or sector_issue not in ISSUE_SUPPLY_DEPTH)):
        raise ValueError("sector issue supply requires measured sector prices and a supported depth")
    bound=dict(layout_analytic_profile=payload,layout_analytic_resource_fallback_profile=resource_fallback,layout_analytic_r17_special_prices=special,
        layout_analytic_read_window_review_profiles=window_review,layout_analytic_fallback_profile=fallback,layout_analytic_fallback_ties=ties,layout_analytic_sector_prices=sector_prices,layout_analytic_allow_assumptions=allow,
        layout_analytic_collective_fallback=collective_fallback, layout_analytic_wave_pair=wave_pair,
        layout_analytic_mmac_fallback=mmac_fallback,
        layout_analytic_mmac_issue_supply=mmac_issue_supply, layout_analytic_loop_exchange=loop_exchange, layout_analytic_sector_issue_supply=sector_issue,
        layout_analytic_project_layouts=project,
        layout_analytic_hoist_loop_offsets=hoist_loop_offsets,
        layout_analytic_thread_locality=locality,
        layout_analytic_buffer_composition=composition,
        layout_analytic_compact_mask=compact_mask,
        layout_analytic_masked_vmem=masked_vmem_option(options),
        layout_analytic_buffer_read_window=read_window_option(options),
        layout_analytic_deployment=deployment,
        layout_analytic_comparison_profiles=comparison,
        layout_analytic_trials=integer('layout_analytic_trials','TRIALS',64,4096),
        layout_analytic_candidates=integer('layout_analytic_candidates','CANDIDATES',12,32),
        layout_analytic_beam=integer('layout_analytic_beam','BEAM',3,32),layout_num_warps=domain)
    if deployment == "unified":
        primary, *scenarios = unified_profile_set(payload, comparison)
        bound.update(layout_analytic_profile=primary, layout_analytic_comparison_profiles=tuple(scenarios))
    divide_budget(bound['layout_analytic_trials'],domain or (initial,))
    return bound


def absolute_score(report,profile_sha,context_sha,model_version=MODEL_VERSION):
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


def freeze_ranking(branches,initial,profile_sha,context_sha,fixed_sha,model_version=MODEL_VERSION):
    ranked=[]
    for branch in branches:
        report=branch.get('report',{})
        if not report.get('available'):continue
        if (report.get('active_scorer')!='early-analytic' or report.get('fallback_allowed') is not False or
            report.get('fixed_program_sha256')!=fixed_sha or report.get('ir_committed') is not True):
            raise ValueError('invalid native analytic search contract')
        for row in report['trials']:
            if not row['model_supported']:continue
            if not row['ir_legal'] or row['backend_compilable'] is not None:
                raise ValueError('analytic ranking already contains backend feedback')
            score = row['score']
            entry = dict(num_warps=branch['num_warps'], trial=row['trial'],
                         predicted_ns=absolute_score(score, profile_sha, context_sha, model_version),
                         input_sha256=score['input_sha256'])
            if reason := score.get('deployment_ineligible_reason'):
                entry['deployment_ineligible_reason'] = reason
            if read_window_is_eligible(score):
                entry['buffer_read_window'] = score['buffer_read_window']
            if masked_vmem_is_eligible(score):
                entry['masked_vmem_read_write_scope'] = score['masked_vmem_read_write_scope']
            if original := row.get('materialized_input_sha256'):
                entry['materialized_input_sha256'] = original
            ranked.append(entry)
    ranked.sort(key=lambda row:(row['predicted_ns'],row['num_warps']!=initial,row['num_warps'],row['trial']))
    payload=json.dumps(ranked,sort_keys=True,separators=(',',':'),allow_nan=False)
    return ranked,digest(payload)


def freeze_service_demand(branches, initial, profile_sha, context_sha, fixed_sha):
    ranked = []
    for branch in branches:
        native = branch.get("report", {})
        for trial in native.get("trials", []):
            score = trial.get("structural_score", {})
            if not score.get("available"):
                continue
            cost = score.get("service_demand_ns")
            repeated = score.get("eight_trip_demand_ns")
            if (not trial["ir_legal"] or trial["backend_compilable"] is not None or
                    native.get("fixed_program_sha256") != fixed_sha or
                    native.get("backend_lowering_calls") != 0 or score.get("deployment_eligible") is not False or
                    score.get("method") not in {"hcu-early-service-demand-v1",
                                                "hcu-early-service-demand-v1+wave-exposure-v1"} or
                    score.get("profile_payload_sha256") != profile_sha or
                    score.get("execution_context_sha256") != context_sha or
                    not all(isinstance(x, (float, int)) and math.isfinite(x) and x >= 0 for x in (cost, repeated))):
                raise ValueError("invalid structural service demand contract")
            ranked.append(dict(num_warps=branch["num_warps"], trial=trial["trial"],
                               input_sha256=score["input_sha256"],
                               materialized_input_sha256=trial.get("materialized_input_sha256", score["input_sha256"]),
                               service_demand_ns=cost, eight_trip_demand_ns=repeated))
    ranked.sort(key=lambda r: (r["service_demand_ns"], r["num_warps"] != initial, r["num_warps"], r["trial"]))
    return ranked


def take_validated_stage(stages, name, source):
    """Consume a validated output only for its original stage input."""
    if not stages:
        return None
    expected, output = stages.pop(name, (None, None))
    if expected is not None and (source is expected if name == 'llir' else source == expected):
        return output
    stages.clear()
    return None


def comparison_scores(native, module, options, grid, profiles, *, default_composition=False,
                      read_window=False, compact_baseline=False, masked_vmem=False, executor=None, parse_module=None):
    context_sha = digest(options.layout_execution_context)

    def score(profile):
        payload, version, sha = profile
        candidate = parse_module() if parse_module is not None else module
        report = json.loads(native.score_early_layout(
            candidate, options.layout_execution_context, STAGE, payload, grid,
            options.layout_analytic_allow_assumptions))
        reason = report.get('deployment_ineligible_reason')
        supported = (compact_baseline_is_eligible(report) if compact_baseline else
                     masked_vmem_is_eligible(report) if masked_vmem else
                     read_window_is_eligible(report) if read_window else
                     not reason or (default_composition and reason == BUFFER_COMPOSITION_LIMIT))
        if not report.get('score_available') or not supported:
            return None
        return absolute_score(report, sha, context_sha, version)

    return list(map(score, profiles) if executor is None else executor.map(score, profiles))


def search_analytic_layouts(source,metadata,options,backend_cls,*,rank_only=False,
                            validated_stages=None, structural_beam_only=False, ordinary_prefix=False, _preflight=False,
                            frozen_candidates=None, on_frozen_scores=None, parallel_frozen_calendar=False,
                            frozen_seed_scores=(), frozen_seed_projections=None, frozen_normal=None):
    """Run production beam search. Experiments can stop at the ranking boundary."""

    from triton._C.libtriton import ir,hcu,passes
    from triton.backends.compiler import GPUTarget
    from triton.runtime._layout_model_context import parse_context
    from triton.runtime.errors import HSACOError
    if not hasattr(hcu,'run_early_layout_search'):raise RuntimeError('native early analytic search binding unavailable')
    context=parse_context(options.layout_execution_context);grid=context['grid']
    if grid is None:raise ValueError('analytic search requires the actual bound grid')
    unified = options.layout_analytic_deployment == "unified"
    if frozen_candidates is not None and (not unified or not options.layout_analytic_project_layouts):
        raise ValueError("frozen candidates require unified scoring with native projections")
    if unified:
        primary, *scenarios = unified_profile_set(
            options.layout_analytic_profile, options.layout_analytic_comparison_profiles)
        options = replace(options, layout_analytic_profile=primary,
                          layout_analytic_comparison_profiles=tuple(scenarios))
    route = None
    sector_payload = getattr(options, "layout_analytic_sector_prices", "")
    collective_fallback = getattr(options, "layout_analytic_collective_fallback", False) and not rank_only
    mmac_fallback = getattr(options, "layout_analytic_mmac_fallback", False) and not rank_only
    mmac_issue_supply = getattr(options, "layout_analytic_mmac_issue_supply", "")
    loop_exchange = getattr(options, "layout_analytic_loop_exchange", False) and not rank_only
    sector_issue_supply = getattr(options, "layout_analytic_sector_issue_supply", "")
    wave_pair = getattr(options, "layout_analytic_wave_pair", False) and not rank_only
    sector_route = False
    if options.layout_analytic_fallback_profile:
        fallback = options.layout_analytic_fallback_profile
        admit_ties = options.layout_analytic_fallback_ties
        strict = replace(options, layout_analytic_fallback_profile="", layout_analytic_fallback_ties=False,
                         layout_analytic_sector_prices="", layout_analytic_collective_fallback=False,
                         layout_analytic_mmac_fallback=False, layout_analytic_mmac_issue_supply="", layout_analytic_loop_exchange=False, layout_analytic_sector_issue_supply="", layout_analytic_wave_pair=False)
        probe_options = replace(strict, layout_num_warps=(strict.num_warps,), layout_analytic_trials=1,
                                layout_analytic_candidates=1, layout_analytic_beam=1)
        probe = search_analytic_layouts(source, {}, probe_options, backend_cls, rank_only=True, _preflight=True)
        if probe["backend_lowering_calls_during_ranking"] or any(
                row["trial"] != 0 or row["num_warps"] != options.num_warps for row in probe["frozen_ranking"]):
            raise ValueError("calibrated default feasibility probe violated its one-layout contract")
        calibrated = bool(probe["frozen_ranking"])
        fallback_choice = "traffic-tie-issue" if admit_ties else "traffic-issue"
        route = dict(policy="calibrated-default-else-common-traffic-ties-v1" if admit_ties else
                     "calibrated-default-else-common-traffic-v1", structural_policy=fallback_choice,
                     path="calibrated" if calibrated else "common-traffic",
                     probe_status=probe["branches"][0]["status"], probe_trials=probe["trials_consumed"],
                     initial_num_warps=options.num_warps, probe_ranking_sha256=probe["frozen_ranking_sha256"],
                     calibrated_profile_sha256=digest(strict.layout_analytic_profile),
                     structural_profile_sha256=digest(fallback))
        if sector_payload:
            from .layout_sector_search import seed_probe
            flags = seed_probe(source,strict,backend_cls,grid,require_buffer_mapping=collective_fallback)
            sector_route = any(flags.values())
            route.update(sector_seed_probes=flags, sector_probe_trials=len(flags),
                         sector_prices_sha256=digest(sector_payload))
            if sector_route:
                route.update(path="projected-sector", structural_policy="projected-sector")
        options = strict if calibrated and not sector_route else replace(
            strict, layout_analytic_profile=fallback, layout_analytic_deployment=fallback_choice,
            layout_analytic_allow_assumptions=True, layout_analytic_project_layouts=False,
            layout_analytic_hoist_loop_offsets=True, layout_analytic_thread_locality=False,
            layout_analytic_buffer_composition=False, layout_analytic_compact_mask=False,
            layout_analytic_masked_vmem=False, layout_analytic_buffer_read_window=False,
            layout_analytic_comparison_profiles=())
    choices=options.layout_num_warps or (options.num_warps,)
    if frozen_candidates is None:
        budgets=divide_budget(options.layout_analytic_trials,choices)
    else:
        if set(frozen_candidates) != set(choices) or any(not rows for rows in frozen_candidates.values()):
            raise ValueError("frozen candidates must cover every registered warp count")
        budgets = {warps: len(frozen_candidates[warps]) for warps in choices}
        if sum(budgets.values()) != options.layout_analytic_trials:
            raise ValueError("frozen candidate count differs from the trial budget")
    profile_sha=digest(options.layout_analytic_profile);context_sha=digest(options.layout_execution_context)
    structural_model = json.loads(options.layout_analytic_profile).get("structural_service_demand")
    if unified and structural_model:
        raise ValueError("unified scoring requires an event profile")
    if structural_model == "rank-only-v2-mmac" and not rank_only:
        raise ValueError("measured MMAC structural windows require an explicit ranking-only experiment")
    model_version = model_version_for(options.layout_analytic_profile)
    supply_policy = options.layout_analytic_deployment in SUPPLY_DEPLOYMENTS
    if supply_policy:
        ordinary_prefix = structural_beam_only = True
    if structural_beam_only and not rank_only and not supply_policy:
        raise ValueError('structural beam experiments stop at the frozen ranking')
    ttir=str(source)
    fixed, fixed_sha = fixed_program_identity(ttir, options, grid)
    report=dict(schema='early-analytic-warp-search-v1',available=False,initial_num_warps=options.num_warps,
        profile_payload_sha256=profile_sha,fixed_program_sha256=fixed_sha,fixed_program=fixed,
        total_trial_budget=options.layout_analytic_trials,branches=[],backend_attempts=[],
        timing_used_for_selection=False,learned_model_used=False,
        fallback_allowed=not rank_only)
    dump=os.environ.get('FLAGTREE_LAYOUT_TUNING_DUMP','');trace=os.environ.get('FLAGTREE_LAYOUT_TUNING_TRACE','')
    if _preflight:
        dump = trace = ""
    if route:
        report["analytic_route"] = route
    def persist():
        metadata['layout_analytic_search']=report
        if dump:
            path=Path(dump);path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')
    started=time.perf_counter()
    defer_calendar = (unified and options.layout_analytic_project_layouts and not rank_only
                      and not trace and not dump
                      and os.environ.get("FLAGTREE_EARLY_ANALYTIC_PARALLEL_SCORING") != "1"
                      and os.environ.get("FLAGTREE_EARLY_ANALYTIC_COLLECT_PRICE_KEYS") != "1")
    parallel = os.environ.get('FLAGTREE_EARLY_ANALYTIC_PARALLEL_SCORING') == '1'
    parallel_calendar = parallel_frozen_calendar and defer_calendar
    workers = ThreadPoolExecutor(max_workers=4) if parallel or parallel_calendar else nullcontext()
    with tempfile.TemporaryDirectory(prefix='triton-early-analytic-') as temporary, workers as executor:
        root=Path(trace) if trace else Path(temporary)/'candidates';root.mkdir(parents=True,exist_ok=True)
        ttir_file=Path(temporary)/'fixed.ttir';ttir_file.write_text(ttir+'\n')
        branch_options = {warps: replace(options, num_warps=warps, layout_num_warps=()) for warps in choices}
        branch_metadata = {warps: dict(metadata, num_warps=warps) for warps in choices}
        context_backend = (backend_cls(GPUTarget('hip', options.arch, options.warp_size))
                           if parallel or parallel_calendar else None)

        def parse_module(path, *, isolated=False):
            if isolated:
                context = ir.context()
                ir.load_dialects(context)
                context_backend.load_dialects(context)
            else:
                context = source.context
            module = ir.parse_mlir_module(str(path), context)
            module.context = context
            return module

        def evaluate_branch(warps):
            begin=time.perf_counter();row=dict(num_warps=warps,trial_budget=budgets[warps],status='starting')
            opts = branch_options[warps]
            if frozen_candidates is not None:
                from .layout_unified_scoring import score_frozen_branch
                native = score_frozen_branch(
                    hcu, lambda path: parse_module(path, isolated=parallel), frozen_candidates[warps],
                    root / f"warps-{warps}", opts, grid, fixed_sha, backend_cls._layout_address_options(opts),
                    defer_calendar=defer_calendar,
                    frozen_seed_projection=(frozen_seed_projections or {}).get(warps))
                return row | dict(status="evaluated", report=native, analysis_seconds=time.perf_counter() - begin)
            try:
                module = parse_module(ttir_file, isolated=parallel)
                if ordinary_prefix or unified:
                    backend_cls.make_ttgir_layout_prefix(module, opts, prepare_addresses=False)
                else:
                    backend_cls.make_ttgir_layout_prefix(module, opts)
                projection = {}
                if unified:
                    projection["unified_analytic_search"] = True
                if defer_calendar:
                    projection["unified_projection_only"] = True
                if structural_beam_only:
                    projection["structural_beam_only"] = True
                if structural_model == "rank-only-v2-mmac":
                    projection["structural_mmac_compile_options"] = (
                        opts.kpack, opts.matrix_instr_nonkdim, opts.mmac_layout_force, opts.num_stages)
                if options.layout_analytic_project_layouts:
                    projection.update(project_layouts=True,
                                      hoist_loop_offsets=options.layout_analytic_hoist_loop_offsets,
                                      **backend_cls._layout_address_options(options))
                    if options.layout_analytic_thread_locality:
                        projection['project_thread_locality'] = True
                native=json.loads(hcu.run_early_layout_search(module,options.layout_execution_context,
                    options.layout_analytic_profile,grid,fixed_sha,trials=budgets[warps],
                    candidates=options.layout_analytic_candidates,beam_width=options.layout_analytic_beam,
                    allow_profile_assumptions=options.layout_analytic_allow_assumptions,
                    trace_path=str(root/('warps-'+str(warps))),
                    **projection))
                status = 'scored' if native['available'] else 'unsupported'
                if unified and native['available']:
                    status = 'evaluated'
                if structural_beam_only and any(t.get('structural_score', {}).get('available')
                                                for t in native.get('trials', [])):
                    status = 'structurally-scored'
                row.update(status=status, report=native)
            except (ValueError,RuntimeError) as error:row.update(status='early-rejected',reason=str(error))
            row['analysis_seconds'] = time.perf_counter() - begin
            return row

        if not parallel:
            report['branches'] = list(map(evaluate_branch, choices))
        else:
            # Launch branches with more potential wave work first. Consume
            # results in canonical warp order so ties and traces stay stable.
            work_order = sorted(choices, key=lambda warps: budgets[warps] * warps, reverse=True)
            futures = {warps: executor.submit(evaluate_branch, warps) for warps in work_order}
            report['branches'] = [futures[warps].result() for warps in choices]
        reviewed = None
        if unified:
            from .layout_unified_scoring import score_search_pool

            report.update(score_search_pool(
                report["branches"], root, parse_module, options, grid, hcu, fixed_sha,
                deployment_only=defer_calendar,
                calendar_executor=executor if parallel_calendar else None,
                parse_calendar_module=lambda path: parse_module(path, isolated=True),
                frozen_seed_scores=frozen_seed_scores))
            if options.layout_analytic_resource_fallback_profile:
                from .layout_unified_scoring import load_candidate, review_cross_w, score_resource_fallback

                def load_ordinary(row):
                    return load_candidate(root, row, parse_module, scored=False)

                def load_projected(row):
                    return load_candidate(root, row, parse_module, scored=True)

                report["resource_fallback"] = score_resource_fallback(
                    report, options, grid, hcu, fixed_sha, load_ordinary, load_projected)
                reviewed, evidence = review_cross_w(
                    report, options, grid, hcu, fixed_sha, load_ordinary, load_projected)
                if evidence is not None:
                    report["cross_w_review"] = evidence | {
                        "proposal": (None if reviewed is None else
                                     {key: reviewed[key] for key in ("num_warps", "trial", "input_sha256")})}
            ranked = report["frozen_ranking"]
            ranking_sha = report["frozen_ranking_sha256"]
        else:
            ranked,ranking_sha=freeze_ranking(report['branches'],options.num_warps,profile_sha,context_sha,fixed_sha,model_version)
        report.update(frozen_ranking=ranked,frozen_ranking_sha256=ranking_sha,
            all_early_scores_finished=True,backend_lowering_calls_during_ranking=0,
            trials_consumed=sum(b.get('report',{}).get('trials_consumed',0) for b in report['branches']))
        if on_frozen_scores is not None:
            on_frozen_scores(report)
        if structural_model in {"rank-only-v1", "rank-only-v2-mmac"}:
            structural = freeze_service_demand(report["branches"], options.num_warps, profile_sha, context_sha, fixed_sha)
            if structural_model == "rank-only-v2-mmac":
                scores = {(branch["num_warps"], row["trial"]): row.get("structural_score", {})
                          for branch in report["branches"] for row in branch.get("report", {}).get("trials", [])
                          if row.get("ir_legal")}
                structural, report["mmac_window_pool"] = apply_measured_mmac_windows(
                    structural, scores, options.num_warps)
            report["frozen_structural_ranking"] = structural
            report["frozen_structural_ranking_sha256"] = digest(json.dumps(structural, sort_keys=True, separators=(",", ":"),
                                                                          allow_nan=False))
        if report['trials_consumed']>options.layout_analytic_trials:raise RuntimeError('analytic global trial budget exceeded')
        sector_work = {} if collective_fallback and sector_route else None
        if supply_policy:
            def load_ownership(warps, trial):
                module = parse_module(root / f"warps-{warps}" / f"candidate-{trial}.ttgir")
                return json.loads(hcu.early_wave_supply_resources(module))
            supply_picks, supply_evidence = freeze_native_supply(
                report["branches"], options.num_warps, grid, json.loads(options.layout_analytic_profile),
                load_ownership, shared_traffic=options.layout_analytic_deployment.startswith("traffic-"),
                admit_physical_ties=options.layout_analytic_deployment.startswith("traffic-tie-"))
            if sector_route:
                from .layout_sector_search import choose, validate_prices
                def load_sector(warps, trial):
                    return (parse_module(root / f"warps-{warps}" / f"candidate-{trial}.ttgir"),
                            branch_options[warps])
                chosen, evidence = choose(structural, options.num_warps, grid, options.layout_analytic_profile,
                                          validate_prices(sector_payload), load_sector, projected_work=sector_work,
                                          require_buffer_mapping=collective_fallback, issue_supply=sector_issue_supply)
                report["sector_selection"] = evidence
                supply_picks["projected-sector"] = chosen
            report.update(wave_supply_policy=options.layout_analytic_deployment, wave_supply_choices=supply_picks,
                          wave_supply_scenarios=supply_evidence, beam_parent_objective="pre-exposure-service-demand",
                          materialization_prefix="ordinary-before-optimize-thread-locality")
        if rank_only:
            report['ranking_only'] = True
            report['elapsed_seconds'] = time.perf_counter() - started
            persist()
            return report

        default_options = replace(options, layout_num_warps=(), layout_analytic_profile='', layout_analytic_deployment='guarded',
                                  layout_analytic_resource_fallback_profile='', layout_analytic_r17_special_prices='',
                                  layout_analytic_read_window_review_profiles=(),
                                  layout_analytic_allow_assumptions=False,
                                  layout_analytic_project_layouts=False,
                                  layout_analytic_hoist_loop_offsets=True,
                                  layout_analytic_thread_locality=False,
                                  layout_analytic_buffer_composition=False,
                                  layout_analytic_compact_mask=False,
                                  layout_analytic_masked_vmem=False,
                                  layout_analytic_buffer_read_window=False,
                                  layout_analytic_comparison_profiles=())
        default_module = None
        default_validation = None
        default_metadata = dict(metadata)

        def parse_trial(row, *, materialized=False, isolated=False, post_motion=False):
            changed = row.get('materialized_input_sha256')
            prefix = 'scored-candidate' if changed and not materialized else 'candidate'
            expected = changed if changed and materialized else row['input_sha256']
            filename = root / f"warps-{row['num_warps']}" / f"{prefix}-{row['trial']}.ttgir"
            module = parse_module(filename, isolated=isolated)
            if guarded and digest(module.str_nodebug()) != expected:
                raise ValueError('replayed early TTGIR differs from its frozen representation')
            if post_motion:
                pm = ir.pass_manager(module.context)
                passes.ttir.add_triton_licm(pm)
                passes.common.add_canonicalizer(pm)
                passes.common.add_cse(pm)
                pm.run(module, 'compact_early_post_buffer_motion')
                if not module.verify():
                    raise ValueError('early post-conversion projection is invalid')
            return module

        def compare_trial(row, module, profiles, *, default_composition=False, read_window=False,
                          compact_baseline=False, masked_vmem=False, post_motion=False):
            return comparison_scores(
                hcu, module, options, grid, profiles, default_composition=default_composition,
                read_window=read_window, compact_baseline=compact_baseline, executor=executor,
                masked_vmem=masked_vmem,
                parse_module=(lambda: parse_trial(row, isolated=True, post_motion=post_motion))
                if executor is not None else None)

        def lower_to_assembly(module, options, metadata):
            replay_file = Path(temporary) / 'replay.ttgir'
            replay_file.write_text(str(module) + '\n')
            copy = ir.parse_mlir_module(str(replay_file), source.context)
            copy.context = source.context
            llir = backend_cls.make_llir(copy, metadata, options)
            return llir, backend_cls.make_amdgcn(llir, metadata, options)

        def try_ordinary_winner(selected, load, *, selection_policy=None, scored_projection=None,
                                read_window_packets=None, normal_projection_sha=None):
            warps, trial = selected["num_warps"], selected["trial"]
            candidate_metadata = dict(metadata)
            candidate_options = replace(default_options, num_warps=warps)
            attempt = dict(num_warps=warps, trial=trial, physical_sha256=selected["materialized_input_sha256"])
            if selection_policy is not None:
                attempt["selection_policy"] = selection_policy
            report["backend_attempts"].append(attempt)
            try:
                module = load(warps, trial)
                if digest(module.str_nodebug()) != selected["materialized_input_sha256"]:
                    raise ValueError("frozen ordinary materialization changed")
                normal = (frozen_normal(warps, trial, candidate_metadata,
                                        compiler_default=normal_projection_sha is not None and trial == 0)
                          if frozen_normal is not None else None)
                if normal is not None:
                    attempt["normal_ttgir_reused"] = True
                    module = normal
                else:
                    module = backend_cls.make_ttgir_after_layout_slot(module, candidate_metadata, candidate_options)
                if frozen_candidates is not None and trial != 0 and module.get_int_attr("ttg.layout_pin_conflict"):
                    raise ValueError("Wave pin conflicts with an explicit TLE layout")
                if not module.verify() or module.get_int_attr("ttg.num-warps") != warps:
                    raise ValueError("ordinary TTGIR suffix rejected selected warp layout")
                if normal_projection_sha is not None and digest(module.str_nodebug()) != normal_projection_sha:
                    raise ValueError("normal TTGIR differs from the frozen selection projection")
                if scored_projection is not None:
                    from .layout_unified_scoring import same_scored_layout

                    if not same_scored_layout(hcu, scored_projection, module):
                        raise ValueError("normal-suffix-changes-scored-ir")
                llir, asm = lower_to_assembly(module, candidate_options, candidate_metadata)
                if read_window_packets is not None and not scalar_window_matches(asm, read_window_packets):
                    raise ValueError("candidate read window differs from the frozen scalar packet contract")
                binary = backend_cls.make_hsaco(asm, candidate_metadata, candidate_options)
                if validated_stages is not None:
                    validated_stages.update(llir=(module, llir), amdgcn=(llir, asm), hsaco=(asm, binary))
                attempt.update(status="backend-compilable", hsaco_sha256=hashlib.sha256(binary).hexdigest())
                report.update(available=True, deployment_action="analytic-layout", selected_num_warps=warps,
                              selected_trial=trial, elapsed_seconds=time.perf_counter()-started)
                metadata.update(candidate_metadata)
                metadata["num_warps"] = warps
                persist()
                return module
            except (ValueError, RuntimeError, HSACOError) as error:
                attempt.update(status="backend-rejected", reason=str(error))
                return None

        if unified:
            from .layout_unified_scoring import same_scored_layout, load_candidate

            def load_default_normal(target_metadata):
                if frozen_normal is not None:
                    normal = frozen_normal(options.num_warps, 0, target_metadata, compiler_default=True)
                    if normal is not None:
                        return normal
                return backend_cls.make_ttgir(parse_module(ttir_file), target_metadata, default_options)

            def attempt_frozen(candidates, policy, *, check_scored, read_window_packets=None):
                nonlocal default_module
                attempted = set()
                checked_baseline_projection = None
                for row in candidates:
                    proof_sha = row.get("candidate_projection_sha256")
                    identity = (row["num_warps"], row["materialized_input_sha256"],
                                row.get("input_sha256") if check_scored else proof_sha)
                    if identity in attempted:
                        continue
                    attempted.add(identity)
                    projection = None
                    if check_scored or proof_sha is not None:
                        try:
                            if proof_sha is not None:
                                baseline_sha = row["baseline_projection_sha256"]
                                if baseline_sha != baseline["input_sha256"]:
                                    raise ValueError("resource proof differs from the frozen default projection")
                                if baseline_sha != checked_baseline_projection:
                                    if default_module is None:
                                        default_module = load_default_normal(default_metadata)
                                    reference = load_candidate(root, baseline, parse_module, scored=True)
                                    if not same_scored_layout(hcu, reference, default_module):
                                        raise ValueError("compiler-default-changes-resource-projection")
                                    checked_baseline_projection = baseline_sha
                            projected_row = row if check_scored else dict(row, input_sha256=proof_sha)
                            projection = load_candidate(root, projected_row, parse_module, scored=True)
                        except (ValueError, RuntimeError) as error:
                            report["backend_attempts"].append(dict(
                                num_warps=row["num_warps"], trial=row["trial"], physical_sha256=identity[1],
                                selection_policy=policy, status="backend-rejected", reason=str(error)))
                            continue
                    result = try_ordinary_winner(
                        row, lambda w, t: load_candidate(root, row, parse_module, scored=False),
                        selection_policy=policy, scored_projection=projection, read_window_packets=read_window_packets)
                    if result is not None:
                        return result
                return None

            def check_read_window_reference(reference, packets):
                reference_options = replace(default_options, num_warps=reference["num_warps"])
                reference_metadata = dict(metadata)
                raw = load_candidate(root, reference, parse_module, scored=False)
                normal = backend_cls.make_ttgir_after_layout_slot(raw, reference_metadata, reference_options)
                if not normal.verify() or not same_scored_layout(hcu, load_projected(reference), normal):
                    raise ValueError("reference normal suffix changes scored IR")
                _, assembly = lower_to_assembly(normal, reference_options, reference_metadata)
                if not scalar_window_matches(assembly, packets):
                    raise ValueError("reference read window differs from the frozen scalar packet contract")

            # The actual compiler default is checked once against the exact
            # baseline used by each model. Candidate failure can only advance
            # within the pre-frozen, independently admitted order.
            baseline = report["unified_baseline"]
            admitted = report["unified_admitted"]
            unavailable = report["unified_decision"]
            if admitted:
                default_module = load_default_normal(default_metadata)
                try:
                    baseline_projection = load_candidate(root, baseline, parse_module, scored=True)
                    if not same_scored_layout(hcu, baseline_projection, default_module):
                        raise ValueError("compiler-default-changes-scored-ir")
                    if reviewed is not None:
                        review = report["cross_w_review"]
                        packet_count = None
                        try:
                            if review["decision"] == "cross-w-buffer-read-window":
                                window_scores = review["buffer_read_window"]["scores"]
                                check_read_window_reference(admitted[0], window_scores[0]["packets_per_wave"])
                                packet_count = next(score["packets_per_wave"] for score in window_scores
                                                    if (score["num_warps"], score["trial"]) ==
                                                       (reviewed["num_warps"], reviewed["trial"]))
                            review["backend_validation"] = "backend-rejected"
                            result = attempt_frozen([reviewed], review["decision"], check_scored=True,
                                                    read_window_packets=packet_count)
                            if result is not None:
                                review["backend_validation"] = "accepted"
                                persist()
                                return result
                        except (ValueError, RuntimeError, HSACOError) as error:
                            review["backend_validation"] = str(error)
                    result = attempt_frozen(admitted, "unified-event-calendar", check_scored=True)
                    if result is not None:
                        return result
                    unavailable = "unified-winners-backend-rejected"
                except (ValueError, RuntimeError) as error:
                    unavailable = str(error)
            resource = report.get("resource_fallback")
            if resource and resource["attempted"]:
                unavailable = resource["decision"]
                if resource["admitted"]:
                    try:
                        default_prefix = parse_module(ttir_file)
                        backend_cls.make_ttgir_layout_prefix(default_prefix, default_options, prepare_addresses=False)
                        default_projection = load_candidate(root, baseline, parse_module, scored=False)
                        if not same_scored_layout(hcu, default_projection, default_prefix):
                            raise ValueError("compiler-default-changes-resource-prefix")
                        result = attempt_frozen(resource["admitted"], resource["policy"], check_scored=False)
                        if result is not None:
                            return result
                        unavailable = "resource-winners-backend-rejected"
                    except (ValueError, RuntimeError) as error:
                        unavailable = str(error)
            if options.layout_analytic_r17_special_prices and baseline is not None:
                from .layout_r17_mechanisms import choose as choose_r17_mechanism

                r17_rows = [{key: item[key] for key in ("num_warps", "trial", "materialized_input_sha256")}
                            for item in report["unified_rows"]]
                by_trial = {(row["num_warps"], row["trial"]): row for row in r17_rows}

                def load_r17(warps, trial):
                    row = by_trial[warps, trial]
                    module = load_candidate(root, row, parse_module, scored=False)
                    if not module.verify() or module.get_int_attr("ttg.num-warps") != warps:
                        raise ValueError("unified R17 fallback received invalid TTGIR")
                    return module, branch_options[warps]

                try:
                    default_prefix = parse_module(ttir_file)
                    backend_cls.make_ttgir_layout_prefix(default_prefix, default_options, prepare_addresses=False)
                    if not same_scored_layout(hcu, load_r17(options.num_warps, 0)[0], default_prefix):
                        raise ValueError("compiler-default-changes-r17-mechanism-prefix")
                    chosen, report["r17_special"] = choose_r17_mechanism(
                        r17_rows, options.num_warps, grid, options.layout_analytic_resource_fallback_profile,
                        options.layout_analytic_r17_special_prices, load_r17)
                    if chosen is not None:
                        result = try_ordinary_winner(chosen, lambda w, t: load_r17(w, t)[0],
                                                     selection_policy=report["r17_special"]["decision"])
                        if result is not None:
                            return result
                        unavailable = "r17-mechanism-winner-backend-rejected"
                except (ValueError, RuntimeError) as error:
                    report["r17_special"] = dict(decision="unavailable", reason=str(error))
            if baseline and options.layout_analytic_resource_fallback_profile:
                from .layout_scoped_estimate import try_frozen_pool

                selected, evidence = try_frozen_pool(
                    baseline, report["unified_rows"], options, grid, hcu,
                    lambda row, scored: load_candidate(root, row, parse_module, scored=scored))
                if evidence is not None:
                    report["scoped_estimate"] = evidence
                if selected is not None:
                    result = try_ordinary_winner(
                        selected, lambda _w, _t: load_candidate(root, selected, parse_module, scored=False),
                        selection_policy="scoped-estimate-default-ten-trips")
                    if result is not None:
                        return result
            scenario_failures = tuple(item.get("failure") or "" for item in
                                      (baseline or {}).get("scenarios", ()))
            if options.layout_analytic_resource_fallback_profile and any(
                    failure.startswith("nonlocal layout conversion") for failure in scenario_failures):
                from .layout_transport_estimate import try_frozen_transport_pool

                selected, report["transport_estimate"] = try_frozen_transport_pool(
                    baseline, report["unified_rows"], options, grid, hcu,
                    lambda row, scored: load_candidate(root, row, parse_module, scored=scored))
                if selected is not None:
                    result = try_ordinary_winner(
                        selected, lambda _w, _t: load_candidate(root, selected, parse_module, scored=False),
                        selection_policy="projected-transport-service")
                    if result is not None:
                        return result
                from .layout_matrix_pressure import choose as choose_matrix_pressure, enabled as matrix_pressure_enabled

                if frozen_normal is not None and matrix_pressure_enabled():
                    def load_pressure_normal(row):
                        warps, trial = row["num_warps"], row["trial"]
                        module = frozen_normal(warps, trial, dict(metadata), compiler_default=trial == 0)
                        if module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != warps:
                            raise ValueError("prevalidated normal TTGIR unavailable for matrix pressure")
                        return module, digest(module.str_nodebug())

                    def load_pressure_ordinary(row):
                        return (load_candidate(root, row, parse_module, scored=False), branch_options[row["num_warps"]])

                    selected, evidence = choose_matrix_pressure(
                        baseline, report["unified_rows"], options, grid, hcu, load_pressure_normal, load_pressure_ordinary)
                    report["matrix_pressure"] = evidence
                    if selected is not None:
                        result = try_ordinary_winner(
                            selected, lambda _w, _t: load_pressure_ordinary(selected)[0], selection_policy=evidence["policy"],
                            normal_projection_sha=evidence["selected"]["normal_sha256"])
                        if result is not None:
                            return result
            if options.layout_analytic_resource_fallback_profile and any(
                    "loop bounds lack a proof" in failure or "data-dependent mask" in failure
                    for failure in scenario_failures):
                from .layout_dynamic_work import try_frozen_pool

                selected, report["dynamic_work"] = try_frozen_pool(
                    baseline, report["unified_rows"], options, grid, hcu,
                    lambda row, scored: load_candidate(root, row, parse_module, scored=scored))
                if selected is not None:
                    result = try_ordinary_winner(
                        selected, lambda _w, _t: load_candidate(root, selected, parse_module, scored=False),
                        selection_policy="projected-dynamic-work")
                    if result is not None:
                        return result
                from .layout_masked_mean import choose as choose_masked_mean, selected_policy as masked_mean_policy

                if frozen_normal is not None and masked_mean_policy():
                    def load_masked_normal(row):
                        warps, trial = row["num_warps"], row["trial"]
                        return frozen_normal(warps, trial, dict(metadata), compiler_default=trial == 0)

                    selected, evidence = choose_masked_mean(
                        report["unified_rows"], report["dynamic_work"], load_masked_normal)
                    report["masked_mean"] = evidence
                    if selected is not None:
                        result = try_ordinary_winner(
                            selected, lambda _w, _t: load_candidate(root, selected, parse_module, scored=False),
                            selection_policy=evidence["policy"], normal_projection_sha=evidence["selected"]["normal_sha256"])
                        if result is not None:
                            return result
            if frozen_normal is not None and baseline and report.get("dynamic_work") and not report["backend_attempts"]:
                from .layout_atomic_exchange import choose as choose_atomic_exchange, selected_policy as atomic_exchange_policy

                if atomic_exchange_policy():
                    def load_atomic_normal(row):
                        warps, trial = row["num_warps"], row["trial"]
                        candidate_metadata = dict(metadata)
                        module = frozen_normal(warps, trial, candidate_metadata, compiler_default=trial == 0)
                        return module, candidate_metadata

                    try:
                        chosen, evidence = choose_atomic_exchange(
                            baseline, report["unified_rows"], report["dynamic_work"], load_atomic_normal)
                        report["atomic_exchange"] = evidence
                        if chosen is not None:
                            normal, candidate_metadata, selected = chosen
                            metadata.update(candidate_metadata)
                            metadata["num_warps"] = selected["num_warps"]
                            report.update(available=True, deployment_action="analytic-layout",
                                          selected_num_warps=selected["num_warps"], selected_trial=selected["trial"],
                                          elapsed_seconds=time.perf_counter()-started)
                            persist()
                            # A single normal module proceeds through the regular
                            # backend stages. No speculative lowering or retry.
                            return normal
                    except (ValueError, RuntimeError, KeyError, IndexError) as error:
                        report["atomic_exchange"] = dict(policy=atomic_exchange_policy(), decision="compiler-default",
                                                         unavailable=str(error))
            if frozen_normal is not None and not report["backend_attempts"]:
                from .layout_loop_operand_span import choose as choose_operand_span, enabled as operand_span_enabled

                if operand_span_enabled():
                    operand_metadata = {}

                    def load_operand_normal(row):
                        warps, trial = row["num_warps"], row["trial"]
                        candidate_metadata = dict(metadata)
                        module = frozen_normal(warps, trial, candidate_metadata, compiler_default=trial == 0)
                        if module is None:
                            raise ValueError("prevalidated normal TTGIR unavailable for operand span")
                        operand_metadata[warps, trial] = candidate_metadata
                        return module

                    selected_module, span_evidence = choose_operand_span(
                        options.num_warps, report.get("wave_generation", {}).get("normal_ttgir_checked"),
                        options, hcu, load_operand_normal)
                    report["loop_operand_span"] = span_evidence
                    if selected_module is not None:
                        arm = span_evidence["selected"]
                        warps, trial = arm["num_warps"], arm["trial"]
                        metadata.update(operand_metadata[warps, trial])
                        metadata["num_warps"] = warps
                        report.update(available=True, deployment_action="analytic-layout", selected_num_warps=warps,
                                      selected_trial=trial, selection_policy=span_evidence["policy"],
                                      elapsed_seconds=time.perf_counter()-started)
                        persist()
                        return selected_module
            if frozen_normal is not None and not report["backend_attempts"]:
                from .layout_grid_predicate import choose as choose_grid_predicate, selected_policy as grid_predicate_policy

                if grid_predicate_policy():
                    def load_grid_normal(warps, trial):
                        candidate_metadata = dict(metadata)
                        module = frozen_normal(warps, trial, candidate_metadata, compiler_default=trial == 0)
                        return module, candidate_metadata

                    try:
                        chosen, evidence = choose_grid_predicate(
                            options.num_warps, report.get("wave_generation", {}).get("normal_ttgir_checked"),
                            options, grid, hcu, load_grid_normal, root)
                        report["grid_predicate_direction"] = evidence
                        if chosen is not None:
                            normal, candidate_metadata = chosen
                            selected = evidence["selected"]
                            metadata.update(candidate_metadata)
                            metadata["num_warps"] = selected["w"]
                            report.update(available=True, deployment_action="analytic-layout",
                                          selected_num_warps=selected["w"], selected_trial=selected["t"],
                                          selection_policy=evidence["policy"],
                                          elapsed_seconds=time.perf_counter()-started)
                            persist()
                            return normal
                    except (ValueError, RuntimeError, KeyError, IndexError) as error:
                        report["grid_predicate_direction"] = dict(
                            policy=grid_predicate_policy(), decision="compiler-default", unavailable=str(error))
            if frozen_normal is not None and not report["backend_attempts"]:
                from .layout_keyed_workload import choose as choose_keyed_workload, selected_policy as keyed_policy

                if keyed_policy():
                    def load_keyed_normal(warps, trial):
                        candidate_metadata = dict(metadata)
                        module = frozen_normal(warps, trial, candidate_metadata, compiler_default=trial == 0)
                        return module, candidate_metadata

                    chosen, evidence = choose_keyed_workload(
                        options.num_warps, report.get("wave_generation", {}).get("normal_ttgir_checked"),
                        options, grid, hcu, load_keyed_normal)
                    report["keyed_workload"] = evidence
                    if chosen is not None:
                        normal, candidate_metadata = chosen
                        selected = evidence["selected"]
                        metadata.update(candidate_metadata)
                        metadata["num_warps"] = selected["w"]
                        report.update(available=True, deployment_action="analytic-layout",
                                      selected_num_warps=selected["w"], selected_trial=selected["t"],
                                      selection_policy=evidence["policy"],
                                      elapsed_seconds=time.perf_counter()-started)
                        persist()
                        return normal
            if frozen_normal is not None and not report["backend_attempts"]:
                from .layout_wave_policy import policy_setting

                binding = options.layout_execution_context
                estimators = []
                if policy_setting("FLAGTREE_WAVE_GROUPED_READ_PRICE") == "1":
                    from . import layout_grouped_read_price as grouped_read
                    if grouped_read.accepts_context(binding):
                        estimators.append(("grouped_read_price", grouped_read.choose_grouped_read_price, (binding,), {}))
                if policy_setting("FLAGTREE_WAVE_DUAL_RECURRENCE_PRICE") == "1":
                    from . import layout_dual_recurrence_price as recurrence
                    if recurrence.accepts_context(binding, options):
                        estimators.append(("dual_recurrence_price", recurrence.choose_dual_recurrence_price,
                                           (options, grid, hcu, options.layout_analytic_profile), {"stage": STAGE}))

                if policy_setting("FLAGTREE_WAVE_DUAL_PAGED_PRICE") == "1":
                    from . import layout_dual_paged_price as dual_paged
                    if dual_paged.accepts_context(binding, options):
                        estimators.append(("dual_paged_price", dual_paged.choose_dual_paged_price,
                                           (binding,), {"native": hcu, "stage": STAGE, "options": options,
                                                        "layout_storage_context": options.layout_storage_context}))

                if policy_setting("FLAGTREE_WAVE_LINKED_MATRIX_PRICE") == "1":
                    from . import layout_linked_matrix_price as linked_matrix
                    if linked_matrix.eligible_context(binding) is not None:
                        estimators.append(("linked_matrix_price", linked_matrix.choose_linked_matrix_price,
                                           (binding, hcu), {}))

                if estimators:
                    checked = report.get("wave_generation", {}).get("normal_ttgir_checked", {})
                    frozen = {}
                    for width, points in checked.items():
                        for point in points:
                            trial = point.get("trial")
                            if trial is None:
                                continue
                            w = int(width)
                            candidate_metadata = dict(metadata)
                            module = frozen_normal(w, trial, candidate_metadata, compiler_default=trial == 0)
                            if module is not None:
                                frozen[w, trial] = module, candidate_metadata
                    modules = [(key, item[0]) for key, item in frozen.items()]
                    for name, estimate, args, kwargs in estimators:
                        winner, evidence = estimate(modules, (options.num_warps, 0), *args, **kwargs)
                        report[name] = evidence
                        if winner is not None:
                            normal, candidate_metadata = frozen[winner]
                            metadata.update(candidate_metadata)
                            metadata["num_warps"] = winner[0]
                            report.update(available=True, deployment_action="analytic-layout",
                                          selected_num_warps=winner[0], selected_trial=winner[1],
                                          selection_policy=evidence["model"]["policy"],
                                          elapsed_seconds=time.perf_counter()-started)
                            persist()
                            return normal
            report.update(deployment_action="compiler-default", deployed_num_warps=options.num_warps,
                          fallback_reason=unavailable, elapsed_seconds=time.perf_counter()-started)
            persist()
            if default_module is not None:
                metadata.update(default_metadata)
                return default_module
            normal = (frozen_normal(options.num_warps, 0, metadata, compiler_default=True)
                      if frozen_normal is not None else None)
            return normal if normal is not None else backend_cls.make_ttgir(source, metadata, default_options)

        def choose_collective(rows, load, pool, expand_seeds=None):
            from .layout_collective_fallback import POLICY, choose
            if not hasattr(hcu, "early_collective_supply_facts"):
                report["collective_selection"] = dict(policy=POLICY, reason="native collective binding unavailable")
                return None
            selected, evidence = choose(rows, options.num_warps, grid, fallback, load,
                                        existing_work=sector_work, expand_seeds=expand_seeds)
            report["collective_selection"] = dict(evidence, pool=pool, additional_beam_calls=0)
            return selected

        def choose_mmac(rows, load, pool, expand_seeds=None):
            from .layout_mmac_fallback import POLICY, choose
            if not hasattr(hcu, "projected_mmac_replica_facts"):
                report["mmac_selection"] = dict(policy=POLICY, reason="native MMAC binding unavailable")
                return None, POLICY
            selected, evidence = choose(rows, options.num_warps, grid, fallback, load,
                                        existing_work=sector_work, expand_seeds=expand_seeds,
                                        issue_supply=mmac_issue_supply)
            report["mmac_selection"] = dict(evidence, pool=pool, additional_beam_calls=0)
            if selected is not None or not loop_exchange or evidence.get("previous_mmac_choice"):
                return selected, POLICY
            from .layout_collective_fallback import choose as choose_exchange
            from .layout_loop_exchange import POLICY as exchange_policy
            selected, evidence = choose_exchange(rows, options.num_warps, grid, fallback, load,
                                                 existing_work=sector_work, expand_seeds=expand_seeds,
                                                 loop_exchange=True)
            report["loop_exchange_selection"] = dict(evidence, pool=pool, additional_beam_calls=0)
            return selected, exchange_policy

        def try_wave_pair(rows, load, pool, expand_seeds=None):
            from .layout_wave_pair import POLICY, choose_projected

            if not wave_pair or report["backend_attempts"] or report.get("mmac_selection", {}).get("previous_mmac_choice"):
                return None
            if expand_seeds is not None:
                hardware = json.loads(fallback)
                if (options.num_warps == hardware["compute_partitioning"]["count"] and
                        math.prod(grid) <= hardware["hardware_profile"]["resources"]["compute_units"]["value"]):
                    rows = rows + expand_seeds()
            selected, evidence = choose_projected(rows, options.num_warps, grid, fallback, load)
            report["wave_pair_selection"] = dict(evidence, pool=pool)
            if selected is not None:
                return try_ordinary_winner(selected, lambda w,t: load(w,t)[0], selection_policy=POLICY)
            return None

        if supply_policy:
            selected = supply_picks["projected-sector" if sector_route else options.layout_analytic_deployment]
            failure = "no-qualified-supply-advantage"
            def load_ordinary(warps, trial):
                return parse_module(root / f"warps-{warps}" / f"candidate-{trial}.ttgir")

            if selected is not None:
                module = try_ordinary_winner(selected, load_ordinary)
                if module is not None:
                    return module
                failure = "frozen-wave-supply-layout-rejected"
            elif collective_fallback:
                def load_for_projection(warps, trial):
                    return load_ordinary(warps, trial), branch_options[warps]

                selected = choose_collective(structural, load_for_projection, "existing-ordinary-beam")
                if selected is not None:
                    module = try_ordinary_winner(selected, load_ordinary, selection_policy="projected-collective-service-v1")
                    if module is not None:
                        return module
                    failure = "frozen-collective-layout-rejected"
                elif mmac_fallback:
                    selected, selection_policy = choose_mmac(structural, load_for_projection, "existing-ordinary-beam")
                    if selected is not None:
                        module = try_ordinary_winner(selected, load_ordinary,
                                                     selection_policy=selection_policy)
                        if module is not None:
                            return module
                        failure = f"{selection_policy}-layout-rejected" if loop_exchange else "frozen-mmac-layout-rejected"
                    elif report["mmac_selection"].get("issue_supply"):
                        failure = "projected-mmac-issue-supply-reduced"
                if wave_pair and selected is None:
                    module = try_wave_pair(structural, load_for_projection, "existing-ordinary-beam")
                    if module is not None:
                        return module
            report.update(deployment_action="compiler-default", deployed_num_warps=options.num_warps,
                          fallback_reason=failure, elapsed_seconds=time.perf_counter()-started)
            persist()
            return backend_cls.make_ttgir(source, metadata, default_options)

        guarded = options.layout_analytic_deployment == 'guarded'
        candidates = list(enumerate(ranked))
        unavailable = 'no-analytic-score'
        if guarded and ranked:
            # Resource-calendar scores exclude launch overhead. Evaluate the
            # practical speedup threshold on the predicted full launch time.
            launch_floor = (BW1000_LAUNCH_FLOOR_NS if options.arch == 'gfx936' and
                            (options.layout_analytic_buffer_composition or
                             options.layout_analytic_buffer_read_window) else 0.)
            baseline = next((row for row in ranked if
                             row['num_warps'] == options.num_warps and row['trial'] == 0), None)
            guard = dict(policy='normal-suffix-equivalence-v3', threshold=DEFAULT_ADVANTAGE_RATIO,
                         launch_floor_ns=launch_floor, baseline=baseline, checked=False,
                         comparable=False, cases=[])
            composition = (options.layout_analytic_buffer_composition and baseline is not None and
                           baseline.get('deployment_ineligible_reason') == BUFFER_COMPOSITION_LIMIT)
            read_window = (options.layout_analytic_buffer_read_window and baseline is not None and
                           read_window_is_eligible(baseline))
            masked_vmem = bool(options.layout_analytic_masked_vmem and baseline and
                               baseline.get('masked_vmem_read_write_scope'))
            if masked_vmem:
                guard['masked_vmem_read_write_experiment'] = {'advantage': COMPOSITION_ADVANTAGE}
            compact = False
            if (options.layout_analytic_compact_mask and baseline and
                    baseline.get('deployment_ineligible_reason') == BUFFER_COMPACT_MASK_LIMIT):
                native_seed = next(trial['score'] for branch in report['branches']
                                   if branch['num_warps'] == options.num_warps
                                   for trial in branch['report']['trials'] if trial['trial'] == 0)
                compact = compact_baseline_is_eligible(native_seed)
                guard['compact_mask_scenarios'] = dict(baseline_contract=compact)
                if compact:
                    launch_floor = BW1000_LAUNCH_FLOOR_NS
                    guard['launch_floor_ns'] = launch_floor
            if read_window:
                guard['buffer_read_window_experiment'] = dict(
                    launch_floor_ns=launch_floor, advantage=1 / DEFAULT_ADVANTAGE_RATIO,
                    reference='optimistic-default / pessimistic-candidate',
                    assembly_checked_after_ranking=True)
            if composition:
                guard['buffer_composition_experiment'] = dict(
                    launch_floor_ns=BW1000_LAUNCH_FLOOR_NS, advantage=COMPOSITION_ADVANTAGE,
                    reference='optimistic-default / pessimistic-candidate')
            report['default_comparison'] = guard
            if not baseline or baseline['predicted_ns'] <= 0:
                candidates = []
                unavailable = 'unscored-compiler-seed'
            elif (reason := baseline.get('deployment_ineligible_reason')) and not (composition or read_window or compact or masked_vmem):
                candidates = []
                unavailable = reason
            else:
                default_time = baseline['predicted_ns'] + launch_floor
                advantages = [(rank, row) for rank, row in candidates
                              if (row['predicted_ns'] + launch_floor) / default_time < DEFAULT_ADVANTAGE_RATIO]
                candidates = [(rank, row) for rank, row in advantages if
                              (read_window_is_eligible(row) if read_window else
                               bool(row.get('masked_vmem_read_write_scope')) if masked_vmem else
                               not row.get('deployment_ineligible_reason'))]
                unavailable = ('no-deployment-qualified-advantage-over-seed' if advantages and not candidates
                               else 'no-predicted-advantage-over-seed')

        if guarded and candidates:
            # Check the actual normal default after the early ranking freezes.
            # A scored seed is comparable only while its priced IR survives.
            persist()
            default_source = ir.parse_mlir_module(str(ttir_file), source.context)
            default_source.context = source.context
            default_module = backend_cls.make_ttgir(default_source, default_metadata, default_options)
            default_ir = default_module.str_nodebug()
            guard.update(checked=True, seed_ir_sha256=baseline['input_sha256'],
                         default_ir_sha256=digest(default_ir))
            try:
                seed_module = parse_trial(baseline)
                guard['comparable'] = (seed_module.str_nodebug() == default_ir or
                                       hcu.same_scored_layout(seed_module, default_module))
            except (ValueError, RuntimeError) as error:
                guard['seed_replay_failure'] = str(error)
            if not guard['comparable']:
                candidates = []
                unavailable = 'compiler-default-changes-scored-ir'
            else:
                comparisons = options.layout_analytic_comparison_profiles
                if options.layout_analytic_buffer_read_window and not compact:
                    comparisons = (comparisons[:READ_WINDOW_SCENARIOS] if read_window
                                   else comparisons[READ_WINDOW_SCENARIOS:])
                if options.layout_analytic_buffer_composition and not (composition or read_window or compact):
                    comparisons = comparisons[:-1]
                alternate_profiles = [(p, model_version_for(p), digest(p)) for p in comparisons]
                baseline_scores = compare_trial(baseline, seed_module, alternate_profiles,
                                                default_composition=composition, read_window=read_window,
                                                compact_baseline=compact, masked_vmem=masked_vmem)
                guard.update(profiles=[profile_sha, *(sha for _, _, sha in alternate_profiles)],
                             baseline_scores_ns=[baseline['predicted_ns'], *baseline_scores])
                compact_scores = []
                if compact and all(score is not None and score > 0 for score in baseline_scores):
                    profiles = [(payload, model_version_for(payload), digest(payload))
                                for measured in (options.layout_analytic_profile, *comparisons)
                                for payload in compact_completion_scenarios(measured)]
                    compact_scores = compare_trial(baseline, seed_module, profiles, compact_baseline=True)
                    guard['compact_mask_scenarios'].update(
                        profiles=[sha for _, _, sha in profiles], baseline_scores_ns=compact_scores)
                if any(score is None or score <= 0 for score in [*baseline_scores, *compact_scores]):
                    candidates = []
                    unavailable = 'unscored-compiler-seed-in-comparison-profile'
                else:
                    unavailable = 'no-eligible-advantage-over-compiler'
        persist()
        # Supplementary early scores and the backend only filter eligibility.
        # The primary order remains frozen.
        for rank,row in candidates:
            warps=row['num_warps'];opts=branch_options[warps]
            attempt=dict(rank=rank,num_warps=warps,trial=row['trial'],status='compiling')
            try:
                module = parse_trial(row)
                candidate_metadata=dict(branch_metadata[warps])
                if guarded:
                    alternate_scores = compare_trial(row, module, alternate_profiles, read_window=read_window,
                                                     masked_vmem=masked_vmem)
                    ratios = [(row['predicted_ns'] + launch_floor) / default_time]
                    ratios.extend((score + launch_floor) / (reference + launch_floor) if score is not None else None
                                  for score, reference in zip(alternate_scores, baseline_scores, strict=True))
                    check = dict(rank=rank, ratios=ratios)
                    guard['cases'].append(check)
                    if any(ratio is None or ratio >= DEFAULT_ADVANTAGE_RATIO for ratio in ratios):
                        check['status'] = 'no-common-predicted-advantage'
                        continue
                    alternate_projection = None
                    if compact:
                        alternate_projection = parse_trial(row, post_motion=True)
                        projection_ir = alternate_projection.str_nodebug()
                        moved_scores = []
                        if projection_ir != module.str_nodebug():
                            base_profile = (options.layout_analytic_profile, model_version, profile_sha)
                            moved_scores = compare_trial(
                                row, alternate_projection, [base_profile, *alternate_profiles],
                                post_motion=True)
                            check.update(early_post_motion_sha256=digest(projection_ir),
                                         early_post_motion_scores_ns=moved_scores)
                            if any(score is None or score <= 0 for score in moved_scores):
                                check['status'] = 'unscored-early-post-motion-projection'
                                continue
                        advantage = composition_advantage(
                            [baseline['predicted_ns'], *baseline_scores, *compact_scores],
                            [row['predicted_ns'], *alternate_scores, *moved_scores])
                        check['compact_scenario_advantage'] = advantage
                        if advantage <= 1 / DEFAULT_ADVANTAGE_RATIO:
                            check['status'] = 'insufficient-compact-mask-scenario-advantage'
                            continue
                    if composition:
                        advantage = composition_advantage([baseline['predicted_ns'], *baseline_scores],
                                                          [row['predicted_ns'], *alternate_scores])
                        check['composition_advantage'] = advantage
                        if advantage < COMPOSITION_ADVANTAGE:
                            check['status'] = 'insufficient-buffer-composition-advantage'
                            continue
                    if masked_vmem:
                        advantage = min(baseline['predicted_ns'], *baseline_scores) / max(row['predicted_ns'], *alternate_scores)
                        check['masked_vmem_advantage'] = advantage
                        if advantage < COMPOSITION_ADVANTAGE:
                            check['status'] = 'insufficient-masked-vmem-advantage'
                            continue
                    if read_window:
                        advantage = composition_advantage([baseline['predicted_ns'], *baseline_scores],
                                                          [row['predicted_ns'], *alternate_scores])
                        check['read_window_advantage'] = advantage
                        if advantage <= 1 / DEFAULT_ADVANTAGE_RATIO:
                            check['status'] = 'insufficient-buffer-read-window-advantage'
                            continue
                    opts = replace(default_options, num_warps=warps)
                    candidate_ir = module.str_nodebug()
                    if row.get('materialized_input_sha256'):
                        module = parse_trial(row, materialized=True)
                module=backend_cls.make_ttgir_after_layout_slot(module,candidate_metadata,opts)
                if not module.verify() or module.get_int_attr('ttg.num-warps')!=warps:
                    raise ValueError('selected early IR/warp failed verification')
                if guarded:
                    normal_ir = module.str_nodebug()
                    check.update(early_ir_sha256=digest(candidate_ir), normal_ir_sha256=digest(normal_ir))
                    if candidate_ir != normal_ir and not hcu.same_scored_layout(parse_trial(row), module):
                        if alternate_projection is None or not hcu.same_scored_layout(alternate_projection, module):
                            check['status'] = 'normal-suffix-changes-scored-ir'
                            continue
                        check['matched_early_projection'] = 'post-buffer-motion'
                    check['status'] = 'eligible'
                if guarded and read_window and default_validation is None:
                    default_validation = lower_to_assembly(default_module, default_options, default_metadata)
                    window = guard['buffer_read_window_experiment']
                    window['default_packet_count_verified'] = scalar_window_matches(
                        default_validation[1], baseline['buffer_read_window']['packets_per_wave'])
                    if not window['default_packet_count_verified']:
                        check['status'] = 'default-buffer-read-window-changed'
                        unavailable = check['status']
                        break
                report['backend_attempts'].append(attempt)
                llir, asm = lower_to_assembly(module, opts, candidate_metadata)
                if guarded and masked_vmem:
                    if default_validation is None:
                        default_validation = lower_to_assembly(default_module, default_options, default_metadata)
                    if not masked_vmem_suffix_matches(default_validation[1], baseline['masked_vmem_read_write_scope']):
                        check['status'] = 'default-masked-vmem-suffix-changed'
                        break
                    if not masked_vmem_suffix_matches(asm, row['masked_vmem_read_write_scope']):
                        check['status'] = 'candidate-masked-vmem-suffix-changed'
                        attempt['status'] = check['status']
                        continue
                if guarded and read_window:
                    check['candidate_packet_count_verified'] = scalar_window_matches(
                        asm, row['buffer_read_window']['packets_per_wave'])
                    if not check['candidate_packet_count_verified']:
                        check['status'] = 'candidate-buffer-read-window-changed'
                        attempt['status'] = check['status']
                        continue
                binary=backend_cls.make_hsaco(asm,candidate_metadata,opts)
                attempt.update(status='backend-compilable',hsaco_sha256=hashlib.sha256(binary).hexdigest())
                if validated_stages is not None:
                    validated_stages.update(llir=(module,llir), amdgcn=(llir,asm), hsaco=(asm,binary))
                report.update(available=True,selected_num_warps=warps,selected_trial=row['trial'],
                    selected_cost_ns=row['predicted_ns'],selected_rank=rank,
                    deployment_action='analytic-layout',
                    elapsed_seconds=time.perf_counter()-started,
                    normal_pipeline_repeats_frozen_winner_lowering=validated_stages is None)
                metadata.update(candidate_metadata);metadata['num_warps']=warps;persist()
                return module
            except (ValueError,RuntimeError,HSACOError) as error:
                if attempt not in report['backend_attempts']:
                    report['backend_attempts'].append(attempt)
                attempt.update(status='backend-rejected',reason=str(error));persist()
        reason = unavailable if guarded else ('all-ranked-candidates-rejected' if ranked else 'no-analytic-score')
        if guarded and report['backend_attempts']:
            reason = 'all-comparable-candidates-rejected'
        elif collective_fallback and guarded:
            from .layout_collective_fallback import ordinary_seed_pool
            untouched = options.num_warps
            rows, seed_paths = ordinary_seed_pool(ttir_file, (untouched,), default_options, backend_cls, parse_module)

            expanded_seeds = None

            def expand_collective_seeds():
                nonlocal expanded_seeds
                if expanded_seeds is None:
                    expanded_seeds, paths = ordinary_seed_pool(ttir_file, (w for w in choices if w != untouched),
                                                               default_options, backend_cls, parse_module)
                    seed_paths.update(paths)
                return expanded_seeds

            def load_collective_seed(warps, trial):
                path, option = seed_paths[warps]
                return parse_module(path), option

            selected = choose_collective(rows, load_collective_seed, "ordinary-warp-seeds", expand_collective_seeds)
            if selected is not None:
                module = try_ordinary_winner(selected, lambda w, t: load_collective_seed(w, t)[0], selection_policy="projected-collective-service-v1")
                if module is not None:
                    return module
                reason = 'frozen-collective-layout-rejected'
            elif mmac_fallback:
                selected, selection_policy = choose_mmac(rows, load_collective_seed, "ordinary-warp-seeds", expand_collective_seeds)
                if selected is not None:
                    module = try_ordinary_winner(selected, lambda w, t: load_collective_seed(w, t)[0],
                                                 selection_policy=selection_policy)
                    if module is not None:
                        return module
                    reason = f"{selection_policy}-layout-rejected" if loop_exchange else "frozen-mmac-layout-rejected"
                elif report["mmac_selection"].get("issue_supply"):
                    reason = 'projected-mmac-issue-supply-reduced'
            if wave_pair and selected is None:
                module = try_wave_pair(rows, load_collective_seed, "ordinary-warp-seeds", expand_collective_seeds)
                if module is not None:
                    return module
        report.update(deployment_action='compiler-default', fallback_reason=reason,
                      elapsed_seconds=time.perf_counter()-started,
                      deployed_num_warps=options.num_warps)
        # Each proposal used a fresh module. The original TTIR can therefore
        # enter the ordinary suffix with its original launch options.
        if default_module is not None:
            metadata.update(default_metadata)
        if validated_stages is not None and default_validation is not None:
            llir, asm = default_validation
            validated_stages.update(llir=(default_module, llir), amdgcn=(llir, asm))
        persist()
        return default_module if default_module is not None else backend_cls.make_ttgir(source, metadata, default_options)

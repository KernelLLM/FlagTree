"""Validate analytic profiles and bind the legacy and unified price options."""

from functools import lru_cache
import json
import os
from pathlib import Path

from .width_domain import canonical_num_warps, divide_budget
from ..core.profiles import bundled_layout_price, is_preset_payload, unified_profile_set


SERVICE_PROFILE_MAX_BYTES = 8 * 1024 * 1024
READ_WINDOW_SCENARIOS = 3
READ_WINDOW_FIELDS = {(False, 'batch-drain'), (False, 'uniform-progress'),
                      (True, 'batch-drain'), (True, 'uniform-progress')}


# Per projection and profile. A truncated diagnostic never limits production scoring.
PRICE_BINDING_BUDGET = 8192


def price_inventory_mode():
    """Only legacy 1 forces eager scoring. Local adds template bindings to shadow."""
    mode = os.environ.get("FLAGTREE_EARLY_ANALYTIC_COLLECT_PRICE_KEYS")
    return mode if mode in ("1", "shadow", "local") else None


@lru_cache(maxsize=2)
def validate_comparison_payloads(profiles):
    for payload in profiles:
        if not is_preset_payload(payload) and not isinstance(json.loads(payload), dict):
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


@lru_cache(maxsize=2)
def validate_compact_profiles(profiles):
    if len(profiles) != 7 or len(set(profiles)) != 7:
        raise ValueError('compact mask comparison requires seven distinct resident profiles')
    for payload in profiles:
        profile = json.loads(payload)
        buffer = profile.get('buffer_concurrency') if isinstance(profile, dict) else None
        if not isinstance(buffer, dict) or not buffer.get('compact_cases'):
            raise ValueError('compact mask comparison requires compact buffer endpoints in each profile')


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


@lru_cache(maxsize=8)
def validate_resource_fallback_profile(payload):
    if not isinstance(payload, str) or not 0 < len(payload.encode()) <= SERVICE_PROFILE_MAX_BYTES:
        raise ValueError("invalid structural resource fallback profile payload")
    profile = json.loads(payload)
    if (not isinstance(profile, dict) or profile.get("structural_service_demand") != "rank-only-v1"
            or profile.get("structural_wave_exposure") != "bw1000-issue-dependency-v1"):
        raise ValueError("resource fallback requires the R17 BW1000 service-demand profile")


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
        from ..policy.sector_search import validate_prices

        validate_prices(special)
    window_review = options.get("layout_analytic_read_window_review_profiles")
    if window_review is None:
        paths = os.environ.get("FLAGTREE_EARLY_ANALYTIC_READ_WINDOW_REVIEW_PROFILES") if deployment == "unified" else ""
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
        from ..models.matrix.mmac_issue_supply import ISSUE_SUPPLY_DEPTH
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
        from ..models.matrix.mmac_issue_supply import ISSUE_SUPPLY_DEPTH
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

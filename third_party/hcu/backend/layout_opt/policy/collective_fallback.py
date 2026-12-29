"""Optional projected-TTGIR fallback for censored collective and LDS service."""

from dataclasses import replace
from hashlib import sha256
import json
import math

from ..core.cost import MINIMUM_SPEEDUP, has_aggregate_execution


PRIMARY = "service_demand_ns"
REPEATED = "eight_trip_demand_ns"
WORK = ("compute_service_ns_cu", "vmem_wave_packets", "global_payload_bytes",
        "lds_bytes", "shuffle_bytes", "barriers")
POLICY = "projected-collective-service-v2"


def at_most(a, b):
    return a <= b or math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10)


def collective_kinds(facts):
    return {site["operation"] for site in facts["collective_sites"] if "axis" in site}


def retained_shared(facts, *, observable=False):
    return sum(1 for site in facts["conversion_sites"] if site["route"] == "shared-transfer"
               and (not observable or (site["dependency"]["value_flow_closed"]
                                       and site["dependency"]["observable_consumers"])))


def resident_register_ctas(config, pressure, warps):
    if not pressure or not pressure["pressure_available"]:
        return None
    words = pressure["unpacked_words_per_thread"] * config["wave_size"]
    granule = config["register_allocation_words_per_wave"]
    per_wave = max(1, math.ceil(words / granule)) * granule
    return min(config["max_ctas_per_cu"], config["max_waves_per_cu"] // warps,
               config["register_words_per_cu"] // (per_wave * warps))


def uses_estimated_trips(work):
    return work.get("assumptions", {}).get("unresolved-loop-trips-ten", 0) > 0


def preflight(work, facts):
    if not has_aggregate_execution(work) or not collective_kinds(facts):
        return ()
    floor = work["wave_exposure"].get("cta_turnover_ns", 0)
    signals = []
    if floor and any(math.isclose(work[key], floor, rel_tol=1e-10, abs_tol=1e-10)
                     for key in (PRIMARY, REPEATED)):
        signals.append("floor-collective")
    if uses_estimated_trips(work):
        signals.append("estimated-loop-collective")
    if retained_shared(facts, observable=True):
        signals.append("observable-shared-conversion")
    return tuple(signals)


def compare(row, default, resources):
    base, challenger = default["work"], row["work"]
    if not all(map(has_aggregate_execution, (base, challenger))):
        return dict(predicted=None, base_nonworse=False, floor_collective=False,
                    observable_shared_conversion=False, possible_without_pressure=False,
                    reason="one structural score unavailable")
    if base["execution_context_sha256"] != challenger["execution_context_sha256"]:
        raise ValueError("candidate and compiler seed must use the same grid and arguments")
    predicted = [base[key] / challenger[key] for key in (PRIMARY, REPEATED)]
    nominal_work = [(base[stage], challenger[stage]) for stage in ("per_cta", "eight_trip_per_cta")]
    baseline_exposure = base["wave_exposure"]
    exposure = challenger["wave_exposure"]
    initial_pressure, pressure = default.get("pressure"), row.get("pressure")
    native_capacity = resident_register_ctas(resources, initial_pressure, default["warps"])
    proposed_capacity = resident_register_ctas(resources, pressure, row["warps"])
    grid_rounds = math.ceil(math.prod(row["grid"]) / resources["compute_units"])
    preserves_register_capacity = (proposed_capacity is not None and native_capacity is not None
                                   and min(proposed_capacity, grid_rounds) >= min(native_capacity, grid_rounds) > 0)
    bounded_packed_words = bool(preserves_register_capacity and all(
        pressure[key] * row["warps"] <= initial_pressure[key] * default["warps"]
        for key in ("packed_words_per_thread", "unpacked_words_per_thread")))
    resident_waves = None
    if preserves_register_capacity:
        resident_waves = (
            min(native_capacity, grid_rounds) * default["warps"],
            min(proposed_capacity, grid_rounds) * row["warps"],
        )
    nonworse = all(at_most(challenger[key], base[key]) for key in (PRIMARY, REPEATED))
    floor = baseline_exposure.get("cta_turnover_ns", 0)
    censored = [key for key in (PRIMARY, REPEATED) if floor and exposure.get("cta_turnover_ns") == floor
                and all(math.isclose(demand[key], floor, rel_tol=1e-10, abs_tol=1e-10)
                        for demand in (base, challenger))]
    common_turnover_cap = bool(censored) and nonworse
    no_more_work = all(at_most(after[key], before[key])
                       for before, after in nominal_work for key in WORK)
    less_collective_work = all(any(after[key] < before[key] for key in ("lds_bytes", "shuffle_bytes", "barriers"))
                               for before, after in nominal_work)
    preserves_collective_kind = bool(collective_kinds(default["facts"]) & collective_kinds(row["facts"]))
    collective_present = bool(default["facts"]["collective_sites"])
    latency_nonincrease = at_most(exposure["dependency_window_ns"], baseline_exposure["dependency_window_ns"])
    floor_qualified = (common_turnover_cap and no_more_work and less_collective_work and collective_present
                       and latency_nonincrease)
    observable = retained_shared(default["facts"], observable=True)
    # Above the turnover floor, collective work may dominate only when a
    # separate shared conversion does not also determine the wave mapping.
    # Such conversions must pass the transport rule's width constraint.
    repeated_qualified = (
        not observable and uses_estimated_trips(base) and uses_estimated_trips(challenger)
        and min(predicted) >= MINIMUM_SPEEDUP
        and no_more_work and less_collective_work and preserves_collective_kind
        and latency_nonincrease
    )
    remaining = retained_shared(row["facts"])
    remaining_default = retained_shared(default["facts"])
    shared_decrease = all(after["lds_bytes"] < before["lds_bytes"] and at_most(after["barriers"], before["barriers"])
                          for before, after in nominal_work)
    transfer_qualified = (nonworse and latency_nonincrease and shared_decrease
                          and row["warps"] >= default["warps"] and remaining < remaining_default
                          and observable > remaining)
    return dict(predicted=predicted, base_nonworse=nonworse, same_turnover_floor=common_turnover_cap,
                floor_collective=floor_qualified and bounded_packed_words,
                observable_shared_conversion=transfer_qualified and preserves_collective_kind and bounded_packed_words,
                repeated_collective=bool(repeated_qualified and bounded_packed_words
                                         and resident_waves and resident_waves[1] >= resident_waves[0]),
                resident_waves=resident_waves,
                possible_without_pressure=(floor_qualified or repeated_qualified
                                           or (transfer_qualified and preserves_collective_kind)),
                initial_floor_collective=floor_qualified and len(censored) == 2 and bounded_packed_words,
                initial_shared_conversion=transfer_qualified and bounded_packed_words,
                less_collective_work=less_collective_work, dominance_all_known_services=no_more_work,
                latency_nonincrease=latency_nonincrease, shared_decrease=shared_decrease,
                common_turnover_censored_scenarios=censored, preserves_collective_kind=preserves_collective_kind,
                register_capacity_ctas=[native_capacity, proposed_capacity], capacity_demand_ctas=grid_rounds,
                nonincreasing_total_live_words=bounded_packed_words,
                retained_shared_conversions=[remaining_default, remaining], observable_default_conversions=observable)


def priority(row, evidence):
    if not evidence["predicted"]:
        return None
    margin = min(evidence["predicted"])
    if evidence["floor_collective"] or evidence.get("repeated_collective"):
        return -margin, row["work"]["wave_exposure"]["base_service_demand_ns"]
    if evidence["observable_shared_conversion"]:
        return -margin, row["work"][PRIMARY]
    return None


def hardware_resources(profile):
    hardware = json.loads(profile)["hardware_profile"]
    resources = {key: value["value"] if isinstance(value, dict) else value
                 for key, value in hardware["resources"].items()}
    resources["wave_size"] = hardware["wave_size"]
    return resources


def choose(rows, initial, grid, profile, load, existing_work=None, expand_seeds=None, loop_exchange=False,
           *, reference_trial=0, collect_admission=False, missing_normal_transport=False,
           minimum_speedup=MINIMUM_SPEEDUP):
    """Choose at most one frozen original candidate after the previous policy declines."""
    from triton._C.libtriton import hcu
    from .sector_search import bind_normal_fact, prepare_physical

    if collect_admission:
        from ..core.cost import WaveCost, compare_costs
        from ..core.evidence import comparison_evidence

    resources = hardware_resources(profile)
    if loop_exchange:
        from ..models.exchange import loop_exchange as exchange
        resources["issue_partitions"] = json.loads(profile)["compute_partitioning"]["count"]
    evidence = dict(policy=exchange.POLICY if loop_exchange else POLICY, preflight_signals=[], candidate_count=len(rows),
                    scored_projections=0, live_footprints=0, qualifying=0,
                    backend_lowering_during_selection=0)
    if missing_normal_transport:
        evidence["comparison_basis"] = "missing-normal-transport"
    seed = next((r for r in rows if (r["num_warps"], r["trial"]) == (initial, reference_trial)), None)
    if seed is None:
        return None, dict(evidence, reason="compiler seed unavailable")
    cache = {}

    def inspect(row):
        warps, trial = row["num_warps"], row["trial"]
        module, options = load(warps, trial)
        normal = "physical_input_sha256" in row
        physical = prepare_physical(module, options, row, check_early=True)
        if physical not in cache:
            facts = json.loads(hcu.early_collective_supply_facts(module))
            saved = existing_work.get((warps, trial)) if existing_work else None
            work = (saved[1] if saved and saved[0] == physical else json.loads(hcu.projected_structural_service(
                module, options.layout_execution_context, profile, grid)))
            record = dict(work=work, facts=facts)
            if loop_exchange:
                has_reduce = "tt.reduce" in collective_kinds(facts)
                record["plan"] = (json.loads(hcu.analyze_current_layout_collective_facts(
                    module, options.layout_execution_context)) if has_reduce else {})
            if normal:
                bind_normal_fact(module, physical, facts)
                bind_normal_fact(module, physical, work, context=options.layout_execution_context, profile=profile)
                if loop_exchange:
                    bind_normal_fact(module, physical, record["plan"])
                if not work.get("available"):
                    raise ValueError(work.get("failure") or "missing Normal collective structural work")
            cache[physical] = record
            evidence["scored_projections"] += 1
        return module, physical, dict(cache[physical], warps=warps, grid=grid)

    def pressure(module, physical):
        found = cache[physical].get("pressure")
        if found is None:
            found = json.loads(hcu.early_wave_supply_resources(module))
            if found.get("input_sha256") != physical or sha256(module.str_nodebug().encode()).hexdigest() != physical:
                raise ValueError("read-only live-footprint replay changed the projected TTGIR")
            cache[physical]["pressure"] = found
            evidence["live_footprints"] += 1
        return found

    try:
        compiler_module, compiler_physical, default = inspect(seed)
        if loop_exchange:
            signals = ("repeated-cross-wave-reduction",) if exchange.repeated_cross_wave(default["plan"]) else ()
        else:
            signals = preflight(default["work"], default["facts"])
        evidence["preflight_signals"] = list(signals)
        if not signals:
            return None, dict(evidence, reason="no compiler-seed collective or observable transport signal")
    except (ValueError, RuntimeError, KeyError) as error:
        return None, dict(evidence, reason=str(error))

    if expand_seeds is not None:
        rows = rows + expand_seeds()
        evidence["candidate_count"] = len(rows)
    picks = []
    if collect_admission:
        evidence.update(admission=[], comparisons=[])
    for row in rows:
        if row["materialized_input_sha256"] == seed["materialized_input_sha256"]:
            continue
        try:
            candidate, physical, record = inspect(row)
            if loop_exchange:
                metrics, price = exchange.price_repeated_exchange(record, default)
            else:
                metrics = compare(record, default, resources)
            if not metrics["possible_without_pressure"]:
                if collect_admission and loop_exchange and "service_prices_ns" in metrics:
                    evidence["comparisons"].append(dict(num_warps=row["num_warps"], trial=row["trial"], metrics=metrics))
                continue
            default["pressure"] = pressure(compiler_module, compiler_physical)
            record["pressure"] = pressure(candidate, physical)
            if loop_exchange:
                metrics = exchange.apply_capacity(metrics, record, default, resources)
            else:
                metrics = compare(record, default, resources)
            if collect_admission:
                if loop_exchange:
                    qualified = metrics["qualified"]
                    source = exchange.POLICY
                else:
                    qualified = metrics["observable_shared_conversion"] and row["num_warps"] == initial
                    source = "projected-collective-shared-exchange"
                    if missing_normal_transport:
                        from ..scheduling.issue_supply import UNPRICED

                        # Only the independently covered service can qualify.
                        # Preserve the structural observation when the pair is open.
                        known = all(not uses_estimated_trips(arm["work"])
                                    and not set(UNPRICED).intersection(arm["work"]["assumptions"])
                                    for arm in (default, record))
                        qualified = qualified and metrics["dominance_all_known_services"] and known
                        metrics["independent_service_covered"] = known
                        metrics["minimum_speedup"] = minimum_speedup
                        source = "normal-collective-exchange-difference"
                    if qualified:
                        def paired_service(item):
                            return WaveCost(source, (("nominal", item["work"][PRIMARY]),
                                                     ("eight-trip", item["work"][REPEATED])))

                        price = compare_costs(paired_service(default), paired_service(record),
                                              minimum_speedup if missing_normal_transport else 1.0)
                if qualified:
                    identity = {"physical_input_sha256": physical} if "physical_input_sha256" in row else {}
                    detail = comparison_evidence(row, source, price, collective_metrics=metrics, **identity)
                    if detail["admitted"]:
                        evidence["admission"].append(detail)
                evidence["comparisons"].append(dict(num_warps=row["num_warps"], trial=row["trial"], metrics=metrics))
                continue
            if loop_exchange:
                key = (-price.minimum_speedup, metrics["service_prices_ns"]["candidate"]["nominal"]) if metrics["qualified"] else None
            else:
                key = priority(record, metrics)
            if key is not None:
                picks.append((key + (row["num_warps"], row["trial"]), row, metrics))
        except (ValueError, RuntimeError, KeyError) as error:
            if "physical_input_sha256" in row:
                evidence.setdefault("normal_unavailable", []).append(dict(
                    num_warps=row["num_warps"], trial=row["trial"],
                    physical_input_sha256=row["physical_input_sha256"], reason=str(error)))
    if collect_admission:
        evidence["qualifying"] = len(evidence["admission"])
        return None, evidence
    evidence["qualifying"] = len(picks)
    if not picks:
        return None, dict(evidence, reason="no candidate satisfies both scenario and physical-capacity conditions")
    _, selected, measured_services = min(picks, key=lambda item: item[0])
    return selected, dict(evidence, metrics=measured_services)


def ordinary_seed_pool(source_path, choices, options, backend, parse):
    """Re-materialize only ordinary warp seeds when the prior path used strict TTGIR."""
    rows = []
    paths = {}
    for warps in choices:
        try:
            module = parse(source_path)
            variant = replace(options, num_warps=warps, layout_num_warps=())
            backend.make_ttgir_layout_prefix(module, variant, prepare_addresses=False)
            if not module.verify() or module.get_int_attr("ttg.num-warps") != warps:
                continue
            target = source_path.with_name(f"collective-ordinary-w{warps}.ttgir")
            target.write_text(str(module))
            physical = sha256(module.str_nodebug().encode()).hexdigest()
            paths[warps] = (target, variant)
            rows.append(dict(num_warps=warps, trial=0, materialized_input_sha256=physical))
        except (ValueError, RuntimeError):
            continue
    return rows, paths

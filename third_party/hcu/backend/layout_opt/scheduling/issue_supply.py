"""Compare early layouts using independently calibrated BW1000 issue and residency scenarios."""

from collections import Counter, defaultdict
import json
import math

from ..core.identity import digest
from ..core.physical import NORMAL_LDS_MODE, normal_lds_capacity
from ..core.cost import (has_aggregate_execution,
    RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_ENVELOPE_REGRESSION, RESOURCE_LOST_ISSUE_PARTITIONS,
    RESOURCE_LOST_PROJECTED_WAVES, RESOURCE_LOST_RESIDENT_WAVES, RESOURCE_MISSING_LDS_MODE,
    RESOURCE_NO_INDEPENDENT_REDUCTION, RESOURCE_NOMINAL_MARGIN, RESOURCE_UNKNOWN_ALLOCATION, RESOURCE_UNPRICED_WORK,
    WaveAdmission, WaveCost, compare_costs, stable_cost_key, valid_cost,
)


METHODS = ("wave-first", "issue-pareto", "resident-pareto")
UNPRICED = ("atomic-read-modify-write-without-contention", "scalar-fma-equivalent-dot",
            "other-encoding-shared-exchange", "normal-transport-needs-typed-service")
TRAFFIC_METHODS = ("traffic-first", "traffic-issue", "traffic-resident")
TIE_METHODS = ("traffic-tie-first", "traffic-tie-issue", "traffic-tie-resident")
SUPPLY_DEPLOYMENTS = METHODS[1:] + TRAFFIC_METHODS[1:] + TIE_METHODS[1:]
MARGIN = 1.02
SHARED_MODES = ("current_attributes", "swizzled", "padded")


def _service_cost(row):
    return WaveCost("native-wave-service", (("nominal", row.get("nominal_ns")),
                                            ("eight-trip", row.get("eight_trip_ns"))))


def _valid_envelope(speedup):
    return valid_cost(speedup) or (type(speedup) in (int, float) and speedup == 0)


def _minimum_envelope_speedup(compare, before, after):
    estimates = tuple(compare(lhs, rhs) for lhs, rhs in zip(before, after, strict=True))
    return min(estimates) if estimates and all(_valid_envelope(speedup) for speedup, _ in estimates) else (None, None)


def round_up(value, quantum):
    return ((value + quantum - 1) // quantum) * quantum


def normal_supply_resources(native, module, row, closure):
    """Combine Normal SSA pressure with one independent backend allocation."""
    identity = row["physical_input_sha256"]
    matrix = closure["scoped_work"]["matrix"]
    result = dict(input_sha256=identity, num_warps=row["num_warps"],
                  normal_lds_capacity=normal_lds_capacity(native, module, row), pressure_available=False)
    if matrix.get("dots"):
        inventory = json.loads(native.projected_mmac_replica_facts(module, True, True))
        if (inventory.get("input_sha256") != identity or inventory.get("input_unchanged") is not True
                or digest(module.str_nodebug()) != identity):
            raise ValueError("Normal matrix pressure differs from the resource input")
        if matrix.get("complete") is not True or inventory.get("complete") is not True:
            return result
        pressure = inventory.get("encoded_register_pressure", {})
        if pressure.get("available") is not True or pressure.get("unknown_values") != []:
            return result
        fields = dict(packed_words_per_thread=pressure["packed_peak_words_per_thread"],
                      unpacked_words_per_thread=pressure["unpacked_peak_words_per_thread"])
        source = "normal-encoded-ssa-pressure"
    else:
        # The generic native inspector exposes SSA pressure and a separate early
        # LDS plan together. Only the SSA pressure on this exact IR is consumed.
        pressure = json.loads(native.early_wave_supply_resources(module))
        if pressure.get("input_sha256") != identity or digest(module.str_nodebug()) != identity:
            raise ValueError("Normal SSA pressure differs from the resource input")
        if pressure.get("pressure_available") is not True:
            return result
        fields = {name: pressure[name] for name in ("packed_words_per_thread", "unpacked_words_per_thread")}
        source = "generic-ssa-pressure-on-normal"
    if any(type(value) is not int or value < 0 for value in fields.values()):
        raise ValueError("invalid Normal SSA register pressure")
    return dict(result, **fields, pressure_available=True, pressure_source=source)


def supply(early, caps, groups, partitions, *, align_shared_modes=False):
    """Count potentially runnable waves for each packing, LDS and grid-wave scenario."""
    if not early["pressure_available"]:
        return {}
    if "normal_lds_capacity" in early:
        capacity = early["normal_lds_capacity"]
        size = capacity.get("allocated_bytes")
        if capacity.get("available") is not True or type(size) is not int or size < 0:
            return {}
        shared_candidates = {NORMAL_LDS_MODE: size}
    else:
        shared_candidates = early["shared_candidates"]
        if not shared_candidates:
            return {}
        if align_shared_modes:
            if shared_candidates.keys() not in ({SHARED_MODES[0]}, set(SHARED_MODES)):
                return {}
            # Early singleton indicates no policy-dependent conversion.
            if len(shared_candidates) == 1:
                shared_candidates = dict.fromkeys(SHARED_MODES, shared_candidates[SHARED_MODES[0]])
    waves = early["num_warps"]
    result = {}
    for packing in ("packed", "unpacked"):
        words = early[f"{packing}_words_per_thread"]
        allocation = waves * round_up(words * caps["wave_size"], caps["register_allocation_words_per_wave"])
        for mode, lds in shared_candidates.items():
            shared = round_up(lds, caps["shared_allocation_bytes_per_cta"])
            resident = min(caps["max_ctas_per_cu"], caps["max_waves_per_cu"] // waves,
                           caps["register_words_per_cu"] // allocation if allocation else caps["max_ctas_per_cu"],
                           caps["shared_bytes_per_cu"] // shared if shared else caps["max_ctas_per_cu"])
            for count in groups:
                ready = min(count, resident) * waves
                result[packing, mode, count] = (min(partitions, ready), ready)
    return result


def _unresolved_residency_loss(before, after, reference_supply, supplies, exposure, target):
    """Check wave headroom when a dependency chain cannot price all operations.

    SSA words are pressure scenarios, not hardware VGPR counts. Only require
    the stricter resident-wave proof when the two pressure intervals straddle
    the target limit and the ordinary partition count can conceal a loss.
    """
    unresolved = exposure.get("conditional_or_unresolved_ops")
    if (target != "gfx936" or type(unresolved) is not int or unresolved <= 0
            or not reference_supply or supplies.keys() != reference_supply.keys()):
        return False
    from ..models.matrix_pressure import VGPRS_PER_LANE

    low = after["packed_words_per_thread"]
    high = before["unpacked_words_per_thread"]
    return (0 < high <= VGPRS_PER_LANE < low
            and all(supplies[key][0] >= old[0] for key, old in reference_supply.items())
            and any(supplies[key][1] < old[1] for key, old in reference_supply.items()))


def independent_work_reductions(default, candidate):
    def work(row, demand, replicas):
        values = row[demand]
        return {"unique_link_bytes": values["global_payload_bytes"] - row[replicas],
                "on_chip_exchange_bytes": values["shuffle_bytes"], "lds_bytes": values["lds_bytes"],
                "barriers": values["barriers"], "partition_service_ns": row["exposure"]["partition_service_ns"]}
    witnesses = []
    for demand, replicas in (("per_cta", "repeated_read_bytes_per_cta"),
                             ("eight_trip_per_cta", "eight_trip_repeated_read_bytes_per_cta")):
        lhs, rhs = work(default, demand, replicas), work(candidate, demand, replicas)
        witnesses.append({k for k in lhs if lhs[k] > MARGIN * rhs[k]})
    return sorted(set.intersection(*witnesses))



def demand_increases(before, after):
    return {name for name, value in before.items()
            if after[name] > value and not math.isclose(after[name], value, rel_tol=1e-12)}


def core_service_ns(work, parameters):
    compute = work["compute_service_ns_cu"]
    lds = work["lds_bytes"] / parameters["shared_bandwidth"]["value"]
    shuffle = work["shuffle_bytes"] / parameters["wave_exchange_bandwidth"]["value"]
    barrier = work["barriers"] * parameters["barrier_latency"]["value"]
    # Include independent services and cases in which multiple services share
    # an issue resource. Barrier latency remains serial in every scenario.
    return tuple(value + barrier for value in
                 (max(compute, lds, shuffle), max(compute + shuffle, lds),
                  max(compute + lds, shuffle), max(lds + shuffle, compute),
                  compute + lds + shuffle))


def disappearing_shared_conversion(before, after, prefix_resources):
    """Prove the policy-dependent allocation disappears with an observable exchange."""
    old_conversions = before["conversion_sites"]
    retained = [site for site in old_conversions if site["route"] != "shared-transfer"]
    removed = [site for site in old_conversions if site["route"] == "shared-transfer"]
    if (not removed or retained != after["conversion_sites"]
            or old_conversions != before["load_ordinary_conversion_sites"]()
            or retained != after["load_ordinary_conversion_sites"]()
            or any(site["route"] not in ("register-only", "intra-wave-shuffle") for site in retained)):
        return False
    collective_kinds = {site["operation_name"] for site in before["plan"]["operations"]}
    for site in removed:
        flow = site["dependency"]
        consumers = set(flow["observable_consumers"])
        if not flow["same_block_ssa_closed"] or not consumers or not consumers <= collective_kinds:
            return False
    for old, new in (prefix_resources, (before["resources"], after["resources"])):
        allocations = old.get("shared_candidates", {})
        if (set(allocations) != set(SHARED_MODES) or not all(size > 0 for size in allocations.values())
                or new.get("shared_candidates") != {SHARED_MODES[0]: 0}):
            return False
    return True


def ready_wave_retention(before, after, old_warps, new_warps):
    if not before or before.keys() != after.keys():
        return 0.
    retained = 1.
    for key, (old_partitions, old_waves) in before.items():
        new_partitions, new_waves = after[key]
        if (new_partitions < max(1, old_partitions)
                or not 0 < old_waves // old_warps <= new_waves // new_warps):
            return 0.
        retained = min(retained, new_waves / old_waves)
    return retained


def prove_collective_exchange(before, after, prefix, caps, groups, partitions, grid, profile,
                              minimum_nominal_speedup, *, prefix_resources=None):
    """Prove a repeated collective or observable conversion loses its LDS exchange."""
    from .issue_envelope import minimum_traffic_speedup, shared_traffic_curves
    from ..models.exchange.loop_exchange import repeated_cross_wave, semantics

    evidence = {}
    old, new = before["plan"], after["plan"]
    repeated = repeated_cross_wave(old)
    if not old.get("available") or not new.get("available") or (not repeated and prefix_resources is None):
        return dict(evidence, rejection="missing-repeated-collective-plan")
    pairs = list(zip(old["operations"], new["operations"]))
    if ([semantics(site) + (site.get("reverse"),) for site in old["operations"]]
            != [semantics(site) + (site.get("reverse"),) for site in new["operations"]]
            or any(right["cross_warp"] and not left["cross_warp"] for left, right in pairs)
            or before["collective_domains"] != after["collective_domains"]):
        return dict(evidence, rejection="collective-domains-or-routes-differ")
    localized = [left["frequency"] for left, right in pairs
                 if left["operation_name"] == "tt.reduce" and left["frequency"] > 1
                 and left["cross_warp"] and not right["cross_warp"]]
    stages = ("collective_shared_block_sync_sites", "collective_shared_read_active_warp_issues",
              "collective_shared_write_active_warp_issues")
    shared = {key: (old["values"][key], new["values"][key]) for key in stages}
    if repeated:
        if not localized or any(right >= left for left, right in shared.values()):
            return dict(evidence, rejection="no-reduction-in-repeated-collective-shared-work")
    elif (any(left or right for left, right in shared.values())
          or not disappearing_shared_conversion(before, after, prefix_resources)):
        return dict(evidence, rejection="unproven-disappearing-shared-conversion")
    evidence.update(kind="repeated-collective" if repeated else "disappearing-shared-conversion",
                    localized_invocations_per_cta=localized, collective_shared_work=shared)

    projected = before["work"], after["work"]
    if any(not work.get("available") or any(name in work["assumptions"] for name in UNPRICED)
           for work in projected):
        return dict(evidence, rejection="missing-or-unpriced-projected-work")
    parameters = profile["hardware_profile"]["parameters"]
    for stage, (base, candidate) in (("prefix", prefix), ("projected", projected)):
        services = []
        for scenario in ("per_cta", "eight_trip_per_cta"):
            lhs, rhs = base[scenario], candidate[scenario]
            increases = demand_increases(lhs, rhs)
            if repeated:
                increases.discard("shuffle_bytes")
            if (increases or rhs["lds_bytes"] >= lhs["lds_bytes"] or rhs["barriers"] >= lhs["barriers"]
                    or (not repeated and (rhs["lds_bytes"] or rhs["barriers"]))):
                return dict(evidence, rejection=f"{stage}-non-shuffle-work-increases-or-exchange-unchanged")
            earlier, later = (core_service_ns(work, parameters) for work in (lhs, rhs))
            if any(right > left for left, right in zip(earlier, later)):
                return dict(evidence, rejection=f"{stage}-priced-core-service-increases")
            services.append(dict(default=earlier, candidate=later))
        evidence[f"{stage}_core_service_ns"] = services

    work_keys = ("per_cta", "eight_trip_per_cta", "repeated_read_bytes_per_cta",
                 "eight_trip_repeated_read_bytes_per_cta")
    waves = [{name: work[name] for name in work_keys} | dict(
        exposure=work["wave_exposure"], nominal_ns=work["service_demand_ns"],
        eight_trip_ns=work["eight_trip_demand_ns"]) for work in projected]
    lhs, rhs = waves
    paired = compare_costs(_service_cost(lhs), _service_cost(rhs), max(MARGIN, minimum_nominal_speedup))
    if not paired.comparable:
        return dict(evidence, rejection="missing-or-invalid-projected-cost", cost_reason=paired.reason)
    speedup = paired.minimum_speedup
    curves = shared_traffic_curves(dict(enumerate(waves)), grid, profile)
    shared_speedup, _ = _minimum_envelope_speedup(minimum_traffic_speedup, curves[0], curves[1])
    evidence.update(projected_minimum_nominal_speedup=speedup, projected_shared_speedup=shared_speedup)
    if not paired.qualifies or shared_speedup is None or shared_speedup < 1 - 1e-12:
        return dict(evidence, rejection="projected-advantage-below-minimum")
    if not independent_work_reductions(lhs, rhs):
        return dict(evidence, rejection="no-distinct-projected-resource-reduction")
    if demand_increases({key: lhs["exposure"][key] for key in ("dependency_window_ns", "partition_service_ns")},
                        rhs["exposure"]):
        return dict(evidence, rejection="projected-dependency-or-partition-service-increases")

    old_supply, new_supply = (supply(record["resources"], caps, groups, partitions, align_shared_modes=True)
                              for record in (before, after))
    if not old_supply or old_supply.keys() != new_supply.keys():
        return dict(evidence, rejection="incomparable-projected-live-or-LDS-allocation")
    residency = []
    for key, (base_partitions, old_ready) in old_supply.items():
        new_partitions, new_ready = new_supply[key]
        old_ctas = old_ready // before["resources"]["num_warps"]
        new_ctas = new_ready // after["resources"]["num_warps"]
        if new_partitions < max(1, base_partitions) or not 0 < old_ctas <= new_ctas:
            return dict(evidence, rejection="projected-issue-or-CTA-residency-decreases")
        count = key[2]
        old_window = lhs["exposure"]["first_result_chain_ns_per_cta"] * max(1, count / old_ctas)
        new_window = rhs["exposure"]["first_result_chain_ns_per_cta"] * max(1, count / new_ctas)
        if demand_increases({"window": old_window}, {"window": new_window}):
            return dict(evidence, rejection="projected-residency-adjusted-dependency-increases")
        residency.append(dict(packing=key[0], shared_mode=key[1], ctas_per_cu=count,
                              ready_ctas=(old_ctas, new_ctas), ready_waves=(old_ready, new_ready),
                              issue_partitions=(base_partitions, new_partitions)))
    preserves_resident_waves = all(new_supply[k][1] >= max(1, s[1]) for k, s in old_supply.items())
    evidence.update(projected_residency=residency, preserves_resident_waves=preserves_resident_waves)
    if not repeated:
        prefix_before, prefix_after = (
            supply(record, caps, groups, partitions, align_shared_modes=True)
            for record in prefix_resources)
        prefix_loses_waves = any(prefix_after.get(key, (0, 0))[1] < ready
                                 for key, (_, ready) in prefix_before.items())
        if not preserves_resident_waves or prefix_loses_waves:
            # Stress the proved exchange reduction by charging the full loss
            # of available waves against both service estimates. Retain CTA
            # and issue-partition capacity in both scoring projections.
            retained = min(
                ready_wave_retention(old_supply, new_supply,
                                     before["resources"]["num_warps"], after["resources"]["num_warps"]),
                ready_wave_retention(prefix_before, prefix_after,
                                     prefix_resources[0]["num_warps"], prefix_resources[1]["num_warps"]),
            )
            adjusted = min(speedup, shared_speedup) * retained
            evidence.update(projected_ready_wave_retention=retained, wave_adjusted_service_speedup=adjusted)
            if adjusted <= max(MARGIN, minimum_nominal_speedup):
                return dict(evidence, rejection=RESOURCE_LOST_PROJECTED_WAVES)
            evidence["accounts_for_wave_loss"] = True
    return dict(evidence, rejection=None,
                baseline_projection_sha256=before["input_sha256"], candidate_projection_sha256=after["input_sha256"])


def _localized_exchange(base, peer, item, caps, groups, partitions, minimum, ceiling):
    """Verify that the later projection removes an early LDS transfer at equal service."""
    before, same_width, after = base["work"], peer["work"], item["work"]
    if not all(has_aggregate_execution(w) and not any(k in w["assumptions"] for k in UNPRICED)
               for w in (before, same_width, after)):
        return None
    domains = base["collective_domains"]
    if (not domains or any(d[0] != "tt.reduce" for d in domains)
            or not domains == peer["collective_domains"] == item["collective_domains"]):
        return None
    consumers = [site["dependency"]["observable_consumers"] for site in base["conversion_sites"]]
    if not consumers or not all(consumers):
        return None
    for arm, route in ((base, "shared-transfer"), (peer, "shared-transfer"), (item, "register-only")):
        sites = arm["conversion_sites"]
        if (not sites or any(site["route"] != route or not site["dependency"]["same_block_ssa_closed"]
                             or not site["dependency"]["value_flow_closed"] for site in sites)):
            return None
        if [site["dependency"]["observable_consumers"] for site in sites] != consumers:
            return None
    if item["resources"].get("shared_candidates") != {SHARED_MODES[0]: 0}:
        return None
    supply_maps = [supply(arm["resources"], caps, groups, partitions, align_shared_modes=True)
                   for arm in (base, peer, item)]
    original, old, new = supply_maps
    if (not new or not original.keys() == old.keys() == new.keys()
            or any(v[0] < max(1, original[k][0]) or v[1] < max(1, old[k][1]) for k, v in new.items())):
        return None
    gains = []
    for stage, metric in (("per_cta", "service_demand_ns"), ("eight_trip_per_cta", "eight_trip_demand_ns")):
        a, b, c = before[stage], same_width[stage], after[stage]
        if (not a.keys() == b.keys() == c.keys()
                or any(not math.isfinite(v) or v < 0 for work in (a, b, c) for v in work.values())
                or demand_increases(a, c) or not b["lds_bytes"] or not b["barriers"]
                or any(c[k] for k in ("lds_bytes", "barriers", "shuffle_bytes"))
                or c["global_payload_bytes"] > b["global_payload_bytes"]
                or not valid_cost(after[metric]) or not valid_cost(before[metric])
                or after[metric] > ceiling[stage] or before[metric] / after[metric] <= minimum):
            return None
        gains.append(before[metric] / after[metric])
    first = [w["wave_exposure"]["first_result_chain_ns_per_cta"] for w in (before, same_width, after)]
    if not all(map(valid_cost, first)) or first[2] >= min(first[:2]):
        return None
    return dict(projected_minimum_speedup=min(gains), first_result_ns=first,
                baseline_projection_sha256=base["input_sha256"], candidate_projection_sha256=item["input_sha256"],
                peer_projection_sha256=peer["input_sha256"])


def _refine_lds_ties(records, initial, trials, capacities, footprints, project, caps, groups, partitions, minimum):
    """Recheck only LDS-only blocks tied with an already eligible layout of the same width."""
    from ..models.matrix_pressure import VGPRS_PER_LANE

    eligible = {}
    for row in records:
        if not row["rejected"]:
            eligible.setdefault((row["num_warps"], tuple(map(tuple, row["candidate_scenarios_ns"]))),
                                (row["num_warps"], row["trial"]))
    for row in records:
        if row["rejected"] != [RESOURCE_CTA_DEMAND_INCREASE]:
            continue
        key = row["num_warps"], row["trial"]
        peer = eligible.get((key[0], tuple(map(tuple, row["candidate_scenarios_ns"]))))
        if not peer:
            continue
        reference, old, new = trials[initial], trials[peer], trials[key]
        if any(demand_increases(reference[m], new[m]) != {"lds_bytes"}
               or demand_increases(old[m], new[m]) != {"lds_bytes"}
               for m in ("per_cta", "eight_trip_per_cta")):
            continue
        if (not capacities[key] or capacities[key].keys() != capacities[peer].keys()
                or any(v[1] < capacities[peer][k][1] for k, v in capacities[key].items())
                or any(footprints[peer][p] != footprints[key][p]
                       for p in ("packed_words_per_thread", "unpacked_words_per_thread"))):
            continue
        try:
            if footprints[key]["packed_words_per_thread"] > VGPRS_PER_LANE:
                continue
            proof = _localized_exchange(project(*initial), project(*peer), project(*key), caps, groups,
                                        partitions, minimum, {"per_cta": new["service_demand_ns"],
                                                              "eight_trip_per_cta": new["eight_trip_demand_ns"]})
        except (KeyError, RuntimeError, TypeError, ValueError, ArithmeticError):
            continue
        if proof:
            yield key, row, dict(proof, peer_trial=peer[1])


def select_wave_supply(trials, waves, footprints, initial, grid_shape, profile, *, comparison=None, shared_traffic=False,
                       admit_physical_ties=False, minimum_nominal_speedup=0.0, retain_admission=False,
                       inspect_exchange=None):
    """Inputs are keyed by (num_warps, trial). All candidates share one early boundary."""
    methods = METHODS if comparison is None else ("envelope-first", "envelope-issue", "envelope-resident")
    if shared_traffic:
        methods = TIE_METHODS if admit_physical_ties else TRAFFIC_METHODS
    if trials.keys() != waves.keys() or trials.keys() != footprints.keys() or initial not in trials:
        raise ValueError("incomplete structural and resource comparisons")
    caps = {k: row["value"] for k, row in profile["hardware_profile"]["resources"].items()}
    caps["wave_size"] = profile["hardware_profile"]["wave_size"]
    partitions = profile["compute_partitioning"]["count"]
    grid = math.prod(grid_shape)
    default = waves[initial]
    reference_cost = _service_cost(default)
    reference_pair = compare_costs(reference_cost, reference_cost, 1)
    if grid <= 0 or not reference_pair.comparable:
        return ({m: None for m in methods}, {m: {"eligible": 0, "reason": "empty-default-work",
                                               "cost_reason": reference_pair.reason} for m in methods})
    active_cus = min(caps["compute_units"], grid)
    groups = sorted({grid // active_cus, math.ceil(grid / active_cus)})
    capacities = {key: supply(row, caps, groups, partitions) for key, row in footprints.items()}
    default_sha, default_supply = default["input_sha256"], capacities[initial]
    paired_costs = {initial: reference_pair}
    envelopes = {}
    if minimum_nominal_speedup != 0 and not valid_cost(minimum_nominal_speedup):
        raise ValueError("minimum supply speedup must be finite and nonnegative")
    gain_policy = WaveAdmission(max(MARGIN, minimum_nominal_speedup))
    eligible = defaultdict(list)
    reasons = {method: Counter() for method in methods[1:]}
    admissions = {method: [] for method in methods[1:]}
    exchange_proofs = {}
    for key, row in waves.items():
        h = row["input_sha256"]
        supplies = capacities[key]
        if key == initial:
            continue
        same_as_reference = key[0] == initial[0] and h == default_sha
        if same_as_reference and not retain_admission:
            continue
        comp = trials[key]["per_cta"]
        baseline = trials[initial]["per_cta"]
        candidate_cost = _service_cost(row)
        paired = gain_policy.compare(reference_cost, candidate_cost)
        paired_costs[key] = paired
        speedups = dict(paired.scenario_speedups)
        nominal = speedups.get("nominal")
        eight_trip = speedups.get("eight-trip")
        loop_worst = paired.minimum_speedup
        envelope = None
        comparable = paired.comparable
        if comparison is not None and comparable:
            envelopes[key] = comparison(initial, key)
            envelope = envelopes[key][0]
            comparable = _valid_envelope(envelope)
            if not comparable:
                envelope = None
                envelopes[key] = None, None
        robust = (min(loop_worst, envelope) if comparison is not None else loop_worst) if comparable else None
        tie = (key[0] != initial[0], key[0], key[1])
        if comparable and not same_as_reference:
            first_priority = nominal if comparison is None else robust
            if first_priority > (1 if comparison is None else MARGIN):
                eligible[methods[0]].append(((-first_priority, *tie), key))

        gates = []
        if same_as_reference:
            gates.append("same-as-reference")
        if not paired.comparable:
            gates.append(paired.reason)
        elif not paired.qualifies:
            gates.append(RESOURCE_NOMINAL_MARGIN)
        if comparison is not None and paired.comparable:
            if not comparable:
                gates.append("missing-shared-scenario-cost")
            elif gain_policy.shared_scenarios_regress(envelope):
                gates.append(RESOURCE_ENVELOPE_REGRESSION)
            elif not admit_physical_ties and envelope <= MARGIN:
                gates.append("shared-scenarios-below-minimum")
        reductions = independent_work_reductions(default, row) if admit_physical_ties else None
        if admit_physical_ties and not reductions:
            gates.append(RESOURCE_NO_INDEPENDENT_REDUCTION)
        increased = demand_increases(baseline, comp)
        if any(k in score["assumptions"] for score in (trials[initial], trials[key]) for k in UNPRICED):
            gates.append(RESOURCE_UNPRICED_WORK)
        reference_supply = default_supply
        different_modes = bool(default_supply and supplies and supplies.keys() != default_supply.keys())
        exchange = None
        if (inspect_exchange is not None and not gates and default_supply and supplies
                and (increased or different_modes) and increased <= {"shuffle_bytes"}):
            try:
                exchange = prove_collective_exchange(
                    inspect_exchange(*initial), inspect_exchange(*key),
                    (trials[initial], trials[key]), caps, groups, partitions, grid_shape, profile,
                    minimum_nominal_speedup,
                    prefix_resources=(footprints[initial], footprints[key])
                    if different_modes and key[0] != initial[0] and not increased else None)
            except (ValueError, RuntimeError, KeyError) as error:
                exchange = dict(rejection=str(error))
            if exchange["rejection"] is None:
                exchange_proofs[key] = {name: exchange[name] for name in (
                    "baseline_projection_sha256", "candidate_projection_sha256")}
                if different_modes:
                    # Match different mode sets only for a pair supported by a
                    # projected proof that production must verify at replay.
                    reference_supply, supplies = (
                        supply(footprints[k], caps, groups, partitions, align_shared_modes=True)
                        for k in (initial, key))
        comparable_supply = bool(reference_supply and supplies.keys() == reference_supply.keys())
        if not comparable_supply:
            if exchange and exchange["rejection"] == RESOURCE_LOST_PROJECTED_WAVES:
                gates.append(RESOURCE_LOST_PROJECTED_WAVES)
            else:
                gates.append(RESOURCE_UNKNOWN_ALLOCATION)
                if different_modes and inspect_exchange is not None and key not in exchange_proofs:
                    gates.append(RESOURCE_MISSING_LDS_MODE)
        if increased and key not in exchange_proofs:
            gates.append(RESOURCE_CTA_DEMAND_INCREASE)
        if (comparable_supply and key in exchange_proofs and exchange["kind"] == "disappearing-shared-conversion"
                and not exchange.get("accounts_for_wave_loss")
                and any(s[1] < max(1, reference_supply[k][1]) for k, s in supplies.items())):
            gates.append(RESOURCE_LOST_RESIDENT_WAVES)
        if (admit_physical_ties and comparable_supply and not gates
                and _unresolved_residency_loss(footprints[initial], footprints[key], reference_supply, supplies,
                                               row.get("exposure") or {}, profile["hardware_profile"].get("target"))):
            gates.append(RESOURCE_LOST_RESIDENT_WAVES)
        for dimension, policy in enumerate(methods[1:]):
            rejected = list(gates)
            capacity_gate = RESOURCE_LOST_ISSUE_PARTITIONS if dimension == 0 else RESOURCE_LOST_RESIDENT_WAVES
            if comparable_supply and capacity_gate not in rejected and any(
                    s[dimension] < max(1, reference_supply[k][dimension]) for k, s in supplies.items()):
                rejected.append(capacity_gate)
            if dimension == 1 and key in exchange_proofs and not exchange["preserves_resident_waves"]:
                rejected.append(RESOURCE_LOST_PROJECTED_WAVES)
            if retain_admission:
                admission = dict(num_warps=key[0], trial=key[1], nominal_speedup=nominal,
                                 eight_trip_speedup=eight_trip, shared_scenario_speedup=robust,
                                 envelope_speedup=envelope, nominal_scenario_minimum_speedup=loop_worst,
                                 reference_scenarios_ns=reference_cost.report_scenarios_ns,
                                 candidate_scenarios_ns=candidate_cost.report_scenarios_ns,
                                 cost_comparable=comparable, rejected=rejected)
                if reductions is not None:
                    # The policy winner's reductions need not belong to the
                    # candidate that survives a later physical review.
                    admission["paired_work"] = dict(
                        reference_sha256=default_sha, candidate_sha256=h, reductions=reductions)
                if exchange is not None:
                    admission["collective_exchange"] = exchange
                admissions[policy].append(admission)
            if rejected:
                reasons[policy].update(rejected)
            else:
                # Keep the independent supply policies' historical envelope ordering.
                # Unified selection consumes the paired costs instead of these picks.
                eligible[policy].append((stable_cost_key(
                    candidate_cost.primary_ns, tie_break=tie, conservative_speedup=robust), key))

    if (admit_physical_ties and retain_admission and shared_traffic and inspect_exchange is not None
            and profile["hardware_profile"].get("target") == "gfx936"):
        # Refine the ordinary issue policy only. Keep prices, reserved resources
        # and all other admission policies intact.
        issue = TIE_METHODS[1]
        for key, record, proof in _refine_lds_ties(
                admissions[issue], initial, trials, capacities, footprints, inspect_exchange, caps,
                groups, partitions, gain_policy.minimum_speedup):
            record.update(rejected=[], register_exchange=proof)
            exchange_proofs[key] = {k: proof[k] for k in ("baseline_projection_sha256", "candidate_projection_sha256")}
            reasons[issue][RESOURCE_CTA_DEMAND_INCREASE] -= 1
            if reasons[issue][RESOURCE_CTA_DEMAND_INCREASE] == 0:
                del reasons[issue][RESOURCE_CTA_DEMAND_INCREASE]
            eligible[issue].append((stable_cost_key(
                _service_cost(waves[key]).primary_ns, tie_break=(key[0] != initial[0], *key),
                conservative_speedup=record["shared_scenario_speedup"]), key))

    picks, detail = {}, {}
    for policy in methods:
        picked = min(eligible[policy])[1] if eligible[policy] else initial
        target = waves[picked]
        picks[policy] = (None if picked == initial else dict(
            num_warps=picked[0], trial=picked[1], materialized_input_sha256=target["input_sha256"])
            | exchange_proofs.get(picked, {}))
        speedups = dict(paired_costs[picked].scenario_speedups)
        detail[policy] = dict(eligible=len(eligible[policy]), predicted_speedup=speedups["nominal"],
                              eight_trip_speedup=speedups["eight-trip"], rejected=dict(reasons.get(policy, {})))
        if retain_admission and policy in admissions:
            detail[policy]["admitted"] = [
                dict(num_warps=w, trial=t, materialized_input_sha256=waves[w, t]["input_sha256"])
                | exchange_proofs.get((w, t), {})
                for _, (w, t) in sorted(eligible[policy])]
            detail[policy]["candidate_admission"] = admissions[policy]
        if admit_physical_ties:
            detail[policy]["independent_work_reductions"] = independent_work_reductions(default, target)
        if comparison is not None:
            if picked not in envelopes:
                minimum, limiting = comparison(initial, picked)
                envelopes[picked] = (minimum, limiting) if _valid_envelope(minimum) else (None, None)
            minimum, limiting = envelopes[picked]
            detail[policy]["minimum_predicted_speedup"] = minimum
            if shared_traffic:
                detail[policy]["limiting_fractions_issue_and_repeated_traffic"] = limiting
            else:
                detail[policy]["limiting_issue_interval_ns"] = limiting
    return picks, detail

def freeze_native_supply(branches, initial_warps, grid, profile, inspect_resources, *, shared_traffic=False,
                         admit_physical_ties=False, minimum_nominal_speedup=0.0, retain_admission=False,
                         inspect_exchange=None, reference_trial=0):
    """Freeze structural evidence against one reference, ordinarily default-W trial zero.

    The reference_trial override supports independent historical review. Unified
    deployment leaves it at zero and uses the candidate-level admission evidence.
    """
    scores, waves, footprints = {}, {}, {}
    for branch in branches:
        warps = branch["num_warps"]
        for trial in branch.get("report", {}).get("trials", ()):
            score = trial.get("structural_score", {})
            if not has_aggregate_execution(score):
                continue
            key = warps, trial["trial"]
            if key in scores or not trial["ir_legal"] or "wave_exposure" not in score:
                raise ValueError("incomparable wave exposure or invalid early layout")
            early = inspect_resources(warps, trial["trial"])
            if early.get("input_sha256") != score["input_sha256"] or "pressure_available" not in early:
                raise ValueError("resource and timing estimates refer to different materializations")
            footprints[key] = dict(early, num_warps=warps)
            scores[key] = score
            waves[key] = dict(nominal_ns=score.get("service_demand_ns"), eight_trip_ns=score.get("eight_trip_demand_ns"),
                              input_sha256=score["input_sha256"])
            if shared_traffic:
                work_keys = ("per_cta", "eight_trip_per_cta", "repeated_read_bytes_per_cta",
                             "eight_trip_repeated_read_bytes_per_cta")
                waves[key].update({name: score[name] for name in work_keys}, exposure=score["wave_exposure"])
    methods = TIE_METHODS if admit_physical_ties else TRAFFIC_METHODS if shared_traffic else METHODS
    reference = initial_warps, reference_trial
    if reference not in scores:
        return ({m: None for m in methods}, {m: {"eligible": 0, "reason": "missing-compared-default"} for m in methods})
    comparison = None
    if shared_traffic:
        from .issue_envelope import shared_traffic_curves, minimum_traffic_speedup
        curves = {}
        for key, row in waves.items():
            # Validate each candidate independently. One unpriced materialization
            # cannot invalidate the physical envelope of another candidate.
            cost = _service_cost(row)
            if not compare_costs(cost, cost, 1).comparable:
                continue
            try:
                curves[key] = shared_traffic_curves({key: row}, grid, profile)[key]
            except (ValueError, ArithmeticError):
                continue

        def comparison(a, b):
            if a not in curves or b not in curves:
                return None, None
            try:
                return _minimum_envelope_speedup(minimum_traffic_speedup, curves[a], curves[b])
            except (ValueError, ArithmeticError):
                return None, None
    return select_wave_supply(scores, waves, footprints, reference, grid, profile,
                              comparison=comparison, shared_traffic=shared_traffic, admit_physical_ties=admit_physical_ties,
                              minimum_nominal_speedup=minimum_nominal_speedup, retain_admission=retain_admission,
                              inspect_exchange=inspect_exchange)

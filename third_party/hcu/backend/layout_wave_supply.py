"""Compare early layouts using independently calibrated BW1000 issue and residency scenarios."""

from collections import Counter, defaultdict
import math


METHODS = ("wave-first", "issue-pareto", "resident-pareto")
UNPRICED = ("atomic-read-modify-write-without-contention", "scalar-fma-equivalent-dot",
            "other-encoding-shared-exchange")
TRAFFIC_METHODS = ("traffic-first", "traffic-issue", "traffic-resident")
TIE_METHODS = ("traffic-tie-first", "traffic-tie-issue", "traffic-tie-resident")
SUPPLY_DEPLOYMENTS = METHODS[1:] + TRAFFIC_METHODS[1:] + TIE_METHODS[1:]
MARGIN = 1.02
SHARED_MODES = ("current_attributes", "swizzled", "padded")


def round_up(value, quantum):
    return ((value + quantum - 1) // quantum) * quantum


def supply(early, caps, groups, partitions, *, align_shared_modes=False):
    """Count potentially runnable waves for each packing, LDS and grid-wave scenario."""
    shared_candidates = early["shared_candidates"]
    if not early["pressure_available"] or not shared_candidates:
        return {}
    if align_shared_modes:
        if shared_candidates.keys() not in ({SHARED_MODES[0]}, set(SHARED_MODES)):
            return {}
        # A singleton means there is no shared layout conversion for a padding
        # policy to change. Carry that allocation across the compared policies.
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
        allocations = old["shared_candidates"]
        if (set(allocations) != set(SHARED_MODES) or not all(size > 0 for size in allocations.values())
                or new["shared_candidates"] != {SHARED_MODES[0]: 0}):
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
    from .layout_issue_envelope import minimum_traffic_speedup, shared_traffic_curves
    from .layout_loop_exchange import repeated_cross_wave, semantics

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
    speedup = min(lhs[name] / rhs[name] if rhs[name] > 0 else 0
                  for name in ("nominal_ns", "eight_trip_ns"))
    curves = shared_traffic_curves(dict(enumerate(waves)), grid, profile)
    shared_speedup, _ = min(minimum_traffic_speedup(left, right)
                            for left, right in zip(curves[0], curves[1]))
    evidence.update(projected_minimum_nominal_speedup=speedup, projected_shared_speedup=shared_speedup)
    if speedup <= max(MARGIN, minimum_nominal_speedup) or shared_speedup < 1 - 1e-12:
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
                return dict(evidence, rejection="lost-projected-resident-waves")
            evidence["accounts_for_wave_loss"] = True
    return dict(evidence, rejection=None,
                baseline_projection_sha256=before["input_sha256"], candidate_projection_sha256=after["input_sha256"])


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
    if grid <= 0 or any(waves[initial][metric] <= 0 for metric in ("nominal_ns", "eight_trip_ns")):
        return ({m: None for m in methods}, {m: {"eligible": 0, "reason": "empty-default-work"} for m in methods})
    active_cus = min(caps["compute_units"], grid)
    groups = sorted({grid // active_cus, math.ceil(grid / active_cus)})
    capacities = {key: supply(row, caps, groups, partitions) for key, row in footprints.items()}
    default = waves[initial]
    default_sha, default_supply = default["input_sha256"], capacities[initial]
    eligible = defaultdict(list)
    reasons = {method: Counter() for method in methods[1:]}
    admissions = {method: [] for method in methods[1:]}
    exchange_proofs = {}
    for key, row in waves.items():
        h = row["input_sha256"]
        supplies = capacities[key]
        if (key[0] == initial[0] and h == default_sha) or min(row["nominal_ns"], row["eight_trip_ns"]) <= 0:
            continue
        comp = trials[key]["per_cta"]
        baseline = trials[initial]["per_cta"]
        nominal = default["nominal_ns"] / row["nominal_ns"]
        robust = min(nominal, default["eight_trip_ns"] / row["eight_trip_ns"])
        tie = (key[0] != initial[0], key[0], key[1])
        if comparison is not None:
            robust = min(robust, comparison(initial, key)[0])
        if (nominal > 1.0 if comparison is None else robust > MARGIN):
            first_priority = nominal if comparison is None else robust
            eligible[methods[0]].append(((-first_priority, *tie), key))
        gates = []
        if admit_physical_ties:
            if robust < 1 - 1e-12 or min(nominal, default["eight_trip_ns"] / row["eight_trip_ns"]) <= MARGIN:
                gates.append("shared-scenarios-or-nominal-margin")
            if not independent_work_reductions(default, row):
                gates.append("no-distinct-resource-reduction")
        elif robust <= MARGIN:
            gates.append("loop-scenarios")
        if min(nominal, default["eight_trip_ns"] / row["eight_trip_ns"]) <= minimum_nominal_speedup:
            gates.append("nominal-or-loop-advantage-below-minimum")
        increased = demand_increases(baseline, comp)
        if any(k in score["assumptions"] for score in (trials[initial], trials[key]) for k in UNPRICED):
            gates.append("unpriced-dot-atomic-or-layout")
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
            if exchange and exchange["rejection"] == "lost-projected-resident-waves":
                gates.append("lost-projected-resident-waves")
            else:
                gates.append("incomparable-live-or-LDS-allocation")
                if different_modes and inspect_exchange is not None and key not in exchange_proofs:
                    gates.append("missing-projected-LDS-mode-proof")
        if increased and key not in exchange_proofs:
            gates.append("per-CTA-demand-increases")
        if (comparable_supply and key in exchange_proofs and exchange["kind"] == "disappearing-shared-conversion"
                and not exchange.get("accounts_for_wave_loss")
                and any(s[1] < max(1, reference_supply[k][1]) for k, s in supplies.items())):
            gates.append("lost-resident-waves")
        for dimension, policy in enumerate(methods[1:]):
            rejected = list(gates)
            capacity_gate = "lost-issue-partitions" if dimension == 0 else "lost-resident-waves"
            if comparable_supply and capacity_gate not in rejected and any(
                    s[dimension] < max(1, reference_supply[k][dimension]) for k, s in supplies.items()):
                rejected.append(capacity_gate)
            if dimension == 1 and key in exchange_proofs and not exchange["preserves_resident_waves"]:
                rejected.append("lost-projected-resident-waves")
            if retain_admission:
                admission = dict(num_warps=key[0], trial=key[1], nominal_speedup=nominal,
                                 eight_trip_speedup=default["eight_trip_ns"] / row["eight_trip_ns"],
                                 shared_scenario_speedup=robust, rejected=rejected)
                if exchange is not None:
                    admission["collective_exchange"] = exchange
                admissions[policy].append(admission)
            if rejected:
                reasons[policy].update(rejected)
            else:
                eligible[policy].append(((-robust, -nominal, *tie), key))

    picks, detail = {}, {}
    for policy in methods:
        picked = min(eligible[policy])[1] if eligible[policy] else initial
        target = waves[picked]
        picks[policy] = (None if picked == initial else dict(
            num_warps=picked[0], trial=picked[1], materialized_input_sha256=target["input_sha256"])
            | exchange_proofs.get(picked, {}))
        detail[policy] = dict(eligible=len(eligible[policy]), predicted_speedup=default["nominal_ns"]/target["nominal_ns"],
                              eight_trip_speedup=default["eight_trip_ns"]/target["eight_trip_ns"],
                              rejected=dict(reasons.get(policy, {})))
        if retain_admission and policy in admissions:
            detail[policy]["admitted"] = [
                dict(num_warps=w, trial=t, materialized_input_sha256=waves[w, t]["input_sha256"])
                | exchange_proofs.get((w, t), {})
                for _, (w, t) in sorted(eligible[policy])]
            detail[policy]["candidate_admission"] = admissions[policy]
        if admit_physical_ties:
            detail[policy]["independent_work_reductions"] = independent_work_reductions(default, target)
        if comparison is not None:
            minimum, limiting = comparison(initial, picked)
            detail[policy]["minimum_predicted_speedup"] = minimum
            if shared_traffic:
                detail[policy]["limiting_fractions_issue_and_repeated_traffic"] = limiting
            else:
                detail[policy]["limiting_issue_interval_ns"] = limiting
    return picks, detail

def freeze_native_supply(branches, initial_warps, grid, profile, inspect_resources, *, shared_traffic=False,
                         admit_physical_ties=False, minimum_nominal_speedup=0.0, retain_admission=False,
                         inspect_exchange=None, reference_trial=0):
    scores, waves, footprints = {}, {}, {}
    for branch in branches:
        warps = branch["num_warps"]
        for trial in branch.get("report", {}).get("trials", ()):
            score = trial.get("structural_score", {})
            if not score.get("available"):
                continue
            key = warps, trial["trial"]
            if key in scores or not trial["ir_legal"] or "wave_exposure" not in score:
                raise ValueError("incomparable wave exposure or invalid early layout")
            early = inspect_resources(warps, trial["trial"])
            if early.get("input_sha256") != score["input_sha256"] or "pressure_available" not in early:
                raise ValueError("resource and timing estimates refer to different materializations")
            footprints[key] = dict(early, num_warps=warps)
            scores[key] = score
            waves[key] = dict(nominal_ns=score["service_demand_ns"], eight_trip_ns=score["eight_trip_demand_ns"],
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
        from .layout_issue_envelope import shared_traffic_curves, minimum_traffic_speedup
        curves = shared_traffic_curves(waves, grid, profile)
        def comparison(a, b):
            return min(minimum_traffic_speedup(x, y) for x, y in zip(curves[a], curves[b]))
    return select_wave_supply(scores, waves, footprints, reference, grid, profile,
                              comparison=comparison, shared_traffic=shared_traffic, admit_physical_ties=admit_physical_ties,
                              minimum_nominal_speedup=minimum_nominal_speedup, retain_admission=retain_admission,
                              inspect_exchange=inspect_exchange)

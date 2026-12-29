"""Opt-in replica removal using read-only, layout-projected HCU TTGIR."""

from collections import Counter
import json
import math

from ...policy.collective_fallback import PRIMARY, REPEATED, at_most, hardware_resources, resident_register_ctas


POLICY = "projected-mmac-replica-v1"
CALIBRATION_SHA256 = "31db7f829fed98ef42f3a3c03bb7bb973bfc6bc157ea89fc6c559e76eccd9a02"
CALIBRATED_SERVICE = "f16_f32_16x16x16"
CALIBRATED_TILES = {(16, 64, 32), (32, 32, 32), (64, 16, 32)}
SUPPORTED_CONSUMERS = {"convert", "convert-then-reduce", "reduce-then-convert"}
PACKINGS = {"packed": "packed_peak_words_per_thread", "unpacked": "unpacked_peak_words_per_thread"}


def mapped_sites(facts):
    sites = {}
    for dot in facts["dots"]:
        if not dot["available"]:
            continue
        spec = dot.get("replicated_wave_work", {})
        physical = dot["services_per_cta"]
        logical = spec.get("logical_services_per_cta", physical)
        sites[dot["operation"]] = dict(
            signature=[dot["service"], dot["lhs_shape"], dot["rhs_shape"], dot["result_shape"], logical],
            physical=physical, logical=logical,
            useful_waves=spec.get("logical_waves", dot["warps_per_cta"]),
            replica_wave_bits=spec.get("output_wave_free_bit_mask", 0),
        )
    return [dict(site, **flow) for flow in facts["operand_paths"]
            if (site := sites.get(flow["operation"])) is not None]


def preflight(facts):
    count = len(facts["dots"])
    if count != 1:
        return "no matrix operation" if not count else "multiple matrix operations need a joint service proof"
    if not facts.get("complete"):
        return "matrix operation ownership is unresolved"
    row, = mapped_sites(facts)
    service, lhs, rhs, output, _ = row["signature"]
    if service != CALIBRATED_SERVICE or (lhs[0], rhs[1], lhs[1]) not in CALIBRATED_TILES:
        return "matrix datatype or tile is outside the independently measured envelope"
    if lhs[1] != rhs[0] or output != [lhs[0], rhs[1]]:
        return "matrix dimensions do not define the calibrated contraction"
    if not row["replica_wave_bits"] or row["physical"] <= row["logical"]:
        return "compiler matrix tile uses all its waves"
    consumer = row["consumer"]
    if not consumer["complete"] or not set(consumer["store_payload_paths"]) <= SUPPORTED_CONSUMERS:
        return "observable matrix consumer is outside the supported conversion paths"
    return None


def valu_in_scope(facts, scope):
    counts = Counter(sites=0, unknown=0, physical=0, representative=0)
    for row in facts["valu_replica_sites"]:
        if row["loop_scope"] != scope:
            continue
        if not row["available"]:
            counts["unknown"] += 1
            continue
        counts["sites"] += 1
        counts["physical"] += row["physical_wave_register_service_groups"]
        counts["representative"] += row["representative_wave_register_service_groups"]
    return dict(counts)


def supply_routes(site, operand):
    route = site[operand]
    return route["terminal_kind"], [stage.get("route", "unknown") for stage in route["chain"]
                                    if stage["operation"] == "ttg.convert_layout"]


def shadow_sites(default_facts, selected_facts):
    baseline, candidate = map(mapped_sites, (default_facts, selected_facts))
    return [dict(
        baseline_signature=before["signature"],
        candidate_signature=after["signature"],
        same_logical_service=before["signature"] == after["signature"],
        physical_services=[before["physical"], after["physical"]],
        useful_waves=[before["useful_waves"], after["useful_waves"]],
        operands={side: [supply_routes(before, side), supply_routes(after, side)] for side in ("lhs", "rhs")},
        consumer=[before["consumer"], after["consumer"]],
    ) for before, after in zip(baseline, candidate)]


def compare(default, candidate, grid, resources):
    baseline_sites = mapped_sites(default["facts"])
    candidate_sites = mapped_sites(candidate["facts"])
    if len(baseline_sites) != 1 or len(candidate_sites) != 1 or not candidate["facts"]["complete"]:
        return dict(qualifying=False, reason="candidate single-matrix ownership is unavailable")
    before, = baseline_sites
    after, = candidate_sites
    dot = shadow_sites(default["facts"], candidate["facts"])[0]
    guards = {}
    guards["same_logical_mmac"] = dot["same_logical_service"]
    guards["all_replicas_removed"] = (
        after["physical"] == before["logical"] and before["physical"] > before["logical"]
        and after["useful_waves"] == before["useful_waves"] and candidate["warps"] < default["warps"]
    )
    guards["same_visible_consumer"] = (
        before["loop_depth"] == after["loop_depth"] and before["consumer"] == after["consumer"]
    )
    valu = [valu_in_scope(row["facts"], dot_site["loop_scope"])
            for row, dot_site in ((default, before), (candidate, after))]
    base_valu, candidate_valu = valu
    guards["less_replicated_valu"] = (
        not (base_valu["unknown"] or candidate_valu["unknown"])
        and base_valu["sites"] == candidate_valu["sites"] > 0
        and base_valu["representative"] == candidate_valu["representative"]
        and candidate_valu["physical"] < base_valu["physical"]
    )
    guards["less_cross_wave_operand_transport"] = all(
        src_kind == dst_kind and src_kind in {"tt.load", "tt.hcu.buffer_load", "ttg.buffer_load", "ttg.local_load"}
        and "cross-wave-lds" in src_chain and "unknown" not in src_chain
        and dst_chain and set(dst_chain) <= {"register", "warp-shuffle"}
        for (src_kind, src_chain), (dst_kind, dst_chain) in dot["operands"].values()
    )
    base_work, candidate_work = default["work"], candidate["work"]
    if (not base_work["available"] or not candidate_work["available"] or
            base_work["execution_context_sha256"] != candidate_work["execution_context_sha256"]):
        return dict(qualifying=False, reason="comparable projected structural work is unavailable", checks=guards)
    base_wave, candidate_wave = (row["wave_exposure"] for row in (base_work, candidate_work))
    guards["earlier_or_equal_dependency"] = at_most(candidate_wave["dependency_window_ns"],
                                                     base_wave["dependency_window_ns"])
    guards["no_greater_supply_demand"] = all(
        at_most(candidate_work[scope][quantity], base_work[scope][quantity])
        for scope in ("per_cta", "eight_trip_per_cta")
        for quantity in ("vmem_wave_packets", "global_payload_bytes", "lds_bytes", "barriers")
    )
    ratios = [base_work[key] / candidate_work[key] for key in (PRIMARY, REPEATED)]
    guards["structural_nonworse_in_both_scenarios"] = all(at_most(1, ratio) for ratio in ratios)
    footprints, capacity = {}, {}
    if all(row.get("pressure", {}).get("available") for row in (default, candidate)):
        grid_ctas_per_cu = math.ceil(math.prod(grid) / resources["compute_units"])
        for pack, field in PACKINGS.items():
            per_thread = [row["pressure"][field] for row in (default, candidate)]
            footprints[pack] = dict(per_thread=per_thread, per_cta_words=[
                word * row["warps"] * resources["wave_size"] for word, row in zip(per_thread, (default, candidate))
            ])
            capacity[pack] = [min(
                resident_register_ctas(resources, dict(pressure_available=True, unpacked_words_per_thread=word),
                                       row["warps"]),
                exposure["optimistic_resident_ctas_per_cu"], grid_ctas_per_cu,
            ) for word, row, exposure in zip(per_thread, (default, candidate), (base_wave, candidate_wave))]
    guards["no_increase_cta_register_words"] = bool(footprints) and all(
        p["per_cta_words"][1] <= p["per_cta_words"][0] for p in footprints.values()
    )
    guards["preserved_cta_supply_capacity"] = bool(capacity) and all(
        new >= old > 0 for old, new in capacity.values()
    )
    matrix_endpoints = [[site["logical"], site["physical"]] for site in (before, after)]
    qualifying = all(guards.values())
    return dict(qualifying=qualifying, checks=guards,
                reason=None if qualifying else next(k for k, passed in guards.items() if not passed),
                matrix_site=dot, possible_mmac_services_per_cta=matrix_endpoints,
                tensor_alu_groups_per_scope=valu, structural_predicted_speedup=ratios,
                register_words=footprints, bounded_resident_cta_scenarios=capacity)


def priority(metrics, warps, trial):
    """Both matrix execution endpoints favor equal or reduced work."""
    return -min(metrics["structural_predicted_speedup"]), warps, trial


def choose(rows, initial, grid, profile, load, existing_work=None, expand_seeds=None, *, issue_supply="",
           reference_trial=0):
    from triton._C.libtriton import hcu
    from ...policy.sector_search import bind_normal_fact, prepare_physical

    resources = hardware_resources(profile)
    receipt = dict(policy=POLICY, independent_counter_evidence_sha256=CALIBRATION_SHA256,
                   preflight=False, candidate_count=len(rows), qualifying=0,
                   projected_modules=0, register_queries=0, backend_lowering_during_selection=0)
    seed = next((row for row in rows if (row["num_warps"], row["trial"]) == (initial, reference_trial)), None)
    if seed is None:
        return None, dict(receipt, reason="compiler seed unavailable")
    cache = {}

    def inspect(row):
        warps, trial = row["num_warps"], row["trial"]
        module, options = load(warps, trial)
        physical = prepare_physical(module, options, row, check_early=True)
        if physical not in cache:
            facts = json.loads(hcu.projected_mmac_replica_facts(module, False))
            if not facts["input_unchanged"] or facts["input_sha256"] != physical:
                raise ValueError("matrix analysis differs from the projected TTGIR")
            if "physical_input_sha256" in row:
                bind_normal_fact(module, physical, facts)
            cache[physical] = dict(facts=facts)
            receipt["projected_modules"] += 1
        return module, options, physical, dict(warps=warps, **cache[physical])

    def with_work(row, module, options, physical, record):
        warps, trial = row["num_warps"], row["trial"]
        cached = cache[physical]
        if "work" not in cached:
            saved = existing_work.get((warps, trial)) if existing_work else None
            work = (saved[1] if saved and saved[0] == physical else json.loads(hcu.projected_structural_service(
                module, options.layout_execution_context, profile, grid)))
            if "physical_input_sha256" in row:
                bind_normal_fact(module, physical, work, context=options.layout_execution_context, profile=profile)
                if not work.get("available"):
                    raise ValueError(work.get("failure") or "missing Normal MMAC structural work")
            cached["work"] = work
        if cached["facts"]["complete"] and "pressure" not in cached:
            verified = json.loads(hcu.projected_mmac_replica_facts(module, True))
            if not verified["input_unchanged"] or verified["input_sha256"] != physical:
                raise ValueError("matrix pressure differs from the projected TTGIR")
            if "physical_input_sha256" in row:
                bind_normal_fact(module, physical, verified)
            cached["pressure"] = verified["encoded_register_pressure"]
            receipt["register_queries"] += 1
        record.update(cached)

    try:
        base_module, base_options, physical, default = inspect(seed)
        if (failure := preflight(default["facts"])) is not None:
            return None, dict(receipt, reason=failure)
        with_work(seed, base_module, base_options, physical, default)
    except (ValueError, RuntimeError, KeyError) as error:
        return None, dict(receipt, reason=str(error))

    receipt["preflight"] = True
    if expand_seeds is not None:
        rows = rows + expand_seeds()
    receipt["candidate_count"] = len(rows)
    rejections = Counter()
    picks = []
    for row in rows:
        if (row["num_warps"] >= initial or
                row["materialized_input_sha256"] == seed["materialized_input_sha256"]):
            continue
        try:
            module, options, physical, record = inspect(row)
            with_work(row, module, options, physical, record)
            metrics = compare(default, record, grid, resources)
            if metrics["qualifying"]:
                picks.append((priority(metrics, row["num_warps"], row["trial"]), row, metrics))
            else:
                rejections[metrics["reason"]] += 1
        except (ValueError, RuntimeError, KeyError) as error:
            rejections[str(error)] += 1
    receipt.update(qualifying=len(picks), first_rejections=dict(rejections))
    if not picks:
        return None, dict(receipt, reason="no candidate passes the matrix-replica and supply conditions")
    _, row, metrics = min(picks, key=lambda item: item[0])
    if issue_supply:
        from .mmac_issue_supply import compare as compare_issue_supply
        partitioning = json.loads(profile)["compute_partitioning"]
        partitions = partitioning["count"]
        supply = compare_issue_supply(grid, resources["compute_units"], partitions, (initial, row["num_warps"]),
                                      metrics["bounded_resident_cta_scenarios"], issue_supply)
        previous = {key: row[key] for key in ("num_warps", "trial", "materialized_input_sha256")}
        receipt.update(issue_supply=supply, previous_mmac_choice=previous)
        if not supply["qualified"]:
            return None, dict(receipt, metrics=metrics, reason="projected layout reduces balanced issue supply")
    return row, dict(receipt, metrics=metrics)

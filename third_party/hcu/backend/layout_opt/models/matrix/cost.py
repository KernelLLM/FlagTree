"""Conservative fixed-reference comparison for otherwise unpriced matrix programs."""

from collections import Counter, defaultdict
import hashlib
import json
from itertools import product
from math import ceil, fsum, isfinite, prod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from ..control.scoped_estimate import bundled_profile
from ..memory.region_memory import region_memory
from ..exchange.transport_estimate import physical_profile, scoped_transport
from ...core.cost import DEFAULT_ADMISSION, DIRECTION_ADMISSION, WaveCost, compare_costs, valid_cost
from ...core.identity import physical_input_identity
from ...core.physical import allocation_for_resources
from ...scheduling.issue_supply import normal_supply_resources, round_up


POLICY = "projected-matrix-region-envelope-v1"
# These services are replaced by the native dot inventory, not added to it.
_REPLACED_WORK = {"matrix issue is outside this projection", "multi-block control multiplicity unresolved",
                  "unresolved branch multiplicity"}
_WORK_AXES = ("valu_ns_cu", "unclassified_scalar_wave_groups", "global_wave_packets", "global_payload_bytes",
              "shuffle_wave_words", "cta_barriers")


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _amount(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("invalid region service demand")
    return value


def supports_failure(row):
    failures = [row.get("failure"), *(item.get("failure") for item in row.get("scenarios", ()))]
    return any(isinstance(reason, str) and (reason.startswith("nonlocal layout conversion") or
               reason.startswith("reduction or control beyond uniform") or "data-dependent mask" in reason or
               "loop bounds lack a proof" in reason) for reason in failures)


def control_contract(scope, *, allow_opaque=False):
    """Describe exact control weights and unknown, potentially zero visits.

    Unknown weights are paired only for identical, natively proved scalar
    expressions. Grouping a region with all its statically visited subregions
    keeps work that cannot be separated arithmetically in the same bucket.
    """
    factors = {}
    prefix_counts = Counter()
    structured = scope["structured_control"]
    for item in structured:
        parent, name = item["region"], item["kind"]
        ordinal = prefix_counts[parent]
        prefix_counts[parent] += 1
        stem = f"{parent}/{name}.{ordinal}"
        if name == "scf.for":
            count = item.get("exact_trips")
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("invalid native loop count")
            factors[f"{stem}/0.0"] = count
        elif name == "scf.if":
            condition = item.get("exact_condition")
            if condition is not None and type(condition) is not bool:
                raise ValueError("invalid native branch condition")
            factors[f"{stem}/0.0"] = None if condition is None else int(condition)
            factors[f"{stem}/1.0"] = None if condition is None else int(not condition)
        else:
            raise ValueError("unsupported structured control operation")
        if (not allow_opaque and count_unknown(name, item) and
                item.get("scalar_expression_available") is not True):
            raise ValueError("unproved symbolic structured control")

    cfg = scope["cfg"]
    for item in cfg:
        kind = item["kind"]
        if (not allow_opaque and kind == "cf.cond_br" and item.get("exact_condition") is None and
                not item["scalar_expression_available"]):
            raise ValueError("unproved symbolic CFG predicate")
        if kind not in {"cf.br", "cf.cond_br"}:
            raise ValueError("unsupported CFG control operation")
        fn, root, *_ = item["region"].split("/")
        region, source = map(int, root.split("."))
        # Ignore neither cyclic/backedge nor nested CFG. Its block-local
        # visit algebra would need an additional proof and stable region IDs.
        if item["region"] != f"{fn}/{root}" or region != 0 or any(
                type(dest) is not int or dest <= source for dest in item["successors"]):
            raise ValueError("unproved CFG successor flow")
        for dest in item["successors"]:
            factors[f"{fn}/0.{dest}"] = None
    return factors


def count_unknown(kind, control):
    return control.get("exact_trips" if kind == "scf.for" else "exact_condition") is None


def group_regions(regions, factors):
    """Bind each pair of interval endpoints to its unique shared visit weight."""
    grouped = defaultdict(list)
    for region, endpoints in regions.items():
        token = []
        multiplier = 1
        fn, *components = region.split("/")
        if not fn or not components or len(components) % 2 == 0:
            raise ValueError("unbound physical control region")
        path = f"{fn}/{components[0]}"

        def record(value):
            nonlocal multiplier
            if value is None:
                token.append(path)
            else:
                multiplier *= value

        if components[0] != "0.0" and path not in factors:
            raise ValueError("unbound CFG block work")
        record(factors.get(path, 1))
        for index in range(1, len(components), 2):
            path += f"/{components[index]}/{components[index + 1]}"
            if path not in factors:
                raise ValueError("unbound nested region work")
            record(factors[path])
        if multiplier:
            grouped[tuple(token)].append(tuple(multiplier * _amount(number) for number in endpoints))
    return {key: tuple(fsum(items) for items in zip(*values, strict=True)) for key, values in grouped.items()}


def compare_region_bounds(reference, candidate, reference_endpoint=0, candidate_endpoint=1):
    """Bound the ratio for all common nonnegative visit weights, including zero.

    The ratio of weighted positive sums is a weighted average of component
    ratios. Each optional bucket can dominate or be absent, independently.
    A service with zero upper cost cannot reduce the conservative ratio.
    """
    before, after = [], []
    for index, key in enumerate(sorted(reference.keys() | candidate.keys())):
        low = reference.get(key, (0., 0.))[reference_endpoint]
        high = candidate.get(key, (0., 0.))[candidate_endpoint]
        _amount(low)
        _amount(high)
        if high == 0:
            continue
        if low == 0:
            return None, "no-positive-reference-lower-bound"
        name = "mandatory" if not key else f"optional-{index}"
        before.append((name, low))
        after.append((name, high))
    if not before or () not in reference or () not in candidate:
        return None, "no-positive-necessarily-visited-work"
    if not valid_cost(reference[()][reference_endpoint]) or not valid_cost(candidate[()][candidate_endpoint]):
        return None, "no-positive-necessarily-visited-work"
    price = compare_costs(WaveCost(POLICY, tuple(before)), WaveCost(POLICY, tuple(after)))
    return price, price.reason


def _bound_dot_templates(scope, width):
    matrix = scope["matrix"]
    if matrix.get("available") is not True or not matrix.get("dots"):
        return [], "no-native-matrix-work"
    dots = []
    for dot in matrix["dots"]:
        if dot.get("available") is not True:
            return dots, "incomplete-native-dot-inventory"
        waves, work, groups, depth, per_cta = (dot.get(k) for k in (
            "warps_per_cta", "services_per_wave", "independent_accumulators_per_wave",
            "services_per_accumulator", "services_per_cta"))
        if (any(type(v) is not int or v <= 0 for v in (waves, work, groups, depth, per_cta)) or waves != width
                or work != groups * depth or per_cta != waves * work or dot.get("replicated_wave_work") is not None):
            return dots, "inconsistent-or-replicated-native-dot-work"
        dots.append(dict(operation=dot["operation"], region=dot["control_region"], service=dot["service"],
                         lhs_shape=dot["lhs_shape"], rhs_shape=dot["rhs_shape"], result_shape=dot["result_shape"],
                         services_per_cta=per_cta, groups_per_wave=groups, chain_services=depth,
                         direct_accumulator_carry=bool(dot.get("direct_accumulator_carry"))))
    return dots, None if matrix.get("complete") else "incomplete-native-dot-inventory"


def _projection(row, options, grid, native, load):
    ordinary = load(row, False)
    width = row["num_warps"]
    payload = options.layout_analytic_resource_fallback_profile
    context = options.layout_execution_context
    identity = row.get("physical_input_sha256")
    if identity:
        from ...analysis.source_visits import normal_transport_facts
        from ..control.default_source_cost import _normal_service

        closure, resources = normal_transport_facts(native, ordinary, row, context)
        projected = _normal_service(native, ordinary, context, payload, grid)
        if projected.get("normal_scan_services"):
            raise ValueError("unpriced-normal-matrix-scan-service")
        if _digest(ordinary.str_nodebug()) != identity:
            raise ValueError("changed-normal-matrix-input")
        # No late pointwise graph was observed on this normal module.
        return dict(closure=closure, closure_resources=resources, projected=projected, resources=None,
                    scored=ordinary, width=width, graph_sha256=None, late_sha256=None,
                    physical_input_sha256=identity)
    scored = load(row, True)
    if any(not ir.verify() or ir.get_int_attr("ttg.num-warps") != width for ir in (ordinary, scored)):
        raise ValueError("invalid frozen matrix projection")
    context_sha = _digest(context)
    closure = json.loads(native.project_layout_transport_closure(
        ordinary, options.arch, options.num_stages, options.matrix_instr_nonkdim, options.kpack,
        options.mmac_layout_force, options.layout_execution_context, include_late_pointwise=True))
    projected = json.loads(native.projected_structural_service(scored, options.layout_execution_context, payload, grid))
    if (projected.get("profile_payload_sha256") != _digest(payload) or
            projected.get("execution_context_sha256") != context_sha or
            _digest(ordinary.str_nodebug()) != row["materialized_input_sha256"] or
            _digest(scored.str_nodebug()) != row["input_sha256"]):
        raise ValueError("matrix pricing projection differs from frozen identity")
    graph = closure.get("late_pointwise", {})
    graph_key = None
    if (graph.get("available") is True and graph.get("ordinary_sha256") == row["materialized_input_sha256"] and
            graph.get("execution_context_sha256") == context_sha and graph.get("grid") == list(grid) and
            graph.get("waves") == width and graph.get("operations") and graph.get("blocks")):
        graph_key = _digest(json.dumps([graph["operations"], graph["blocks"]], sort_keys=True, allow_nan=False))
    return dict(closure=closure["shared_transport"], closure_resources=closure["resources"], projected=projected,
                resources=None, scored=scored, width=width, graph_sha256=graph_key,
                late_sha256=graph.get("late_sha256"))


def _constraints(record, profile, grid):
    width = record["width"]
    caps = profile["caps"]
    partitions = profile["partitions"]
    source = allocation_for_resources(record["closure_resources"])
    if source.get("available") is not True:
        raise ValueError("matrix allocation proof unavailable")
    scratch = source["allocated_bytes"]
    if (not 0 < width <= caps["max_waves_per_cu"] or
        round_up(scratch, caps["shared_allocation_bytes_per_cta"]) > caps["shared_bytes_per_cu"]):
        raise ValueError("matrix launch exceeds static physical capacity")
    if grid == 1:
        return {"single-cta": (min(width, partitions), width)}, scratch, True
    # The pre-dot projection's analysis allocation is not the materialized
    # suffix's allocation. It still defines the old local tariff's scope.
    # Only the verified normal suffix, passed through the real allocation
    # prefix, may tighten the hardware capacity bound.
    limit = min(grid, caps["max_ctas_per_cu"], caps["max_waves_per_cu"] // width)
    normal_scratch = record.get("normal_scratch_bytes")
    if normal_scratch is not None:
        allocated = round_up(_amount(normal_scratch), caps["shared_allocation_bytes_per_cta"])
        if allocated:
            limit = min(limit, caps["shared_bytes_per_cu"] // allocated)
    if limit < 1:
        raise ValueError("normal suffix exceeds static LDS capacity")
    modes = {f"resident-at-most-{resident}": (min(partitions, width * resident), width * resident)
             for resident in range(1, limit + 1)}
    return modes, scratch, limit == 1


def _memory_bounds(projection, physical):
    """Unvectorized issue and segment traffic ceilings for envelope consumers."""
    totals = region_memory(projection, physical, require_mask=False)
    if totals is None:
        return None
    return {region: (work.issue_slots_upper, work.traffic_bytes_upper)
            for region, work in totals.items() if work.issue_slots_upper or work.traffic_bytes_upper}


def _compose_regions(record, dots, capacities, scratch, profile, grid, memory=None, *, recipes=None):
    """Use the shipped issue tables and independent overlap endpoints.

    Each region has a per-CU elapsed envelope and a one-time device-link
    floor. A phase's issue work is included in its completion endpoint once.
    The single-wave matrix issue tariff is only a workload proxy; callers
    must separately establish the tariff/closure applicability for adoption.
    """
    closure = record["closure"]
    physical = record["projected"]["physical_wave_work"]
    work = physical["per_control_region_invocation"]
    matrix = Counter()
    for dot in dots:
        matrix[dot["region"]] += dot["services_per_cta"]
    params = profile["parameters"]
    max_ctas = ceil(grid / profile["caps"]["compute_units"])
    matrix_rate = profile["matrix_ns"]
    out = {}
    ambiguous_sync = False
    for name, (issue, _) in capacities.items():
        local = scoped_transport(closure, profile, issue, scratch)
        regions = {}
        for region in work.keys() | local.keys() | matrix.keys():
            terms = work.get(region, {})
            stages = local.get(region, ())
            implicit = sum(stage["bounds"][1]["cta_barriers"] for stage in stages
                           if stage["kind"] == "implicit-layout-conversion")
            residual = _amount(terms.get("cta_barriers", 0))
            if record.get("physical_input_sha256"):
                # The normal structural ledger excludes implicit conversion barriers.
                minimum_residual = residual
            else:
                ambiguous_sync |= bool(implicit and residual)
                minimum_residual = max(0, residual - implicit)
            alu = _amount(terms.get("valu_ns_cu", 0)) + (
                _amount(terms.get("unclassified_scalar_wave_groups", 0)) * profile["caps"]["wave_size"] /
                params["local_compute_rate"])
            shuffle = (_amount(terms.get("shuffle_wave_words", 0)) * profile["caps"]["wave_size"] * 4 /
                       params["wave_exchange_bandwidth"])
            wave_packets = _amount(terms.get("global_wave_packets", 0))
            core = alu + shuffle + residual * params["barrier_latency"]
            core_low = alu + shuffle + minimum_residual * params["barrier_latency"]
            dispatch = wave_packets * params["global_batch_interval"] / issue
            link = _amount(terms.get("global_payload_bytes", 0)) * grid / params["global_bandwidth"]
            if memory is None:
                dispatch_low, link_low = dispatch, link
            else:
                max_packets, max_bytes = memory.get(region, (0, 0))
                dispatch = max_packets * params["global_batch_interval"] / issue
                link = max_bytes * grid / params["global_bandwidth"]
                dispatch_low = link_low = 0.
            issue_matrix = matrix[region] * matrix_rate / issue
            serial_matrix = matrix[region] * matrix_rate
            lds_issue = fsum(_amount(stage["bounds"][0]["issue_ns"]) for stage in stages)
            lds_elapsed = fsum(max(_amount(stage["bounds"][1]["issue_ns"]),
                                   _amount(stage["bounds"][1]["dependency_ns"])) for stage in stages)
            low_core = max(core_low, issue_matrix, lds_issue) * max_ctas
            high_core = (core + serial_matrix + lds_elapsed) * max_ctas
            if recipes is not None:
                recipes.setdefault(name, {})[region] = (
                    low_core, high_core,
                    params["global_batch_interval"] * max_ctas / issue,
                    params["global_batch_interval"] * max_ctas,
                    grid / params["global_bandwidth"])
            low = max(low_core, dispatch_low * max_ctas, link_low)
            high = (core + serial_matrix + dispatch * issue + lds_elapsed) * max_ctas + link
            regions[region] = (low, high)
        out[name] = regions
    return out, ambiguous_sync


def _operand_slices(closure, dots, scratch, profile, width):
    """Price only the bound transport and matrix issue terms of each slice.

    Separate from whole-kernel prices. Each projection owns its own release
    groups. No operation IDs are joined across different native clones.
    """
    operations, routes = defaultdict(list), defaultdict(list)
    for phase in closure["operations"]:
        operations[phase["frequency"]["control_region"]].append(phase)
    for route in closure["conversion_routes"]:
        routes[route["frequency"]["control_region"]].append(route)
    matrix = defaultdict(Counter)
    for dot in dots:
        matrix[dot["region"]][dot["service"]] += dot["services_per_cta"]
    out, rejected = {}, {}
    for region in sorted(operations.keys() | routes.keys() | matrix.keys()):
        run = dict(operations=operations.get(region, ()), conversion_routes=routes.get(region, ()))
        scenarios = {}
        for issue in sorted({1, min(width, profile["partitions"])}):
            try:
                terms = scoped_transport(run, profile, issue, scratch).get(region, ())
                lds = [fsum(term["bounds"][j]["issue_ns"] for term in terms) for j in (0, 1)]
                dependency = [max((term["bounds"][0]["dependency_ns"] for term in terms), default=0.),
                              fsum(term["bounds"][1]["dependency_ns"] for term in terms)]
                if set(matrix[region]) <= {"bf16_f32_16x16x16"} and profile["matrix_ns"]:
                    mmac = sum(matrix[region].values()) * profile["matrix_ns"] / issue
                    scenarios[str(issue)] = dict(transport_issue=lds, transport_dependency=dependency,
                        matrix_issue=mmac, shared_issue_service=[max(mmac, lds[0], dependency[0]),
                                                       mmac + max(lds[1], dependency[1])])
                else:
                    scenarios[str(issue)] = dict(transport_issue=lds, transport_dependency=dependency,
                                                 matrix_issue=None, shared_issue_service=None)
            except (ValueError, KeyError) as exc:
                rejected[region] = str(exc)
                break
        if region not in rejected:
            out[region] = dict(matrix_services_by_type=dict(matrix[region]), scenarios=scenarios)
    return out, rejected


def _slice_comparison(before, after):
    """Evaluate matching supply endpoints separately from independent pressure."""
    compared = []
    for region in sorted(before.keys() & after.keys()):
        first, second = before[region], after[region]
        left = first["scenarios"]
        right = second["scenarios"]
        same_issue = []
        all_left, all_right = [], []
        for modes, into in ((left, all_left), (right, all_right)):
            into.extend(item["shared_issue_service"] for item in modes.values() if item["shared_issue_service"] is not None)
        for mode in sorted(left.keys() & right.keys()):
            a, b = (scenarios[mode]["shared_issue_service"] for scenarios in (left, right))
            if a is not None and b is not None and all(valid_cost(t) for t in (*a, *b)):
                same_issue.extend(x / y for x, y in zip(a, b, strict=True))
        if same_issue and all_left and all_right and min(a[0] for a in all_left) > 0 and max(b[1] for b in all_right) > 0:
            compared.append(dict(region=region, paired_min=min(same_issue), paired_max=max(same_issue),
                independent_min=min(a[0] for a in all_left) / max(b[1] for b in all_right)))
    return compared


def _logical_memory_contract(projection):
    report = projection.get("projected_memory_request_bounds") or {}
    signature = report.get("logical_program_sha256")
    if not (isinstance(signature, str) and len(signature) == 64 and
            all(char in "0123456789abcdef" for char in signature)):
        return None
    sites = {}
    for item in report["operations"]:
        identity = item.get("logical_operation")
        if type(identity) is not int or identity < 0 or identity in sites:
            return None
        masked, indirect = (item.get(field) for field in ("has_ssa_mask", "data_dependent_address"))
        if type(masked) is not bool or type(indirect) is not bool:
            return None
        nominal = item["charged_wave_packets"], item["charged_payload_bytes"]
        upper = (item["maximum_wave_issue_slots"],
                 item["maximum_aligned_segment_requests"] * item["segment_bytes"])
        # These knots do not claim the actual mask or any DRAM transaction
        # count. Each knob describes the same logical visit in both layouts.
        choices = {"nominal": nominal}
        if masked:
            choices["empty"] = (0, 0)
        if masked or indirect:
            choices["segment-upper"] = upper
        key = item["control_region"], item["kind"], masked, indirect, item["segment_bytes"]
        sites[identity] = key, choices
    return signature, sites


def _rebuild_region(recipe, packets, payload):
    low, high, concurrent_issue, serial_issue, link = recipe
    return max(low, packets * concurrent_issue, payload * link), high + packets * serial_issue + payload * link


# Bounded independently for each region. Different region knots can be
# combined pessimistically, but a single logical site's choices stay paired.
MAX_REGION_MEMORY_SCENARIOS = 243


def _minimum_bucket_ratio(regions):
    """Minimize a paired ratio without the cross-region Cartesian product."""
    # Pick a feasible upper endpoint for the ratio and then test feasibility
    # with min sum(ref - ratio * cand). Each site's choices stay paired inside
    # its region. A feasible zero-work choice cannot make a positive ratio
    # appear infeasible.
    witness = [max(samples, key=lambda pair: pair[1]) for samples in regions]
    denominator = fsum(b for _, b in witness)
    if denominator == 0:
        return None
    upper = fsum(a for a, _ in witness) / denominator

    def signed_gap(ratio):
        return fsum(min(a - ratio * b for a, b in samples) for samples in regions)

    if signed_gap(upper) >= 0:
        return upper
    lower = 0.
    for _ in range(48):
        middle = (lower + upper) / 2
        if signed_gap(middle) < 0:
            upper = middle
        else:
            lower = middle
    return lower


def compare_logical_regions(reference, candidate, *, independent_supply=False, paired_deltas=None,
                            admission=DEFAULT_ADMISSION):
    """Compare shared logical activity, preserving each layout's physical work.

    The independently optimistic/pessimistic envelope is separate. Conditional
    time assumptions use the same issue/overlap endpoint in both arms, and
    independently minimize over common nonnegative control bucket weights.
    """

    if not reference or not candidate:
        return None, None, "same-stage-logical-memory-contract-unavailable"
    old_program, old = reference["program"]
    new_program, new = candidate["program"]
    if old_program != new_program or old.keys() != new.keys():
        return None, None, "different-projected-logical-program"
    for identity in old:
        old_key, old_options = old[identity]
        new_key, new_options = new[identity]
        if old_key != new_key or old_options.keys() != new_options.keys():
            return None, None, "different-logical-memory-site-contract"
    factors = reference["factors"]
    if factors != candidate["factors"]:
        return None, None, "different-control-visit-contract"
    old_recipes, new_recipes = reference["recipes"], candidate["recipes"]
    common_supply = old_recipes.keys() & new_recipes.keys()
    if independent_supply:
        def unique_issue_modes(arm):
            by_issue = {}
            for mode, (issue, _) in arm["capacity"].items():
                by_issue.setdefault(issue, mode)
            return sorted(by_issue.values())

        modes = product(unique_issue_modes(reference), unique_issue_modes(candidate))
    else:
        modes = ((mode, mode) for mode in sorted(common_supply))
        if not common_supply:
            return None, None, "different-physical-supply-scenarios"
    sites_by_region = defaultdict(list)
    for identity in sorted(old):
        sites_by_region[old[identity][0][0]].append(identity)
    scenarios, nominal = [], {}
    paired_regions, conservative_regions = 0, 0
    for ref_mode, cand_mode in modes:
        supply_mode = f"{ref_mode}:{cand_mode}" if independent_supply else ref_mode
        lhs, rhs = old_recipes[ref_mode], new_recipes[cand_mode]
        buckets, nominal[supply_mode] = defaultdict(lambda: ([], [])), {}
        for region in sorted(lhs.keys() | rhs.keys()):
            identities = sites_by_region[region]
            if identities and (region not in lhs or region not in rhs):
                return None, None, "logical-memory-region-has-no-service-recipe"
            blank = (0.,) * 5
            first, second = lhs.get(region, blank), rhs.get(region, blank)
            choices = [tuple(old[identity][1]) for identity in identities]
            # Constant sites and duplicate endpoints do not consume the
            # activity budget. Distinct knobs remain independent per region.
            effective = []
            for identity, labels in zip(identities, choices, strict=True):
                unique = dict.fromkeys((old[identity][1][label], new[identity][1][label]) for label in labels)
                effective.append(tuple(unique))
            if prod(map(len, effective)) > MAX_REGION_MEMORY_SCENARIOS:
                return None, None, "logical-memory-region-scenario-budget-exceeded"

            def costs(values):
                lp = sum(a[0] for a, _ in values)
                lb = sum(a[1] for a, _ in values)
                rp = sum(b[0] for _, b in values)
                rb = sum(b[1] for _, b in values)
                return _rebuild_region(first, lp, lb), _rebuild_region(second, rp, rb)

            bases = [(old[identity][1]["nominal"], new[identity][1]["nominal"]) for identity in identities]
            nominal_before, nominal_after = costs(bases)
            nominal[supply_mode][region] = {
                "reference_ns": nominal_before, "candidate_ns": nominal_after,
                "reference_vmem": tuple(map(sum, zip(*(a for a, _ in bases)))) if bases else (0, 0),
                "candidate_vmem": tuple(map(sum, zip(*(b for _, b in bases)))) if bases else (0, 0)}
            # Keep exact shared memory alternatives at each overlap end.
            samples = ([], [])
            for values in product(*effective):
                before, after = costs(values)
                for endpoint, (a, b) in enumerate(zip(before, after, strict=True)):
                    samples[endpoint].append((a, b))
            if paired_deltas is not None:
                for endpoint, sample in enumerate(samples):
                    differences = [a - b for a, b in sample]
                    paired_deltas.setdefault(f"{supply_mode}/overlap-{endpoint}", {})[region] = (
                        min(differences), max(differences))
            active = group_regions({region: (1., 1.)}, factors)
            if not active:
                continue
            paired_regions += 1
            (bucket, (weight, _)), = active.items()
            if bucket:
                conservative_regions += 1
            for endpoint, sample in enumerate(samples):
                buckets[bucket][endpoint].append([(weight * a, weight * b) for a, b in sample])
        if () not in buckets:
            return None, None, "no-necessarily-visited-region"
        for endpoint in (0, 1):
            root = buckets[()][endpoint]
            if any(fsum(min(pair[axis] for pair in samples) for samples in root) <= 0 for axis in (0, 1)):
                return None, None, "no-positive-necessarily-visited-work"
        for index, (bucket, choices) in enumerate(sorted(buckets.items())):
            for endpoint, samples in enumerate(choices):
                value = _minimum_bucket_ratio(samples)
                if value is not None:
                    key = "mandatory" if not bucket else f"optional-{index}"
                    scenarios.append((f"{supply_mode}/{key}/overlap-{endpoint}", value))
    if not scenarios:
        return None, None, "no-positive-necessarily-visited-work"
    price = admission.compare_speedups(tuple(scenarios))
    weakest = price.minimum_speedup
    summary = dict(nominal_regions=nominal, region_count_by_supply=paired_regions,
                   optional_region_count_by_supply=conservative_regions,
                   common_supply=sorted(common_supply),
                   reference_only_supply=sorted(old_recipes.keys() - common_supply),
                   candidate_only_supply=sorted(new_recipes.keys() - common_supply),
                   minimum_speedup=weakest, maximum_region_minimum=max(value for _, value in scenarios))
    if not valid_cost(weakest):
        return None, summary, "reference-has-zero-work-in-shared-scenario"
    return price, summary, None


def _inventory(record, profile, grid, *, pair_inputs=None):
    closure, projection = record["closure"], record["projected"]
    scope = closure["scoped_work"]
    dots, missing = _bound_dot_templates(scope, record["width"])
    info = dict(dots=dots, availability="matrix-work-only" if dots else "unavailable", limitations=[],
                has_lds_phases=bool(closure.get("operations")), width=record["width"],
                graph_sha256=record["graph_sha256"], late_sha256=record.get("late_sha256"))
    info["projected_register_pressure_available"] = (record.get("resources") or {}).get("pressure_available")
    info["native_phase_count"] = len(closure.get("operations", ()))
    info["native_dot_work_complete"] = missing is None
    if missing is None:
        info["typed_matrix_dependency_sha256"] = _digest(json.dumps(
            scope["matrix"]["dots"], sort_keys=True, allow_nan=False))
    phase_fields = ("operation", "transport_kind", "read", "dependency_group", "dependency_mode", "vector_bits",
                    "vector_groups", "physical_waves", "logical_bank_rounds", "repetitions", "relative_mapping",
                    "physical_dependency_group", "physical_dependency_mode", "physical_logical_bank_rounds",
                    "dynamic_padding_address")
    if all(p.get("available") is True and p.get("relative_mapping") for p in closure.get("operations", ())):
        phases = [tuple(p.get(name) for name in phase_fields) for p in closure.get("operations", ())]
        info["phase_contract_sha256"] = _digest(json.dumps(phases, sort_keys=True, allow_nan=False))
    allocation = allocation_for_resources(record["closure_resources"])
    if record.get("physical_input_sha256"):
        info["normal_lds_capacity"] = allocation
    if dots and closure.get("available") is True and allocation.get("available"):
        scratch = allocation["allocated_bytes"]
        info["operand_slices"], info["operand_slice_failures"] = _operand_slices(closure, dots, scratch, profile, record["width"])
    if missing:
        info["limitations"].append(missing)
    if closure.get("available") is not True:
        info["limitations"].append("incomplete-native-transport")
    physical = projection.get("physical_wave_work", {})
    info["unresolved_service"] = physical.get("unresolved", ())
    unresolved = set(info["unresolved_service"]) - _REPLACED_WORK
    if not physical or unresolved - {"warp shuffle specialization unresolved"}:
        info["limitations"].append("unresolved-unreplaced-physical-service")
    if unresolved == {"warp shuffle specialization unresolved"}:
        info["legacy_shuffle_proxy_remains"] = True
    dynamic = projection.get("dynamic_control", {})
    memory = None
    if physical:
        try:
            memory = _memory_bounds(projection, physical["per_control_region_invocation"])
        except (ValueError, KeyError) as exc:
            info["limitations"].append(str(exc))
    uncertain_memory = bool(dynamic.get("unprojected_data_mask") or dynamic.get("unpriced_dynamic_atomics") or
                            dynamic.get("has_opaque_addresses") or dynamic.get("memory_operations"))
    if uncertain_memory and memory is None:
        info["limitations"].append("unproved-whole-region-memory-service")
    info["vmem_model"] = "same-stage-request-envelope" if memory is not None else "original-priced-demand"
    info["dynamic_memory_sites"] = len(dynamic.get("memory_operations", ()))
    info["cfg_controls"] = len(scope["cfg"])
    info["structured_controls"] = len(scope["structured_control"])
    info["control_facts"] = (scope["structured_control"], scope["cfg"])
    try:
        factors = control_contract(scope)
        paired_control = True
    except ValueError as reason:
        try:
            factors = control_contract(scope, allow_opaque=True)
            paired_control = False
            info["control_pairing_limit"] = str(reason)
        except ValueError as exc:
            info["limitations"].append(str(exc))
    if info["limitations"]:
        return info, None
    try:
        capacity, scratch, capacity_proved = _constraints(record, profile, grid)
        recipes = {}
        prices, ambiguous_sync = _compose_regions(record, dots, capacity, scratch, profile, grid, memory, recipes=recipes)
        control = scope["structured_control"], scope["cfg"]
        weights = {k: group_regions(regions, factors) for k, regions in prices.items()}
        physical_work = physical["per_control_region_invocation"]
        region_axes = {region: [_amount(items.get(axis, 0)) for axis in _WORK_AXES]
                       for region, items in physical_work.items()}
        bounded = all(value is not None or not path.rsplit("/", 2)[-2].startswith("scf.for.")
                      for path, value in factors.items())
        bounds = _unpaired_bounds(weights) if bounded else None
        paired = _logical_memory_contract(projection)
        if paired is not None:
            info["logical_program_sha256"] = paired[0]
            info["paired_memory_sites"] = len(paired[1])
            if pair_inputs is not None:
                pair_inputs.update(program=paired, factors=factors, recipes=recipes, capacity=capacity, closure=closure)
        return (info | dict(availability="whole-region-model-envelope", capacity=capacity, scratch_bytes=scratch,
                            region_axes=region_axes, ambiguous_sync=ambiguous_sync,
                            control_pairing_proved=paired_control, capacity_proved=capacity_proved,
                            bounded_unknown_control=bounded, independent_workload_endpoints_ns=bounds),
                (control, capacity, weights))
    except (KeyError, ValueError) as exc:
        info["limitations"].append(str(exc))
        return info, None


def _unpaired_bounds(by_mode):
    # All optional bodies here have at most one normalized visit for each
    # possible ancestor execution. Summing siblings deliberately retains
    # both branches in the upper model. The root contribution alone is a
    # lower model even when predicates differ across arms.
    return {mode: (region.get((), (0., 0.))[0], fsum(pair[1] for pair in region.values()))
            for mode, region in by_mode.items()}


def _independent_ratio(reference, candidate):
    left = reference.get("independent_workload_endpoints_ns")
    right = candidate.get("independent_workload_endpoints_ns")
    if not left or not right:
        return None
    upper = max(cost[1] for cost in right.values())
    return min(cost[0] for cost in left.values()) / upper if valid_cost(upper) else None


def _compare(reference, candidate, endpoints=(0, 1), *, bind_capacity=True, admission=DEFAULT_ADMISSION):
    old_control, old_capacity, old_weights = reference
    new_control, new_capacity, new_weights = candidate
    if old_control != new_control:
        return None, "different-native-control-contracts"
    if old_capacity.keys() != new_capacity.keys():
        return None, "different-physical-supply-scenarios"
    if bind_capacity and any(new_capacity[key][0] < value[0] or new_capacity[key][1] < value[1]
                             for key, value in old_capacity.items()):
        return None, "layout lowers runnable wave or CTA capacity"
    scenarios = []
    for mode, workload in old_weights.items():
        price, reason = compare_region_bounds(workload, new_weights[mode], *endpoints)
        if price is None or not price.comparable:
            return None, reason
        scenarios.extend((f"{mode}/{region}", value) for region, value in price.scenario_speedups)
    return admission.compare_speedups(tuple(scenarios)), None


def try_frozen_pool(baseline, rows, options, grid, native, load, load_normal=None, measure_normal_lds=None):
    """Observe only candidates with missing event comparisons and a frozen reference."""
    if (options.arch != "gfx936" or not baseline or not baseline.get("input_sha256") or
            not options.layout_analytic_resource_fallback_profile):
        return None
    if not supports_failure(baseline):
        rows = [row for row in rows if supports_failure(row)]
    rows = [row for row in rows if row is not baseline and row.get("input_sha256")]
    if not rows:
        return None
    # Avoid another native projection on programs without matrix operations.
    # This is only a dispatch guard; native typed work still has to verify.
    from ...core.evidence import comparison_evidence

    def observe(row):
        item = {"num_warps": row["num_warps"], "trial": row["trial"], "input_sha256": row["input_sha256"]}
        identity = row.get("physical_input_sha256")
        if identity:
            item["physical_input_sha256"] = identity
        pair_inputs = {}
        try:
            record = _projection(row, options, grid, native, load)
            if prod(grid) > 1:
                record["resources"] = (normal_supply_resources(native, record["scored"], row, record["closure"])
                                       if identity else json.loads(native.early_wave_supply_resources(record["scored"])))
                if record["resources"].get("input_sha256") != physical_input_identity(row, scored=True):
                    raise ValueError("matrix capacity proof differs from frozen projection")
            templates, missing = _bound_dot_templates(record["closure"]["scoped_work"], row["num_warps"])
            try:
                normal_input = (lambda _: record["scored"]) if identity else load_normal
                normal_binding = _normal_binding(
                    row, native, normal_input, templates,
                    measure_normal_lds if missing is None and (identity or prod(grid) > 1) else None,
                    execution_context=options.layout_execution_context,
                    projected_visits=record["closure"]["scoped_work"]["matrix"].get("typed_dot_visits"))
            except (KeyError, ValueError, RuntimeError, OSError, TypeError) as exc:
                normal_binding = dict(normal_matrix_inventory_proved=False, normal_matrix_reason=str(exc),
                    typed_dot_visit_diagnostic=_typed_visit_diagnostic(
                        record["closure"]["scoped_work"]["matrix"].get("typed_dot_visits"), None))
            record["normal_scratch_bytes"] = normal_binding.get("normal_scratch_bytes")
            work, full = _inventory(record, profile, prod(grid), pair_inputs=pair_inputs)
            return item | work | normal_binding, full, pair_inputs
        except (KeyError, ValueError, RuntimeError, OSError, TypeError) as exc:
            return item | dict(availability="unavailable", limitations=[str(exc)]), None, {}

    try:
        if "tt.dot" not in load(baseline, False).str_nodebug():
            return None
        profile = physical_profile(options)
    except (KeyError, ValueError, RuntimeError, OSError, TypeError):
        return None
    profile = dict(profile, matrix_ns=bundled_profile()["single_wave_mmac_ns"])
    reference, full, reference_activity = observe(baseline)
    admission = DIRECTION_ADMISSION if baseline.get("physical_input_sha256") else DEFAULT_ADMISSION
    report = dict(policy=POLICY, reference=reference, candidates=[], admission=[])
    for row in rows:
        alternative, candidate, candidate_activity = observe(row)
        report["candidates"].append(alternative)
        if _dot_domain(reference.get("dots", ())) == _dot_domain(alternative.get("dots", ())) and reference.get("dots"):
            alternative["matched_dot_work"] = [dict(region=a["region"], service=a["service"],
                reference=a["services_per_cta"], candidate=b["services_per_cta"])
                for a, b in zip(reference["dots"], alternative["dots"], strict=True)]
            alternative["matched_operand_slices"] = _slice_comparison(
                reference.get("operand_slices", {}), alternative.get("operand_slices", {}))
        if (row["num_warps"] == baseline["num_warps"] and row["input_sha256"] == baseline["input_sha256"]
                and row["materialized_input_sha256"] == baseline["materialized_input_sha256"]):
            alternative["identical_fixed_reference"] = True
            alternative["paired_modeled_speedup"] = 1.
            continue
        if full is None or candidate is None:
            continue
        alternative["independent_envelope_speedup"] = _independent_ratio(reference, alternative)
        if _dot_domain(reference["dots"]) != _dot_domain(alternative["dots"]):
            alternative["comparison_failure"] = "different-typed-matrix-domain"
            continue
        price, conditioned, paired_failure = compare_logical_regions(reference_activity, candidate_activity, admission=admission)
        if conditioned is not None:
            alternative["shared_logical_activity"] = conditioned
        if price is not None:
            alternative["paired_modeled_speedup"] = price.minimum_speedup
        if not reference["control_pairing_proved"] or not alternative["control_pairing_proved"]:
            alternative["comparison_failure"] = "separate-control-endpoints-only"
            continue
        if price is None and (reference["graph_sha256"] and reference["graph_sha256"] == alternative["graph_sha256"] and
                reference["capacity"] == alternative["capacity"]):
            paired = [_compare(full, candidate, (i, i), bind_capacity=False)[0] for i in (0, 1)]
            if all(paired):
                alternative["paired_modeled_speedup"] = min(p.minimum_speedup for p in paired)
        if price is None and not reference_activity and not candidate_activity:
            price, paired_failure = _compare(full, candidate, admission=admission)
        if price is None:
            alternative["comparison_failure"] = paired_failure
            continue
        alternative["modeled_speedup"] = price.minimum_speedup
        certified_supply = reference["capacity_proved"] and alternative["capacity_proved"]
        if not certified_supply and conditioned is not None and price.qualifies:
            separate_price, separate, failure = compare_logical_regions(
                reference_activity, candidate_activity, independent_supply=True, admission=admission)
            if separate is not None:
                alternative["independent_residency_modeled_speedup"] = separate["minimum_speedup"]
            if separate_price is not None and separate_price.qualifies:
                price = separate_price
                certified_supply = True
            elif failure:
                alternative["independent_residency_failure"] = failure
        reason = _transfer_limit(reference, alternative, certified_supply=certified_supply)
        if not reason and conditioned is not None:
            ref_sites, new_sites = reference_activity["program"][1], candidate_activity["program"][1]
            if any(len(choices) > 1 and (choices != new_sites[site][1] or
                   not reference.get("late_sha256") or reference["late_sha256"] != alternative.get("late_sha256"))
                   for site, (_, choices) in ref_sites.items()):
                reason = "shared-memory-knots-are-model-scenarios-only"
        if reason:
            alternative["comparison_failure"] = reason
            continue
        if not price.qualifies:
            alternative["comparison_failure"] = price.reason
            continue
        report["admission"].append(comparison_evidence(row, POLICY, price,
            resource_work_nonincreasing=_work_nonincreasing(reference, alternative),
            baseline_projection_sha256=physical_input_identity(baseline, scored=True),
            candidate_projection_sha256=physical_input_identity(row, scored=True),
            **({"physical_input_sha256": row["physical_input_sha256"]}
               if row.get("physical_input_sha256") else {})))
    return report


def measure_normal_shared_bytes(normal, arch, ir, native, passes):
    """Allocate shared memory in a private normal TTGIR analysis copy."""
    text = normal.str_nodebug()
    if not normal.verify() or normal.get_int_attr("ttg.shared") is not None:
        raise ValueError("invalid or already allocated Normal LDS input")
    target = []

    def inspect(op):
        if op.get_name() == "builtin.module":
            target.append(op.get_str_attr("ttg.target"))

    normal.walk(inspect)
    if target != [f"hip:{arch}"]:
        raise ValueError("Normal LDS allocation target does not match backend options")
    with TemporaryDirectory(prefix="hcu-normal-shared-") as directory:
        path = Path(directory) / "normal.ttgir"
        path.write_text(text, encoding="utf-8")
        copied = ir.parse_mlir_module(str(path), normal.context)
        copied.context = normal.context
        if not copied.verify() or copied.str_nodebug() != text:
            raise ValueError("matrix allocation analysis differs from the normal suffix")
        pm = ir.pass_manager(copied.context)
        native.passes.ttgpuir.add_update_async_wait_count(pm, arch)
        native.passes.ttgpuir.add_optimize_lds_usage(pm, arch, 0)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        passes.convert.add_index_to_llvmir(pm)
        native.passes.ttgpuir.add_allocate_shared_memory(pm)
        pm.run(copied, "normal_static_shared_allocation")
        allocated = copied.get_int_attr("ttg.shared")
        if type(allocated) is not int or allocated < 0 or normal.str_nodebug() != text:
            raise ValueError("missing actual Normal LDS allocation or mutated input")
        return allocated


def _typed_visit_diagnostic(projected, ordinary):
    """Compare exact whole-grid typed services as a receipt, never for admission."""
    def aggregate(receipt):
        if (not isinstance(receipt, dict) or receipt.get("schema") != "hcu-typed-dot-visits-v1"
                or receipt.get("status") != "exact-typed-grid-visits" or not receipt.get("rows")):
            return None
        counts = Counter()
        try:
            for row in receipt["rows"]:
                count = row.get("grid_services_lower")
                if (row.get("typed_service_available") is not True or row.get("visit_status") != "exact"
                        or type(count) is not int or count < 0 or count != row.get("grid_services_upper")):
                    return None
                signature = json.dumps([row[key] for key in (
                    "service", "lhs_shape", "rhs_shape", "result_shape", "services_per_visit")],
                    separators=(",", ":"))
                counts[signature] += count
        except (KeyError, TypeError, ValueError):
            return None
        # A proved unvisited guard contributes no typed work.
        return +counts

    first, second = aggregate(projected), aggregate(ordinary)
    status = "unknown"
    if (first is not None and second is not None
            and isinstance(projected.get("execution_context_sha256"), str)
            and len(projected["execution_context_sha256"]) == 64
            and projected["execution_context_sha256"] == ordinary.get("execution_context_sha256")
            and isinstance(projected.get("grid"), list) and len(projected["grid"]) == 3
            and projected["grid"] == ordinary.get("grid")):
        status = "equal" if first == second else "different"
    return dict(diagnostic_only=True, admission_effect=False, status=status,
                scope="typed services by exact whole-grid dot visits; no operand lineage or transport equivalence",
                projected=projected, ordinary=ordinary)


def _normal_binding(row, native, load_normal, dots, measure_normal_lds=None, *,
                    execution_context=None, projected_visits=None):
    """Check the real prevalidated suffix; no late ordinal is copied across clones."""
    if load_normal is None or not dots:
        raise ValueError("normal matrix inventory unavailable")
    normal = load_normal(row)
    if normal is None or not normal.verify() or normal.get_int_attr("ttg.num-warps") != row["num_warps"]:
        raise ValueError("invalid ordinary suffix for matrix comparison")
    identity = _digest(normal.str_nodebug())
    if row.get("physical_input_sha256", identity) != identity:
        raise ValueError("unbound-normal-matrix-inventory")
    facts = json.loads(native.projected_mmac_replica_facts(
        normal, True, False, execution_context) if execution_context else
        native.projected_mmac_replica_facts(normal, True))
    terminal = facts.get("dots", ())
    fields = ("service", "lhs_shape", "rhs_shape", "result_shape", "services_per_cta")
    def signature(rows):
        return Counter(json.dumps([dot[field] for field in fields], separators=(",", ":")) for dot in rows)

    approved = (facts.get("input_unchanged") is True and facts.get("input_sha256") == identity and
        facts.get("complete") is True and all(dot.get("available") is True for dot in terminal) and
        signature(terminal) == signature(dots) and identity == _digest(normal.str_nodebug()))
    allocation = None
    allocation_reason = None
    allocation_seconds = None
    if measure_normal_lds is not None:
        started = perf_counter()
        try:
            allocation = measure_normal_lds(normal)
            if type(allocation) is not int or allocation < 0 or identity != _digest(normal.str_nodebug()):
                allocation = None
                allocation_reason = "unavailable-normal-native-shared-allocation"
        except (ValueError, RuntimeError, OSError, TypeError) as exc:
            allocation_reason = str(exc)
        finally:
            allocation_seconds = perf_counter() - started
    result = dict(normal_sha256=identity, normal_matrix_inventory_proved=approved,
                  normal_matrix_reason=None if approved else "ordinary-suffix-matrix-inventory-differs",
                  normal_scratch_bytes=allocation, normal_scratch_reason=allocation_reason,
                  normal_scratch_analysis_seconds=allocation_seconds)
    if execution_context:
        observed_visits = facts.get("typed_dot_visits")
        if observed_visits and observed_visits.get("module_sha256") != identity:
            observed_visits = None
        result["typed_dot_visit_diagnostic"] = _typed_visit_diagnostic(projected_visits, observed_visits)
    return result


def _dot_domain(dots):
    return [tuple(d[name] for name in ("region", "service", "lhs_shape", "rhs_shape", "result_shape")) for d in dots]


def _work_nonincreasing(reference, candidate):
    old, new = reference["region_axes"], candidate["region_axes"]
    return old.keys() == new.keys() and all(
        after <= before for region in old for before, after in zip(old[region], new[region], strict=True))


def _transfer_limit(reference, candidate, *, certified_supply=None):
    """Bind the independently available BF16 issue domain to both arms.

    Shared dependency terms need an unchanged native graph, chain signature
    and per-phase forwarding contract, rather than a bond inferred from equal
    instruction counts. Standalone LDS tables cover diagnostic changed-phase
    work; applied scheduling of a changed phase needs a separate witness.
    """
    if not reference.get("normal_matrix_inventory_proved") or not candidate.get("normal_matrix_inventory_proved"):
        return "normal-matrix-inventory-unproved"
    if certified_supply is None:
        certified_supply = reference.get("capacity_proved") and candidate.get("capacity_proved")
    if not certified_supply:
        return "matrix-multi-cta-residency-unproved"
    old_lds, new_lds = (arm.get("normal_scratch_bytes") for arm in (reference, candidate))
    if old_lds is not None and new_lds is not None and new_lds > old_lds:
        return "larger-normal-matrix-cta-shared-allocation"
    if (reference.get("ambiguous_sync") or candidate.get("ambiguous_sync") or
            reference.get("legacy_shuffle_proxy_remains") or candidate.get("legacy_shuffle_proxy_remains")):
        return "old-and-new-transport-ownership-unproved"
    if reference["width"] != candidate["width"]:
        return "matrix-cross-width-tariff-domain-unproved"
    if candidate["scratch_bytes"] > reference["scratch_bytes"]:
        return "larger-matrix-cta-shared-allocation"
    services = {d["service"] for d in reference["dots"] + candidate["dots"]}
    # The published scoped scalar rate is from the independent same-wave
    # BF16 MMAC calibration. Match the service key, never the kernel or tile.
    if services != {"bf16_f32_16x16x16"}:
        return "matrix-typed-rate-unavailable"
    fields = ("services_per_cta", "groups_per_wave", "chain_services")
    before, after = ([tuple(dot[field] for field in fields) for dot in arm["dots"]]
                     for arm in (reference, candidate))
    if before != after:
        return "matrix-dependent-issue-domain-unproved"
    same_late_ir = reference.get("late_sha256") and reference["late_sha256"] == candidate.get("late_sha256")
    same_typed_model = (reference.get("logical_program_sha256") and
        reference["logical_program_sha256"] == candidate.get("logical_program_sha256") and
        reference.get("graph_sha256") and reference["graph_sha256"] == candidate.get("graph_sha256") and
        reference.get("typed_matrix_dependency_sha256") and
        reference["typed_matrix_dependency_sha256"] == candidate.get("typed_matrix_dependency_sha256"))
    same_graph = same_late_ir or same_typed_model
    if reference["has_lds_phases"] or candidate["has_lds_phases"]:
        if (not same_graph or not reference.get("phase_contract_sha256") or
                reference["phase_contract_sha256"] != candidate.get("phase_contract_sha256")):
            return "matrix-lds-combined-tariff-domain-unproved"
    if not same_graph and any(dot["chain_services"] > 1 or dot["direct_accumulator_carry"]
                              for dot in reference["dots"] + candidate["dots"]):
        return "matrix-accumulator-completion-unproved"
    return None

"""Price signed service differences under one proved structured control tree."""

from dataclasses import dataclass
from math import fsum, inf, isfinite, nextafter

from ...core.cost import can_refine_unpriced_resource_work


POLICY = "paired-matrix-control-difference-v1"


@dataclass(frozen=True)
class Bounds:
    low: float
    high: float
    # The largest symbolic path lower bound in the overapproximated visit tree.
    witness: float
    unknown_loop: bool = False


def _sum(parts):
    return Bounds(
        fsum(part.low for part in parts), fsum(part.high for part in parts),
        fsum(part.witness for part in parts), any(part.unknown_loop for part in parts),
    )


def _visit_window(node):
    planned = node["trip_count"]
    low = planned if planned is not None else node.get("minimum_visits", 0)
    high = planned if planned is not None else node.get("maximum_visits")
    if type(low) is not int or low < 0 or (high is not None and (type(high) is not int or high < low)):
        raise ValueError("invalid-known-loop-visits")
    return low, high


def _visit_endpoint(coefficient, count):
    # An unreachable body contributes no work even if its internal bound is infinite.
    return coefficient * count if count else 0.


def _scale(body, node):
    low, high = _visit_window(node)
    if high == 0:
        return Bounds(0., 0., 0.)
    minimum = (-inf if high is None else _visit_endpoint(body.low, high)) if body.low < 0 else (
        _visit_endpoint(body.low, low))
    maximum = (inf if high is None else _visit_endpoint(body.high, high)) if body.high > 0 else (
        _visit_endpoint(body.high, low))
    # A one-visit witness is diagnostic only. It is not an absolute runtime quote.
    witness_count = high if high is not None else max(1, low)
    witness = body.witness * (witness_count if body.witness >= 0 else low)
    return Bounds(minimum, maximum, witness, low != high or body.unknown_loop)


def _siblings(children):
    """Partition co-executed controls by proved common predicate or count.

    One choice is shared only within the enclosing block invocation. A
    subsequent loop iteration is still free to make a different choice.
    Private Normal attachments have no common_control token.
    """
    groups = {}
    for i, child in enumerate(children):
        token = child.get("common_control")
        if token is None:
            key = i
        else:
            if not isinstance(token, str) or not token:
                raise ValueError("invalid-common-control")
            window = _visit_window(child) if child["kind"] == "loop" else child["taken_arm"]
            key = token, child["kind"], window
        groups.setdefault(key, []).append(child)
    return groups.values()


def _tree_bounds(tree, local_costs):
    seen = set()
    priced = set()
    computed = {}

    def walk(node, allowed):
        kind, region = node["kind"], node["region_id"]
        if (kind not in allowed or not isinstance(region, str) or not region or
                region in seen or len(seen) >= 512):
            raise ValueError("invalid-or-duplicate-control-region")
        seen.add(region)
        children = node["children"]
        if kind in {"root", "sequence"}:
            low, high = local_costs.get(region, (0., 0.))
            if not isfinite(low) or not isfinite(high) or low > high:
                raise ValueError("invalid-priced-region-difference")
            priced.add(region)
            own = Bounds(low, high, low)
            parts = [own]
            for group in _siblings(children):
                # Keep the marginal node bounds for diagnostics. Only the
                # jointly feasible sum of siblings contributes to the parent.
                values = [walk(child, {"loop", "branch"}) for child in group]
                first = group[0]
                if len(group) == 1:
                    parts.extend(values)
                elif first["kind"] == "loop":
                    body = _sum([computed[t["children"][0]["region_id"]] for t in group])
                    parts.append(_scale(body, first))
                elif first["taken_arm"] is None:
                    x, y = (_sum([computed[t["children"][arm]["region_id"]] for t in group])
                            for arm in (0, 1))
                    parts.append(Bounds(min(x.low, y.low), max(x.high, y.high),
                                        max(x.witness, y.witness), x.unknown_loop or y.unknown_loop))
                else:
                    parts.extend(values)
            value = _sum(parts)
        elif kind == "loop":
            child, = children
            value = _scale(walk(child, {"sequence"}), node)
        else:
            left, right = (walk(child, {"sequence"}) for child in children)
            taken = node["taken_arm"]
            if taken is None:
                value = Bounds(min(left.low, right.low), max(left.high, right.high),
                               max(left.witness, right.witness), left.unknown_loop or right.unknown_loop)
            elif type(taken) is int and taken in (0, 1):
                value = (left, right)[taken]
            else:
                raise ValueError("invalid-known-conditional-arm")
        computed[region] = value
        return value

    root = walk(tree, {"root"})
    if local_costs.keys() - priced:
        raise ValueError("priced-region-has-no-control-binding")
    return root, computed


def compare_same_control(certificate, scenarios, *, require_unknown=True, require_strict_scenarios=True):
    """Require nonregression for every shared scenario and a strict witness.

    All durations are reference minus candidate. A zero loop count can tie.
    A nonempty positive modeled term is required in each scenario. The
    control abstraction is an overapproximation, without runtime reachability
    or end-to-end speedup evidence.
    """
    if certificate.get("proved") is not True or not certificate.get("control_sha256"):
        return dict(admitted=False, reason="normal-control-certificate-unavailable")
    if not scenarios:
        return dict(admitted=False, reason="no-common-priced-scenarios")
    scenario_results = {}
    priced = set(certificate.get("priced_region_ids", ()))
    if not priced or "operations" not in certificate:
        return dict(admitted=False, reason="control-priced-region-inventory-unavailable")
    nonempty = {op["region_id"] for op in certificate["operations"]
                if op["name"] not in {"scf.yield", "tt.return"}}
    for name, differences in sorted(scenarios.items()):
        if (priced - differences.keys()) & nonempty:
            return dict(admitted=False, reason="normal-region-is-unpriced")
        costs = {region: (0., 0.) for region in priced - differences.keys()}
        costs.update(differences)
        try:
            root, computed = _tree_bounds(certificate["region_tree"], costs)
        except (KeyError, ValueError, TypeError, OverflowError) as error:
            return dict(admitted=False, reason=str(error))
        if not isfinite(root.witness):
            return dict(admitted=False, reason="nonfinite-priced-visit-witness")
        # Distinguish a reachable no-work path from a zero lower bound
        # caused by an interval for work that is always executed.
        can_skip = _can_skip_changes(certificate["region_tree"], costs)
        scenario_results[name] = dict(
            change_may_be_skipped=can_skip,
            minimum_delta_ns=root.low if isfinite(root.low) else None,
            maximum_delta_ns=root.high if isfinite(root.high) else None,
            negative_unbounded=root.low == -inf, positive_unbounded=root.high == inf,
            modeled_positive_path_delta_ns=root.witness, unknown_loop=root.unknown_loop,
            negative_regions=[region for region, cost in computed.items() if cost.low < 0],
            strict_positive_regions=[region for region, cost in computed.items() if cost.witness > 0],
        )
    results = list(scenario_results.values())
    reason = None
    if any(item["negative_unbounded"] or item["minimum_delta_ns"] < 0 for item in results):
        reason = "possible-regression-under-shared-visits"
    elif require_unknown and not all(item["unknown_loop"] for item in results):
        reason = "unknown-loop-not-required"
    elif not (all if require_strict_scenarios else any)(item["modeled_positive_path_delta_ns"] > 0 for item in results):
        reason = "no-strict-benefit-in-required-service-scenarios"
    return dict(admitted=reason is None, reason=reason, policy=POLICY,
                control_sha256=certificate["control_sha256"], scenarios=scenario_results)

def _can_skip_changes(tree, prices):
    """A conservative reachability test on the paired, bound visit tree."""
    kind = tree["kind"]
    if kind in ("root", "sequence"):
        if any(x != 0 for x in prices.get(tree["region_id"], (0., 0.))):
            return False
        for group in _siblings(tree["children"]):
            first = group[0]
            if first["kind"] == "loop":
                if _visit_window(first)[0] and not all(_can_skip_changes(t["children"][0], prices) for t in group):
                    return False
            else:
                arms = (0, 1) if first["taken_arm"] is None else (first["taken_arm"],)
                if not any(all(_can_skip_changes(t["children"][side], prices) for t in group) for side in arms):
                    return False
        return True
    if kind == "loop":
        return _visit_window(tree)[0] == 0 or _can_skip_changes(tree["children"][0], prices)
    sides = (0, 1) if tree["taken_arm"] is None else (tree["taken_arm"],)
    return any(_can_skip_changes(tree["children"][side], prices) for side in sides)


def _active_margin(tree, quotes, threshold):
    """Minimum D−threshold·C over paths executing a different priced region."""
    def cost(region):
        before, after = quotes.get(region, (0., 0.))
        return before - threshold * after, before != after

    return active_minimum(tree, cost)


def active_minimum(tree, cost):
    """Minimize a signed price on paths visiting a statically changed region."""
    def least(values):
        return min((value for value in values if value is not None), default=None)

    def add(left, right):
        if left is not None and right is not None:
            return left + right
        return None

    def combine(states):
        quiet, active = 0., None
        for other_quiet, other_active in states:
            quiet, active = add(quiet, other_quiet), least((
                add(quiet, other_active), add(active, other_quiet), add(active, other_active)))
        return quiet, active

    def walk(node):
        if node["kind"] in {"root", "sequence"}:
            own, changed = cost(node["region_id"])
            state = (None, own) if changed else (own, None)
            return combine([state, *(shared(group) for group in _siblings(node["children"]))])
        return shared([node])

    def shared(group):
        node = group[0]
        if node["kind"] == "branch":
            taken = node["taken_arm"]
            states = [combine(walk(t["children"][i]) for t in group)
                      for i in ((0, 1) if taken is None else (taken,))]
            return tuple(map(least, zip(*states, strict=True)))

        low, high = _visit_window(node)
        if high == 0:
            return 0., None
        quiet, active = combine(walk(t["children"][0]) for t in group)
        if quiet is None:
            all_quiet = None if low else 0.
        elif quiet < 0:
            all_quiet = -inf if high is None else _visit_endpoint(quiet, high)
        else:
            all_quiet = _visit_endpoint(quiet, low)
        if active is None:
            return all_quiet, None
        # One changed visit is necessary. Any additional visit can independently
        # have the cheapest covered body outcome, which is conservative.
        repeat = least((quiet, active))
        count = high if repeat < 0 else max(1, low)
        extra = -inf if count is None else _visit_endpoint(repeat, count - 1)
        return all_quiet, active + extra

    return walk(tree)[1]


def _active_speedup_floor(tree, quotes, margin):
    """Find a conservative ratio for the same active domain used for admission."""
    return speedup_floor(lambda ratio: _active_margin(tree, quotes, ratio), margin)


def speedup_floor(evaluate, margin):
    """Lower bound on the strict speedup for the supplied active domain."""
    low = nextafter(margin, inf)
    initial = evaluate(low)
    if initial is None or initial < 0:
        return None
    # Refuse a zero-denominator/unbounded ratio instead of inventing a score.
    for _ in range(32):
        high = 2 * low
        if not isfinite(high):
            return None
        value = evaluate(high)
        if value is None:
            return None
        if value < 0:
            break
        low = high
    else:
        return None
    for _ in range(40):
        mid = low + (high - low) * .5
        if mid in (low, high):
            break
        if evaluate(mid) < 0:
            high = mid
        else:
            low = mid
    return low


def compare_visit_prices(certificate, estimates, minimum_speedup):
    """Apply early admission to signed prices on the ordinary shared visit tree."""
    from ...core.cost import WaveAdmission, WaveCostComparison, valid_cost

    admission = WaveAdmission(minimum_speedup)
    differences, point_quotes = {}, {}
    for name, (reference, candidate) in estimates.items():
        regions = reference.keys() | candidate.keys()
        # Every actual nonempty region was checked before projection. A missing
        # common token here has no represented work in that arm.
        points = {region: (reference.get(region, (0., 0.))[0], candidate.get(region, (0., 0.))[1])
                  for region in regions}
        if any(not isfinite(cost) or cost < 0 for costs in points.values() for cost in costs):
            return WaveCostComparison(False, False, "invalid-absolute-region-price"), {}
        point_quotes[name] = points
        differences[name] = {region: (before - after, before - after)
                             for region, (before, after) in points.items()}
    safety = compare_same_control(certificate, differences, require_unknown=False, require_strict_scenarios=False)
    safety.update(visit_control_tree=certificate["region_tree"], prices_per_logical_visit_ns=point_quotes)
    if not safety.get("admitted"):
        return WaveCostComparison(False, False, safety["reason"]), safety

    if minimum_speedup == 1.0 and any(
            p.get("minimum_delta_ns") is None or p["minimum_delta_ns"] <= 0
            for p in safety["scenarios"].values()):
        return WaveCostComparison(False, False, "unproved-strict-visit-direction"), safety

    tree = certificate["region_tree"]
    ratios = []
    details = safety["scenarios"]
    try:
        for name, quotes in sorted(point_quotes.items()):
            bounds = [_tree_bounds(tree, {key: (pair[arm], pair[arm]) for key, pair in quotes.items()})[0]
                      for arm in (0, 1)]
            before, after = bounds
            physical = details[name]
            if before.low == before.high and after.low == after.high:
                physical["fixed_quote_ns"] = (before.low, after.low)
                if before.low == after.low:
                    physical["gain_scope"] = "neutral"
                    continue
                if not (valid_cost(before.low) and valid_cost(after.low)):
                    return WaveCostComparison(False, False, "invalid-fixed-visit-price"), safety
                ratio = before.low / after.low
                if not admission.qualifies_speedup(ratio):
                    return WaveCostComparison(False, False, "below-adoption-margin"), safety
                physical["gain_scope"] = "fixed"
            else:
                minimum = _active_margin(tree, quotes, minimum_speedup)
                physical["active_margin_minimum_ns"] = minimum if minimum is not None and isfinite(minimum) else None
                if minimum is None:
                    physical["gain_scope"] = "neutral"
                    continue
                if minimum <= 0:
                    return WaveCostComparison(False, False, "below-adoption-margin-on-active-visits"), safety
                ratio = _active_speedup_floor(tree, quotes, minimum_speedup)
                if ratio is None:
                    return WaveCostComparison(False, False, "unproved-finite-active-speedup-floor"), safety
                physical["gain_scope"] = "all-active-visits"
                physical["active_speedup_floor"] = ratio
            ratios.append((name, ratio))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        return WaveCostComparison(False, False, str(error)), safety
    if not ratios:
        return WaveCostComparison(False, False, "no-strict-benefit-in-required-service-scenarios"), safety
    comparison = WaveCostComparison(True, True, None, tuple(ratios), min(ratio for _, ratio in ratios))
    return comparison, safety


def _phase_table(closure):
    if closure.get("available") is not True:
        raise ValueError("incomplete-normal-transport-pricing")
    table = {}
    for phase in closure["operations"]:
        key = phase["frequency"]["control_region"], phase["operation"], phase["read"]
        if key in table or phase.get("available") is not True or not phase.get("relative_mapping"):
            raise ValueError("incomplete-normal-transport-phase")
        table[key] = phase
    return table


def _exclusive_dot_staging(operations, phases, dot_operation):
    from collections import defaultdict

    sites = {row["operation"]: row for row in operations}
    users = defaultdict(list)
    for row in operations:
        for value in row["inputs"]:
            users[value].append(row["operation"])
    groups = defaultdict(list)
    for phase in phases.values():
        if phase["transport_kind"] == "explicit-local":
            groups[phase["dependency_group"]].append(phase)
    result = {}
    for group, entries in groups.items():
        if len(entries) != 2 or {phase["read"] for phase in entries} != {False, True}:
            raise ValueError("nonexclusive-dot-staging-group")
        write, read = sorted(entries, key=lambda phase: phase["read"])
        producer, consumer, dot = sites[write["operation"]], sites[read["operation"]], sites[dot_operation]
        descriptor, = producer["outputs"]
        value, = consumer["outputs"]
        if ((producer["name"], consumer["name"], dot["name"]) != ("ttg.local_alloc", "ttg.local_load", "tt.dot")
                or any(site["region_id"] != dot["region_id"] for site in (producer, consumer))
                or len(producer["inputs"]) != 1 or consumer["inputs"] != [descriptor]
                or users[descriptor] != [consumer["operation"]] or users[value] != [dot["operation"]]
                or value not in dot["inputs"][:2]):
            raise ValueError("dot-staging-value-escapes")
        result[group] = dot["inputs"].index(value)
    return result


def _canonical_phases(closure):
    ids = {}
    phases = []
    for phase in closure["operations"]:
        phase = dict(phase)
        for field in ("operation", "dependency_group", "physical_dependency_group"):
            if field in phase:
                operation = phase[field]
                if type(operation) is not int:
                    raise ValueError("unbound-transport-phase-operation")
                phase[field] = ids.setdefault(operation, len(ids))
        phases.append(phase)
    return phases


def bind_priced_phases(projected, normal):
    if _canonical_phases(projected) != _canonical_phases(normal):
        raise ValueError("priced-transport-phases-differ-from-normal")


def prove_normal_matrix_cost(reference, candidate, reference_normal, candidate_normal, native,
                             execution_context, certificate, *, priced_closures):
    """Limit symbolic deployment to priced and explicitly bound normal phases."""
    import hashlib
    import json

    fields = ("width", "normal_scratch_bytes", "scratch_bytes", "capacity", "graph_sha256", "logical_program_sha256")
    if any(reference.get(field) is None or reference[field] != candidate.get(field) for field in fields):
        raise ValueError("different-normal-dots-layout-domain-or-residency")
    if any(arm.get(field) is not True for arm in (reference, candidate)
           for field in ("normal_matrix_inventory_proved", "capacity_proved")):
        raise ValueError("unproved-normal-matrix-inventory-or-residency")
    if any(arm.get("legacy_shuffle_proxy_remains") for arm in (reference, candidate)):
        raise ValueError("unpriced-normal-shuffle")
    phases, dots, pressures = [], [], []
    for arm, module, priced_closure in zip((reference, candidate), (reference_normal, candidate_normal),
                                           priced_closures, strict=True):
        data = module.str_nodebug()
        identity = hashlib.sha256(data.encode()).hexdigest()
        if identity != arm["normal_sha256"]:
            raise ValueError("normal-phase-proof-candidate-hash-changed")
        matrix = json.loads(native.projected_mmac_replica_facts(module, True))
        closure = json.loads(native.analyze_current_layout_transport_closure(module, execution_context))
        if (matrix.get("input_sha256") != identity or matrix.get("complete") is not True or
                matrix.get("input_unchanged") is not True or module.str_nodebug() != data):
            raise ValueError("unbound-normal-resource-and-dot-analysis")
        dot, = matrix["dots"]
        if dot.get("available") is not True:
            raise ValueError("unpriced-normal-dot")
        dots.append(dot)
        bind_priced_phases(priced_closure, closure)
        phase_table = _phase_table(closure)
        phases.append(phase_table)
        pressure = matrix["encoded_register_pressure"]
        if not pressure["available"] or pressure["unknown_values"]:
            raise ValueError("unproved-normal-register-pressure")
        pressures.append(tuple(pressure[p] for p in ("packed_peak_words_per_thread", "unpacked_peak_words_per_thread")))
    if any(after > before for before, after in zip(*pressures, strict=True)):
        raise ValueError("higher-normal-register-pressure")
    before, after = dots
    stable = ("operation", "service", "instruction_tile", "matrix_warps_per_cta", "operand_k_width",
              "lhs_shape", "rhs_shape", "result_shape", "services_per_cta", "services_per_wave",
              "services_per_accumulator", "direct_accumulator_carry", "accumulator_elements_per_lane",
              "accumulator_producer", "independent_accumulators_per_wave")
    if before.get("service") != "bf16_f32_16x16x16" or any(before[key] != after[key] for key in stable):
        raise ValueError("changed-or-unpriced-native-matrix-service")
    old_phases, new_phases = phases
    if old_phases.keys() != new_phases.keys():
        raise ValueError("changed-normal-phase-ownership")
    staging = _exclusive_dot_staging(certificate["operations"], old_phases, before["operation"])
    if staging != _exclusive_dot_staging(certificate["operations"], new_phases, after["operation"]):
        raise ValueError("changed-normal-matrix-dependencies")
    direct = {(path["local_alloc"], path["local_load"], path["operand"], path["region_id"])
              for path in certificate["direct_dot_operand_paths"] if path["dot"] == before["operation"]}
    if not direct:
        raise ValueError("unproved-direct-global-load-to-dot-staging")
    changed = []
    ambiguous = set()
    for key, old in old_phases.items():
        new = new_phases[key]
        if old["transport_kind"] == "implicit-layout-conversion":
            ambiguous.add(key[0])
        if old == new:
            continue
        side = staging.get(old["dependency_group"])
        if (side is None or old["transport_kind"] != "explicit-local"
                or new["transport_kind"] != old["transport_kind"]
                or any(old[name] != new[name] for name in ("dependency_group", "dependency_mode", "frequency"))
                or old["dependency_mode"] != "cta-write-before-read"):
            raise ValueError("changed-normal-phase-outside-exclusive-dot-staging")
        if not any(alloc == old["dependency_group"] and operand == side and region == key[0] and
                   key[1] == (read if key[2] else alloc)
                   for alloc, read, operand, region in direct):
            raise ValueError("changed-phase-lacks-exclusive-global-load-ssa-path")
        name = ("lhs", "rhs")[side]
        prior, current = (dot["observed_operand_supply"][name] for dot in dots)
        for supply in (prior, current):
            if (supply["async_token"] or supply["mutable_memory"]
                    or supply["source_op"] != "ttg.local_load"
                    or not supply["read"]["available"] or not supply["write"]["available"]):
                raise ValueError("unpriced-or-escaping-normal-dot-supply")
        if prior["cross_wave_visibility_required"] != current["cross_wave_visibility_required"]:
            raise ValueError("changed-explicit-staging-synchronization")
        changed.append(dict(scope=key[0], operation=key[1], read=key[2], operand=side,
                            reference_bank_rounds=old["logical_bank_rounds"],
                            candidate_bank_rounds=new["logical_bank_rounds"]))
    if not changed:
        raise ValueError("no-changed-priced-normal-matrix-phase")
    for region in ambiguous:
        # When the old projected barrier can be the same as an implicit
        # conversion barrier, the ownership ambiguity must be identical.
        if (reference["region_axes"].get(region, ()) != candidate["region_axes"].get(region, ())):
            raise ValueError("unproved-synchronization-cost-in-changed-implicit-region")
    return dict(changed_explicit_phases=changed, equal_implicit_regions=sorted(ambiguous),
                register_pressure=pressures, normal_shared_bytes=reference["normal_scratch_bytes"],
                reference_normal_sha256=reference["normal_sha256"], candidate_normal_sha256=candidate["normal_sha256"])

def order_for_deployment(matrix_report, frozen, event_evidence):
    """Do not override complete event prices or proved physical regressions."""
    events = {(entry["num_warps"], entry["trial"]): entry for entry in event_evidence}
    decisions = {(entry["num_warps"], entry["trial"]): entry for entry in frozen["decisions"]}
    admitted, rejected = [], []
    for alternative in matrix_report.get("candidates", ()):
        pair = alternative.get("paired_control_cost", {})
        if pair.get("admitted") is not True:
            continue
        key = alternative["num_warps"], alternative["trial"]
        event, decision = events.get(key), decisions.get(key)
        reason = None
        if event is None or decision is None or event["comparable"] or event["blocked"]:
            reason = "complete-or-blocked-event-comparison"
        elif ((decision["comparable"] or decision["blocked"])
              and not can_refine_unpriced_resource_work(decision)):
            reason = "complete-or-hard-resource-comparison"
        if reason:
            rejected.append(dict(num_warps=key[0], trial=key[1], reason=reason))
            continue
        binding = pair["normal_cost_binding"]
        admitted.append(dict(
            num_warps=key[0], trial=key[1], materialized_input_sha256=event["materialized_input_sha256"],
            first_visible_wave_budget=event.get("first_visible_wave_budget", key[1]),
            source=POLICY, normal_projection_sha256=binding["candidate_normal_sha256"],
            baseline_normal_sha256=binding["reference_normal_sha256"], control_sha256=pair["control_sha256"]))
    # Different symbolic gains need not dominate one another. Keep a fixed
    # prefix tie break after each arm independently beats the same reference.
    admitted.sort(key=lambda entry: (entry["first_visible_wave_budget"], entry["trial"],
                                     entry["num_warps"], entry["materialized_input_sha256"]))
    return dict(policy=POLICY, admitted=admitted, rejected=rejected)

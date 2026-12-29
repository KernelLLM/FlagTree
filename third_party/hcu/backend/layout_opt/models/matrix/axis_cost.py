"""Compare the changed LDS services of an ordinary single-dot axis split."""

from itertools import product
import json
from hashlib import sha256
from math import prod


POLICY = "projected-matrix-axis-transport"
ORDER_POLICY = "fixed-default-worst-axis-time-v1"


def axis_order_evidence(reference, candidate, basis):
    """Use the worst conditional transport time against the fixed default."""
    if len(reference.scenarios_ns) < 2:
        return {}
    from ...analysis.heavy_load_order import fixed_endpoint_ratios

    before = max(value for _, value in reference.scenarios_ns)
    after = max(value for _, value in candidate.scenarios_ns)
    ratios = fixed_endpoint_ratios({"conditional-transport": before}, {"conditional-transport": after})
    if ratios is None:
        return {}
    return dict(matrix_axis_order=dict(policy=ORDER_POLICY, basis_sha256=basis,
                                      reference_worst_ns=before, candidate_worst_ns=after,
                                      worst_time_ratio=ratios["conditional-transport"]))


def _attribute(expr, name):
    return int(next(value for key, value in expr[2] if key == name).split(" ", 1)[0])


def _integer(expr, programs, first):
    kind, ty = expr[:2]
    if kind == "induction":
        return first
    if kind == "arith.constant":
        return _attribute(expr, "value")
    if kind == "tt.get_program_id":
        return programs[_attribute(expr, "axis")]
    if kind not in {"arith.addi", "arith.divsi", "arith.muli", "arith.subi"} or not ty.startswith("i"):
        return None
    left, right = (_integer(side, programs, first) for side in expr[3])
    if left is None or right is None:
        return None
    if kind == "arith.divsi":
        if left < 0 or right <= 0:
            return None
        value = left // right
    elif kind == "arith.muli":
        value = left * right
    elif kind == "arith.addi":
        value = left + right
    else:
        value = left - right
    bits = int(ty[1:])
    return value if -(1 << (bits - 1)) <= value < 1 << (bits - 1) else None


def _first_active_visit(scope, body, normal, grid):
    """Prove the first local branch using the same incoming signed bound."""
    loop, condition = scope["structured_control"]
    if (loop["region"] != body or condition["region"] != body + "/scf.for.0/0.0"
            or loop.get("exact_trips", 0) < 1 or prod(grid) > 4096):
        return False
    source, block = body.rsplit("/", 1)
    region, number = map(int, block.split("."))
    if region != 0 or number <= 0:
        return False
    incoming = [entry for entry in scope["cfg"] if entry["region"].startswith(source + "/0.")
                and number in entry["successors"]]
    if len(incoming) != 1 or incoming[0]["kind"] != "cf.cond_br" or incoming[0]["successors"].count(number) != 1:
        return False
    guard, = incoming[0]["expressions"]
    taken_false = incoming[0]["successors"][1] == number
    branch, = condition["expressions"]
    if not (taken_false and guard[0] == branch[0] == "arith.cmpi"
            and _attribute(guard, "predicate") == 5 and _attribute(branch, "predicate") == 2):
        return False
    before, cap = guard[3]
    left, minimum = branch[3]
    # On the incoming edge, before < cap. Clamping cap before both
    # comparisons is immaterial when both uses read the same SSA value.
    if minimum[0] != "arith.minsi" or cap not in minimum[3] or cap[0] not in {"tt.load", "arith.minsi"}:
        return False
    if any(token in normal.split("scf.if", 1)[0] for token in ("tt.store", "buffer_store", "atomic_", "tt.call")):
        return False
    if not _guard_and_branch_share_ssa(normal):
        return False
    alternatives = [arg for arg in minimum[3] if arg != cap]
    if len(alternatives) != 1:
        return False
    other, = alternatives
    start = loop["expressions"][0]
    for coordinates in product(*(range(extent) for extent in grid)):
        first = _integer(start, coordinates, None)
        if first is None:
            return False
        a, b, limit = (_integer(expr, coordinates, first) for expr in (before, left, other))
        if a is None or a != b or limit is None or a >= limit:
            return False
    return True


def _guard_and_branch_share_ssa(normal):
    """Require the dominating signed guard and the min to use the same scalar bound."""
    import re

    prefix = normal.split("scf.if", 1)[0]
    guard_pattern = r"(%[\w.$]+) = arith.cmpi sge, (%[\w.$]+), (%[\w.$]+) : i(?:32|64)"
    min_pattern = r"(%[\w.$]+) = arith.minsi (%[\w.$]+), (%[\w.$]+) : i(?:32|64)"
    branch_pattern = r"(%[\w.$]+) = arith.cmpi slt, (%[\w.$]+), (%[\w.$]+) : i(?:32|64)"
    branches = list(re.finditer(branch_pattern, prefix))
    if len(branches) != 1:
        return False
    branch, = branches
    bound = branch[3]
    minima = [item for item in re.finditer(min_pattern, prefix) if item[1] == bound]
    if len(minima) != 1:
        return False
    minimum, = minima
    for guard in re.finditer(guard_pattern, prefix):
        cap = guard[3]
        if (cap in (minimum[2], minimum[3]) and f"cf.cond_br {guard[1]}," in prefix
                and re.search(rf"(?m)^\s*{re.escape(cap)} = (?:tt\.load .* : !tt\.ptr<i(?:32|64)>"
                              rf"|arith\.minsi .* : i(?:32|64)\b)", prefix[:guard.start()])):
            return True
    return False


def _collective_record(plan):
    site, = plan["operations"]
    if not site["geometry_available"] or site["operation_name"] != "tt.reduce":
        raise ValueError("normal reduction geometry unavailable")
    values = site["per_invocation"]
    return (site["axis"], site["payload_and_storage_bits"],
            tuple(values[name] for name in ("collective_shared_block_sync_sites",
                                            "collective_shared_read_active_warp_issues",
                                            "collective_shared_write_active_warp_issues",
                                            "collective_shared_read_active_lane_bytes",
                                            "collective_shared_write_active_lane_bytes")))


def _counts(matrix, width):
    from ..exchange.transport_estimate import _matrix_work

    dot, = matrix["dots"]
    work = _matrix_work(dot)[1:]
    if work[0] != work[1] or dot["warps_per_cta"] != width:
        raise ValueError("axis split changed matrix replicas or width")
    paths, = matrix["operand_paths"]
    if (paths["loop_depth"] != 1 or paths["lhs"]["terminal_kind"] != "explicit-local-load"
            or paths["rhs"]["terminal_kind"] not in {"tt.load", "hcug.buffer_load"}
            or paths["consumer"]["store_payload_paths"] != ["reduce-then-convert"]):
        raise ValueError("operand or reduction chain is outside the axis comparison")
    if any(arm["chain"][0]["operation"] != "tt.fp_to_fp" for arm in (paths["lhs"], paths["rhs"])):
        raise ValueError("normal paired operand conversion is unavailable")
    return (
        (dot["service"], dot["lhs_shape"], dot["rhs_shape"], dot["result_shape"],
         dot["instruction_tile"], dot["operand_k_width"], work),
        width * (dot["lhs_elements_per_lane"] + dot["rhs_elements_per_lane"]),
    )


def _inspect(row, options, grid, width, native, normal, measure_shared, profile):
    from ...core.identity import digest
    from ..exchange.transport_estimate import scoped_transport

    if normal is None or not normal.verify() or normal.get_int_attr("ttg.num-warps") != width:
        raise ValueError("ordinary normal axis candidate unavailable")
    text = normal.str_nodebug()
    identity = digest(text)
    context = options.layout_execution_context
    matrix = json.loads(native.projected_mmac_replica_facts(normal, True))
    transport = json.loads(native.analyze_current_layout_transport_closure(normal, context))
    collective = json.loads(native.analyze_current_layout_collective_facts(normal, context))
    shared = measure_shared(normal)
    if (matrix.get("input_sha256") != identity or matrix.get("input_unchanged") is not True
            or matrix.get("complete") is not True or transport.get("available") is not True
            or normal.str_nodebug() != text or type(shared) is not int or shared < 0):
        raise ValueError("unbound normal axis evidence")
    pressure = matrix["encoded_register_pressure"]
    if not pressure["available"] or pressure["unknown_values"]:
        raise ValueError("missing normal register pressure")
    if width != profile["partitions"]:
        raise ValueError("axis comparison needs a full set of runnable issue partitions")
    pricing = scoped_transport(transport, profile, width, shared)
    scope = transport["scoped_work"]
    loop, condition = scope["structured_control"]
    if ((loop["kind"], condition["kind"]) != ("scf.for", "scf.if")
            or type(loop.get("exact_trips")) is not int or loop["exact_trips"] < 1):
        raise ValueError("normal axis path lacks one bounded conditional loop")
    outer = loop["region"]
    inner = condition["region"] + "/scf.if.0/0.0"
    dot, = scope["matrix"]["dots"]
    if set(pricing) != {outer, inner} or dot["control_region"] != inner:
        raise ValueError("transport work is outside the matched conditional region")
    if len(pricing[outer]) != 1 or len(pricing[inner]) != 2:
        raise ValueError("normal axis needs matched input and output transport")
    axis, payload, reduction = _collective_record(collective)
    sig, cast_groups = _counts(matrix, width)
    pointwise = tuple((site["site"], site["operation"], site["shape"], site["loop_depth"],
                       site["physical_wave_register_service_groups"])
                      for site in matrix["valu_replica_sites"] if site["available"])
    if any(not site["available"] for site in matrix["valu_replica_sites"]):
        raise ValueError("normal pointwise ownership unavailable")
    # Compare one-time and repeated service independently; charge the
    # synchronization sites that the transport routes do not already cover.
    rate = profile["parameters"]["barrier_latency"]
    fixed = tuple(sum(s["bounds"][i]["dependency_ns"] for s in pricing[outer]) for i in (0, 1))
    repeated = tuple(sum(s["bounds"][i]["dependency_ns"] for s in pricing[inner]) + reduction[0] * rate for i in (0, 1))
    try:
        min_visits = int(_first_active_visit(scope, outer, text, grid))
    except (IndexError, KeyError, StopIteration, TypeError, ValueError):
        min_visits = 0
    return dict(num_warps=width, trial=row["trial"], normal_sha256=identity, shared_bytes=shared, control=(
        scope["cfg"], scope["structured_control"]), dot=sig, cast_groups_per_visit=cast_groups,
        pointwise=pointwise, pressure=(pressure["packed_peak_words_per_thread"],
                                      pressure["unpacked_peak_words_per_thread"]),
        max_visits=loop["exact_trips"], min_visits=min_visits, reduction=(axis, payload, reduction),
        fixed_transport_ns=fixed, repeated_transport_and_sync_ns=repeated)


def _added_pointwise_cost(old, new, payload, wave_size):
    """Charge positive changes at the slowest published rate for the operation."""
    if [item[:-1] for item in old] != [item[:-1] for item in new]:
        raise ValueError("normal pointwise operation inventories differ")
    rates = json.loads(payload)["semantic_services"]
    extra = [0., 0.]
    for before, after in zip(old, new, strict=True):
        added = after[-1] - before[-1]
        if added <= 0:
            continue
        _, op, _, depth, _ = before
        typed = [r["rate_elements_per_ns_cu"] for name, r in rates.items() if name.startswith(op + "|tensor:")]
        if not typed or min(typed) <= 0 or depth not in (0, 1):
            raise ValueError("larger pointwise service has no published price")
        extra[depth] += added * wave_size / min(typed)
    return extra


def _broadcast_peaks(pressure):
    """Count a register-local broadcast by its source, once per live alias."""
    if (not pressure.get("available") or pressure["unknown_values"]
            or pressure.get("allocation_site_schema") != "normal-ssa-allocation-sites-v1"):
        raise ValueError("unavailable broadcast live ranges")
    values = {v["value"]: v for v in pressure["footprints"]}
    widths = {i: (v["packed_words"], v["unpacked_words"]) for i, v in values.items()}
    for site in pressure["allocation_sites"]:
        if site["name"] != "tt.broadcast":
            continue
        source, = site["reads"]
        result, = site["writes"]
        a, b = values[source], values[result]
        if (a["alias_group"] == b["alias_group"] and a["element_bits"] == b["element_bits"]
                and b["definition_operation"] == site["operation"]):
            widths[result] = widths[source]
    peaks = [0, 0]
    for point in pressure["live_points"]:
        groups = {}
        for value in point["live_values"]:
            group = values[value]["alias_group"]
            groups[group] = tuple(map(max, groups.get(group, (0, 0)), widths[value]))
        for i in (0, 1):
            peaks[i] = max(peaks[i], sum(words[i] for words in groups.values()))
    if min(peaks) <= 0:
        raise ValueError("empty broadcast live ranges")
    return tuple(peaks)


def _axis_supply(normal, item, native, profile):
    """Bound supply by CTA occupancy and the per-lane spill boundary."""
    from ...core.identity import digest
    from ..matrix_pressure import VGPRS_PER_LANE
    from ...scheduling.issue_supply import supply

    if normal is None or not normal.verify():
        raise ValueError("missing normal pressure input")
    facts = json.loads(native.projected_mmac_replica_facts(normal, True, True))
    if (profile["target"] != "gfx936" or facts.get("input_unchanged") is not True
            or facts.get("input_sha256") != item["normal_sha256"]
            or digest(normal.str_nodebug()) != item["normal_sha256"]):
        raise ValueError("unbound broadcast pressure")
    packed, unpacked = _broadcast_peaks(facts["encoded_register_pressure"])
    if packed >= item["pressure"][0]:
        raise ValueError("no broadcast contribution to packed pressure")
    if packed > VGPRS_PER_LANE:
        raise ValueError("packed values exceed register capacity")
    early = dict(num_warps=item["num_warps"], pressure_available=True,
                 packed_words_per_thread=packed, unpacked_words_per_thread=unpacked,
                 shared_candidates={"normal": item["shared_bytes"]})
    caps = profile["caps"]
    groups = (caps["max_ctas_per_cu"],)
    resident = supply(early, caps, groups, profile["partitions"])
    waves = tuple(resident[mode, "normal", groups[0]][1] for mode in ("packed", "unpacked"))
    if min(waves) <= 0:
        raise ValueError("no projected resident waves")
    return dict(pressure=(packed, unpacked), resident_waves=waves)


def _preserves_supply(reference, candidate):
    return (candidate["pressure"][1] <= reference["pressure"][1]
            and all(a <= b for a, b in zip(reference["resident_waves"], candidate["resident_waves"], strict=True)))


def compare_pool(baseline, rows, options, grid, native, load_normal, measure_shared):
    from ..exchange.transport_estimate import physical_profile
    from ...core.evidence import comparison_evidence
    from ...core.cost import DEFAULT_ADMISSION, DIRECTION_ADMISSION, WaveCost

    report = dict(policy=POLICY, admission=[], scores=[])
    width = baseline["num_warps"]
    profile = physical_profile(options)
    try:
        old = _inspect(baseline, options, grid, width, native, load_normal(baseline), measure_shared, profile)
    except (KeyError, OSError, RuntimeError, StopIteration, TypeError, ValueError) as error:
        return dict(report, rejected=str(error))
    report["reference"] = old
    counts = sorted({old["min_visits"], old["max_visits"]})

    def scenario(item, endpoint, fixed_extra=0., repeated_extra=0.):
        return WaveCost(POLICY, tuple((f"entered-cta/{n}-visits",
            item["fixed_transport_ns"][endpoint] + fixed_extra
            + n * (item["repeated_transport_and_sync_ns"][endpoint] + repeated_extra))
            for n in counts))

    reference = scenario(old, 0)
    reference_supply = None
    # The normal default and the proof bind the entire cohort. No candidate
    # or search budget participates in the basis or its normalization.
    basis = sha256(json.dumps(dict(
        policy=ORDER_POLICY, reference_normal_sha256=old["normal_sha256"], grid=grid,
        context=options.layout_execution_context, control=old["control"], dot=old["dot"],
        profile=options.layout_analytic_resource_fallback_profile,
        scenarios=reference.scenarios_ns), sort_keys=True).encode()).hexdigest()
    for row in rows:
        if row["num_warps"] != width:
            continue
        score = dict(num_warps=width, trial=row["trial"])
        report["scores"].append(score)
        try:
            new = _inspect(row, options, grid, width, native, load_normal(row), measure_shared, profile)
            score.update(new)
            for name in ("dot", "control", "min_visits", "max_visits"):
                if old[name] != new[name]:
                    raise ValueError(f"normal axis candidate changes {name}")
            if (new["shared_bytes"] > old["shared_bytes"]
                    or max(old["shared_bytes"], new["shared_bytes"]) > profile["caps"]["shared_bytes_per_cu"]
                    or new["pressure"][1] > old["pressure"][1]):
                raise ValueError("normal axis candidate reduces static shared/register supply")
            if (old["reduction"][:2] != new["reduction"][:2]
                    or any(b > a for a, b in zip(old["reduction"][2], new["reduction"][2], strict=True))
                    or new["reduction"][2] == old["reduction"][2]):
                raise ValueError("no physical reduction-service decrease")
            if new["cast_groups_per_visit"] > old["cast_groups_per_visit"]:
                raise ValueError("conditional operand conversion service increases")
            if new["pressure"][0] > old["pressure"][0]:
                # Only revisit a disagreement between packing estimates. Require
                # no new packed spill, no larger unpacked peak and no loss of
                # projected waves in either scenario, before pricing transport.
                if reference_supply is None:
                    reference_supply = _axis_supply(load_normal(baseline), old, native, profile)
                candidate_supply = _axis_supply(load_normal(row), new, native, profile)
                score["broadcast_supply"] = dict(reference=reference_supply, candidate=candidate_supply)
                if not _preserves_supply(reference_supply, candidate_supply):
                    raise ValueError("normal axis candidate reduces register supply")
            added_fixed, added_repeated = _added_pointwise_cost(
                old["pointwise"], new["pointwise"], options.layout_analytic_resource_fallback_profile,
                profile["caps"]["wave_size"])
            # Report the zero-visit counterfactual even when an entered CTA
            # proves an initial execution. No measured branch weights are used.
            score["zero_visit_transport"] = [old["fixed_transport_ns"][0], new["fixed_transport_ns"][1]]
            score["added_pointwise_model_ns"] = [added_fixed, added_repeated]
            alternative = scenario(new, 1, added_fixed, added_repeated)
            rule = DIRECTION_ADMISSION if baseline.get("physical_input_sha256") else DEFAULT_ADMISSION
            price = rule.compare(reference, alternative)
            score.update(scenario_scope="changed LDS and CTA synchronization; conditional native work guards",
                         conditional_transport_minimum_speedup=price.minimum_speedup, rejection=price.reason)
            if price.qualifies:
                report["admission"].append(comparison_evidence(
                    row, POLICY, price, normal_projection_sha256=new["normal_sha256"],
                    **axis_order_evidence(reference, alternative, basis)))
        except (KeyError, OSError, RuntimeError, StopIteration, TypeError, ValueError) as error:
            score["rejection"] = str(error)
    return report

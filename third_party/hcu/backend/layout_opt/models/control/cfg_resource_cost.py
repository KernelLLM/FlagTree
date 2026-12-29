"""Compare same-source terminal branch paths without a guessed CTA mix."""
from hashlib import sha256
import json
from math import isclose, isfinite

from ...scheduling.issue_envelope import shared_traffic_curves
from ...analysis.source_visits import map_normal_visits, observe_source_visits, pair_visit_mappings
from ...core.cost import has_aggregate_execution
from ...core.identity import physical_input_identity
from ...scheduling.issue_supply import UNPRICED, demand_increases, freeze_native_supply


_WAVE_FIELDS = ("per_cta", "eight_trip_per_cta", "repeated_read_bytes_per_cta",
                "eight_trip_repeated_read_bytes_per_cta")


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _wave(score):
    return {name: score[name] for name in _WAVE_FIELDS} | dict(
        exposure=score["wave_exposure"], nominal_ns=score["service_demand_ns"],
        eight_trip_ns=score["eight_trip_demand_ns"])


def _same_mixed_service(before, after, grid, profile):
    """Preserve each service plane under any common convex mix in this model."""
    for path in ("true", "false"):
        reference, candidate = before[path], after[path]
        if any(demand_increases(reference[stage], candidate[stage])
               for stage in ("per_cta", "eight_trip_per_cta")):
            return "per-CTA-proved-path-demand-increases"
        curves = shared_traffic_curves({0: _wave(reference), 1: _wave(candidate)}, grid, profile)
        for old, new in zip(curves[0], curves[1], strict=True):
            for a, b in zip(old, new, strict=True):
                for x, y in ((0., 0.), (0., 1.), (1., 0.), (1., 1.)):
                    lhs, rhs = a[0] * x + a[1] * y + a[2], b[0] * x + b[1] * y + b[2]
                    if not isfinite(lhs) or not isfinite(rhs):
                        return "unavailable-proved-path-service-plane"
                    if rhs > lhs and not isclose(rhs, lhs, rel_tol=1e-12, abs_tol=1e-9):
                        return "proved-path-service-plane-increases"
    return None


def _bound_arm(native, module, row, options, grid, visit):
    context = options.layout_execution_context
    payload = options.layout_analytic_resource_fallback_profile
    before = module.str_nodebug()
    sha = _digest(before)
    if sha != physical_input_identity(row):
        raise ValueError("CFG materialization changed before resource pricing")
    if "physical_input_sha256" in row:
        has_explicit_lds = False

        def visit_op(op):
            nonlocal has_explicit_lds
            name = op.get_name()
            if (name.startswith(("ttg.local_", "ttg.async_", "hcug.local_", "hcug.async_"))
                    or name in ("hcug.buffer_load_to_local", "hcug.matrix_load_to_local")):
                has_explicit_lds = True

        module.walk(visit_op)
        if has_explicit_lds:
            raise ValueError("Normal CFG resource pricing lacks explicit LDS path costs")
    mapping = map_normal_visits(visit, module, native, context, source_sha256=visit["source_sha256"],
                                arm_id=f"resource-W{row['num_warps']}/t{row['trial']}")
    shared = mapping.get("shared_controls", ())
    if (not mapping.get("proved") or mapping.get("normal_sha256") != sha or mapping.get("private_attachments")
            or len(shared) != 1 or shared[0]["kind"] != "branch" or shared[0]["count"] is not None):
        raise ValueError("unproved common resource CFG control")
    result = json.loads(native.early_cfg_path_service_demand(module, context, payload, grid))
    if not result.get("available"):
        raise ValueError(result.get("failure") or result.get("reason") or "missing native CFG path service")
    if (result["input_sha256"] != sha or result["execution_context_sha256"] != _digest(context)
            or ("physical_input_sha256" in row and result.get("profile_payload_sha256") != _digest(payload))
            or module.str_nodebug() != before):
        raise ValueError("unbound native CFG path service")
    guard = result["guard"]
    for region, token in (("entry_region", "source/entry"), ("true_region", "source/entry/0/0"),
                          ("false_region", "source/entry/0/1")):
        if mapping["region_map"].get(guard[region]) != [{"token": token, "multiplier": 1}]:
            raise ValueError("native CFG path disagrees with shared source visits")
    paths = result["paths"]
    if (type(guard["active_arm"]) is not bool or set(paths) != {"true", "false"}
            or any(not has_aggregate_execution(path) or path.get("profile_payload_sha256") != _digest(payload)
                   or path.get("execution_context_sha256") != _digest(context)
                   or path["per_cta"] != path["eight_trip_per_cta"]
                   or path["repeated_read_bytes_per_cta"] != path["eight_trip_repeated_read_bytes_per_cta"]
                   or path["service_demand_ns"] != path["eight_trip_demand_ns"]
                   or any(item in path.get("assumptions", ()) for item in UNPRICED) for path in paths.values())):
        raise ValueError("unavailable prices on a shared resource CFG path")
    return mapping, {name: path | {"input_sha256": sha} for name, path in paths.items()}, str(guard["active_arm"]).lower()


def try_cfg_resource_supply(source, lineage, baseline, rows, options, grid, native, load, inspect, profile,
                            minimum_speedup):
    if (source is None or not lineage or lineage.get("layout_only") is not True
            or not hasattr(native, "early_cfg_path_service_demand")):
        return None
    try:
        visit = observe_source_visits(source, native, options.layout_execution_context,
                                      source_sha256=lineage["source_sha256"])
        children = visit["source_tree"]["children"]
        if (len(children) != 1 or children[0]["kind"] != "branch" or children[0]["taken_arm"] is not None
                or any(child["children"] for child in children[0]["children"])):
            return None
        reference, before, active = _bound_arm(native, load(baseline), baseline, options, grid, visit)
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return None, {"reason": str(error)}
    seed = baseline["num_warps"], baseline["trial"]
    admitted_inputs = {seed: before[active]}
    controls, rejected = {}, []
    for row in rows:
        key = row["num_warps"], row["trial"]
        if key == seed or row.get("failure") == "candidate changed logical shapes, types, attributes or SSA":
            continue
        try:
            alternative, after, candidate_active = _bound_arm(native, load(row), row, options, grid, visit)
            if active != candidate_active:
                raise ValueError("CFG active-arm polarity changed")
            paired = pair_visit_mappings(reference, alternative)
            if reason := _same_mixed_service(before, after, grid, profile):
                raise ValueError(reason)
            admitted_inputs[key] = after[active]
            controls[key] = paired["control_sha256"]
        except (KeyError, OSError, RuntimeError, TypeError, ValueError, ArithmeticError) as error:
            rejected.append(dict(key=key, reason=str(error)))
    if not controls:
        return None, dict(rejected=rejected)
    branches = [dict(num_warps=warps, report={"trials": [dict(trial=trial, ir_legal=True, structural_score=path)]})
                for (warps, trial), path in admitted_inputs.items()]
    try:
        picks, evidence = freeze_native_supply(
            branches, seed[0], grid, profile, inspect, shared_traffic=True, admit_physical_ties=True,
            minimum_nominal_speedup=minimum_speedup, retain_admission=True, reference_trial=seed[1])
    except (KeyError, OSError, RuntimeError, TypeError, ValueError, ArithmeticError) as error:
        return None, dict(reason=str(error), rejected=rejected)
    policy = "traffic-tie-issue"
    details = evidence[policy]
    for record in details.get("candidate_admission", ()):
        key = record["num_warps"], record["trial"]
        record["shared_branch_control_sha256"] = controls[key]
        if "physical_input_sha256" in baseline:
            record["baseline_physical_input_sha256"] = before[active]["input_sha256"]
            record["physical_input_sha256"] = admitted_inputs[key]["input_sha256"]
        for name in ("reference_scenarios_ns", "candidate_scenarios_ns"):
            record[name] = [("shared-active/fixed-path", amount) for point, amount in record[name]
                            if point == "nominal"]
    details["shared_control_paths"] = dict(active_arm=active, rejected=rejected, policy="shared-terminal-cfg-paths-v1")
    return picks[policy], details

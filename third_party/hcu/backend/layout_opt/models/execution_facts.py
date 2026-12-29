"""Execution facts from the retained C3/E1 normal-layout proofs.

The provider's historical proposal is deliberately ignored. Shape, control,
memory identity and isolated regional span facts belong to each frozen layout
and can be retained even if a legacy whole-kernel estimate is unavailable.
"""
import json
import math

from ..core.contributions import Contribution
from ..core.identity import candidate_key, digest
from ..core.profiles import UNIFIED_POLICIES, UNIFIED_V1


MODE = UNIFIED_V1
ACTIVITY_SCENARIOS = ("empty", "sparse", "nominal", "dense", "stress")


def verified_normal_identity(module, row):
    """Identity used by the frozen normal pool, including descriptor ABI."""
    if module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != row["num_warps"]:
        raise ValueError("invalid retained normal TTGIR")
    abi = json.dumps(module.get_tensordesc_metadata(), sort_keys=True, separators=(",", ":"))
    normal = digest(abi + "\n" + module.str_nodebug())
    expected = row.get("normal_ttgir_sha256")
    if expected is not None and normal != expected:
        raise ValueError("retained normal TTGIR identity changed")
    return normal


def dynamic_activity_facts(projection):
    """Native physical activity sensitivities, with no probability or time."""
    if not projection:
        return None
    if projection.get("identity_unavailable"):
        raise ValueError(projection["identity_unavailable"])
    work = projection.get("work", {})
    if (work.get("schema") != "hcu-early-dynamic-control-v1"
            or work.get("runtime_tensor_contents_used") is not False
            or work.get("scenarios_are_exhaustive") is not False):
        return None

    def count(value):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("invalid native physical activity count")
        return value

    masked = []
    seen = set()
    for item in work.get("memory_operations", ()):
        operation = item["operation"]
        if type(operation) is not int or operation < 0 or operation in seen:
            raise ValueError("dynamic activity operation identity is invalid or repeated")
        seen.add(operation)
        known = count(item["known_active_element_slots"])
        possible = count(item["potential_active_element_slots"])
        packets = count(item["possible_issued_wave_packets"])
        if known > possible:
            raise ValueError("contradictory native mask activity range")
        slots, requests, nonempty = (
            [count(value) for value in item[field]] for field in (
                "active_element_slots_by_scenario", "request_element_slots_by_scenario",
                "nonempty_wave_packets_by_scenario"))
        activity = {}
        for name, active, request, used_packets in zip(ACTIVITY_SCENARIOS, slots, requests, nonempty, strict=True):
            if not known <= active <= possible or request > active or used_packets > packets:
                raise ValueError("native mask sensitivity exceeds its proved range")
            activity[name] = dict(active_element_slots=active, request_element_slots=request,
                                  nonempty_wave_packets=used_packets)
        masked.append(dict(operation=operation, kind=item["kind"],
                           data_dependent_address=item["data_dependent_address"],
                           known_active_element_slots=known, potential_active_element_slots=possible,
                           possible_issued_wave_packets=packets, scenarios=activity))
    physical_fields = ("vmem_wave_packets", "global_payload_bytes", "lds_bytes", "shuffle_bytes",
                       "barriers", "opaque_segment_request_upper_by_scenario_slots")
    physical = {name: {field: count(row[field]) for field in physical_fields if field in row}
                for name, row in work.get("scenarios", {}).items()}
    if any(name not in ACTIVITY_SCENARIOS for name in physical):
        raise ValueError("unrecognized native mask sensitivity")
    result = dict(schema=work["schema"], memory_operations=masked,
                exact_loops=work.get("exact_loops", ()), dynamic_loops=work.get("loops", ()),
                unresolved_loops=work.get("unresolved_loops", ()), physical_per_cta_scenarios=physical,
                ready_issue_waves_ctas=projection.get("ready_issue_waves_ctas", {}),
                unmodeled_control=work.get("unmodeled_control"),
                unprojected_data_mask=work.get("unprojected_data_mask"),
                has_opaque_addresses=work.get("has_opaque_addresses"),
                unpriced_dynamic_atomics=work.get("unpriced_dynamic_atomics"),
                proof_gaps=projection.get("unavailable", ()),
                scenarios_are_exhaustive=False, branch_probabilities_used=False,
                runtime_contents_used=False)
    if provenance := projection.get("projection_provenance"):
        if (provenance.get("input_sha256") != projection.get("input_sha256")
                or provenance.get("facts_only") is not True
                or provenance.get("whole_kernel_price_used") is not False
                or (provenance.get("aggregate_execution_available") is False and physical)):
            raise ValueError("inconsistent native C4 activity provenance")
        result["projection_provenance"] = provenance
    return result


def frozen_members(baseline, rows):
    """One verified candidate row per frozen key, including the baseline."""
    gathered = {candidate_key(baseline): baseline}
    for row in rows:
        key = candidate_key(row)
        if key not in gathered:
            gathered[key] = row
            continue
        known = gathered[key]
        for field in ("input_sha256", "materialized_input_sha256", "normal_ttgir_sha256"):
            if field in known and field in row and known[field] != row[field]:
                raise ValueError(f"conflicting frozen execution identity: {field}")
        gathered[key] = row | known
    return tuple(gathered.values())


def projected_members(baseline, rows, dynamic_report):
    """The baseline receipt is bound by the dynamic report's frozen caller."""
    dynamic_report = dynamic_report or {}
    projected = {candidate_key(baseline): dynamic_report.get("baseline")}
    projected.update((candidate_key(row), row) for row in dynamic_report.get("candidates", ())
                     if candidate_key(row) != candidate_key(baseline))
    for row in frozen_members(baseline, rows):
        key = candidate_key(row)
        projection = projected.get(key)
        if projection is not None:
            source_hash = projection.get("input_sha256")
            if ((source_hash is not None or key != candidate_key(baseline)) and
                    source_hash != row.get("input_sha256")):
                projection = dict(identity_unavailable="dynamic projection input differs from frozen candidate")
        yield row, projection


def execution_fact_mode(options):
    """Only the explicit unified policy enables extra fact extraction."""
    payload = getattr(options, "layout_analytic_profile", None)
    if not payload:
        return False
    try:
        profile = json.loads(payload) if isinstance(payload, str) else payload
    except (TypeError, ValueError):
        return False
    return isinstance(profile, dict) and profile.get("layout_opt_policy") in UNIFIED_POLICIES


def _identity(key, normal_sha, frozen):
    if key not in frozen:
        raise ValueError("execution fact does not belong to a frozen candidate")
    if (not isinstance(normal_sha, str) or len(normal_sha) != 64
            or any(c not in "0123456789abcdef" for c in normal_sha)):
        raise ValueError("missing verified normal layout identity")
    row = frozen[key]
    expected = row.get("normal_ttgir_sha256")
    ordinary = row.get("ordinary_event_binding", {})
    if expected is None and isinstance(ordinary, dict):
        expected = ordinary.get("normal_with_abi_sha256")
    if expected is not None and normal_sha != expected:
        raise ValueError("execution fact normal identity differs from the frozen candidate")
    return normal_sha


def _grid_contributions(evidence, frozen):
    result = []
    for row in evidence.get("scores", ()):
        facts = row.get("execution_facts")
        if not facts or not facts.get("predicates"):
            continue
        key = (row["w"], row["t"])
        normal = _identity(key, row["normal"], frozen)
        if facts.get("normal_sha256") != normal:
            raise ValueError("grid predicate facts refer to another normal layout")
        result.append(Contribution(key=key, kind="fact", scope="grid-predicate:bound-launch",
            normal_sha=normal, coverage=("grid-predicates",), facts=facts,
            limitations=("existing typed textual interval proof within this bound launch",
                         "predicate values do not establish backend compare elimination",
                         "specialized scoring-copy time is diagnostic only")))
    return result


def _keyed_contributions(evidence, frozen):
    result = []
    for row in evidence.get("candidates", ()):
        facts = row.get("execution_facts")
        if not facts:
            continue
        key = (row["w"], row["t"])
        normal = _identity(key, row["normal_sha256"], frozen)
        if facts.get("normal_sha256") != normal:
            raise ValueError("keyed work facts refer to another normal layout")
        result.append(Contribution(key=key, kind="fact", scope="keyed-workload:runtime-tile-gates",
            normal_sha=normal,
            coverage=("padded-row-gate", "runtime-key-sentinel", "row-validity", "keyed-dot"),
            facts=facts,
            limitations=("runtime padded limit and key/row values are unresolved",
                         "route capacity does not establish valid routed rows",
                         "balanced or independent-uniform key distribution is diagnostic only",
                         "keyed weight byte reuse requires valid key and storage assumptions")))
    return result


def _span_contributions(evidence, reference, frozen):
    result = []
    baseline = evidence.get("baseline")
    candidates = [(reference, baseline)] if isinstance(baseline, dict) else []
    candidates.extend((candidate_key(row), row) for row in evidence.get("scores", ()))
    for key, row in candidates:
        facts = row.get("execution_facts")
        if not facts:
            continue
        normal = _identity(key, row["normal_and_abi_sha256"], frozen)
        if facts.get("normal_sha256") != normal:
            raise ValueError("loop operand facts refer to another normal layout")
        unpriced = dict(facts, dots=[{key: value for key, value in dot.items()
            if key not in ("profile_component_span_ns", "matrix_ns_per_wave", "isolated_read_spans")}
            for dot in facts.get("dots", ())])
        result.append(Contribution(key=key, kind="fact", scope="loop-operand-span:verified-loop",
            normal_sha=normal, coverage=("loop-matrix-operands",), facts=unpriced,
            limitations=("reaching LDS versions verified against native packets and loop frequency",
                         "local cast chains remain explicit work",
                         "no assertion of full steady-state overlap")))
        for dot in facts.get("dots", ()):
            span = dot.get("profile_component_span_ns")
            if type(span) not in (int, float) or not math.isfinite(span) or span <= 0:
                continue
            ordinal = dot["loop_dot_ordinal"]
            scope = f"loop-operand-span:dot-{ordinal}-one-invocation"
            read_ids = sorted({operand["read_operation"] for operand in dot["operands"]})
            regions = [f"loop-dot-{ordinal}"] + [f"normal-lds-read-{read}" for read in read_ids]
            result.append(Contribution(key=key, kind="bound", scope=scope, normal_sha=normal,
                coverage=tuple(regions), facts={"dot": dot,
                                               "exact_loop_trips": facts["exact_loop_trips"]},
                scenarios=(("profile-isolated-component-max", span),),
                limitations=("per-invocation model lower bound under current constituent prices",
                             "excludes cast and other non-owned work",
                             "not a whole-loop or whole-kernel duration",
                             "inter-iteration and resource overlap remain unproved")))
    return result


def _projected_activity_contributions(evidence, frozen):
    result = []
    for row in evidence.get("candidates", ()):
        facts = row.get("execution_facts")
        if not facts:
            continue
        key = candidate_key(row)
        if key not in frozen or facts.get("input_sha256") != frozen[key].get("input_sha256"):
            raise ValueError("activity facts differ from the frozen scoring projection")
        normal = row.get("normal_sha256")
        if normal is not None:
            normal = _identity(key, normal, frozen)
            if facts.get("normal_sha256") != normal:
                raise ValueError("one-wave read geometry differs from the frozen normal layout")
        result.append(Contribution(key=key, kind="fact", scope="masked-mean:native-mask-activity",
            normal_sha=normal, coverage=("dynamic-mask-activity",), facts=facts,
            limitations=("native per-site physical activity and request slots, not DRAM transactions",
                         "five sensitivity populations are not a probability distribution",
                         "one-wave read geometry is conditional on matching blocked/slice ownership")))
    return result


def _atomic_contributions(evidence, frozen):
    result = []
    for row in evidence.get("candidates", ()):
        facts = row.get("execution_facts")
        if not facts:
            continue
        key = candidate_key(row)
        normal = _identity(key, row["normal_sha256"], frozen)
        if facts.get("normal_sha256") != normal or facts.get("input_sha256") != frozen[key].get("input_sha256"):
            raise ValueError("atomic facts do not identify the frozen layout")
        result.append(Contribution(key=key, kind="fact", scope="atomic-exchange:validated-return-use",
            normal_sha=normal, coverage=("atomic-return-address-and-predicate",), facts=facts,
            limitations=("static predicate ancestor conversions counted once per IR operation",
                         "loop placement of each conversion is distinct from store placement",
                         "atomic contention, runtime key/address collisions and actual visits remain unknown",
                         "no exchange element count is treated as a memory transaction or latency")))
    return result


def _matrix_contributions(evidence, frozen):
    result = []
    for row in evidence.get("candidates", ()):
        facts = row.get("execution_facts")
        if not facts:
            continue
        key = candidate_key(row)
        normal = _identity(key, row["normal_sha256"], frozen)
        if (facts.get("normal_sha256") != normal or
                facts.get("materialized_input_sha256") != frozen[key].get("materialized_input_sha256")):
            raise ValueError("matrix resource facts differ from frozen normal and ordinary layouts")
        result.append(Contribution(key=key, kind="fact", scope="matrix-pressure:projected-resource-geometry",
            normal_sha=normal, coverage=("encoded-matrix-ownership", "ssa-register-pressure", "projected-shared"),
            facts=facts, limitations=("SSA live words are not final VGPR allocation or spill traffic",
                "packed and unpacked pressure are separate hypotheses",
                "CTA group residency assumes simultaneous projected allocations",
                "matrix replicas and missing resource proof remain explicit")))
        violations = facts.get("hard_launch_capacity_violations", ())
        if violations:
            result.append(Contribution(key=key, kind="constraint", scope="matrix-pressure:hardware-launch-capacity",
                normal_sha=normal, coverage=("physical-launch-capacity",),
                facts=dict(violations=violations, hardware_scope=facts["hardware_scope"]),
                limitations=("hardware wave/thread limit for one CTA, no timing assertion",)))
    return result


def contributions(name, evidence, reference, rows):
    """Bind every independently extracted fact to the corresponding frozen row."""
    if name not in ("grid_predicate_direction", "keyed_workload", "loop_operand_span",
                    "masked_mean", "atomic_exchange", "matrix_pressure"):
        return []
    frozen = {candidate_key(row): row for row in rows}
    if len(frozen) != len(rows) or reference not in frozen:
        raise ValueError("execution-fact provider requires one frozen default and unique layout keys")
    if name == "grid_predicate_direction":
        return _grid_contributions(evidence, frozen)
    if name == "keyed_workload":
        return _keyed_contributions(evidence, frozen)
    if name == "loop_operand_span":
        return _span_contributions(evidence, reference, frozen)
    if name == "masked_mean":
        return _projected_activity_contributions(evidence, frozen)
    if name == "atomic_exchange":
        return _atomic_contributions(evidence, frozen)
    return _matrix_contributions(evidence, frozen)

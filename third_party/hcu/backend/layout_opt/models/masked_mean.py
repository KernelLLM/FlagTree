"""Opt-in mean masked service and one-wave layout tie-break on current TTGIR."""

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite, lcm, prod
import re

from ..config.presets import policy_setting
from ..registry import MODELS
from ..core.cost import DEFAULT_ADMISSION
from .execution_facts import dynamic_activity_facts, projected_members, verified_normal_identity


ENVIRONMENT = MODELS["masked_mean"].setting
POLICY = "projected-masked-mean-read-layout-v2"
WITHIN_WIDTH_MARGIN = 0.01
SCENARIO_WEIGHTS = (("sparse", 0.25), ("nominal", 0.5), ("dense", 0.25))
TOLERATED_REJECTIONS = {
    "dynamic service reduces issue or resident supply",
    "loop sensitivity does not cover the proved range",
}


def selected_policy():
    return POLICY if policy_setting(ENVIRONMENT) == "1" else None


def mean_service(candidate, reference):
    """Use the existing dynamic TTGIR scenarios for fixed-loop, analyzable masks."""
    work = candidate["work"]
    if work["runtime_tensor_contents_used"] is not False or work["loops"]:
        return None
    memory = work["memory_operations"]
    if not memory or any(operation["data_dependent_address"] for operation in memory):
        return None
    if set(candidate["unavailable"]) - TOLERATED_REJECTIONS:
        return None
    supply = candidate["ready_issue_waves_ctas"]
    default_supply = reference["ready_issue_waves_ctas"]
    if not supply or supply.keys() != default_supply.keys() or any(min(arm) <= 0 for arm in supply.values()):
        return None
    issue_ratio = max(1.0, max(default_supply[key][0] / arm[0] for key, arm in supply.items()))
    weighted_service = 0.0
    for name, weight in SCENARIO_WEIGHTS:
        scenario = work["scenarios"][name]
        demand = scenario["service_demand_ns"]
        compute = scenario["compute_service_ns_cu"]
        if not isfinite(demand) or demand <= 0 or not isfinite(compute) or compute < 0:
            return None
        weighted_service += weight * max(demand, issue_ratio * compute)
    return weighted_service


@dataclass(frozen=True)
class Blocked:
    size_per_thread: tuple[int, ...]
    threads_per_warp: tuple[int, ...]
    warps_per_cta: tuple[int, ...]
    order: tuple[int, ...]


_BLOCKED = re.compile(
    r"^(#\w+) = #ttg\.blocked<\{sizePerThread = \[([\d, ]+)\], threadsPerWarp = \[([\d, ]+)\], "
    r"warpsPerCTA = \[([\d, ]+)\], order = \[([\d, ]+)\]\}>$",
    re.MULTILINE,
)
_CONVERT = re.compile(
    r"ttg\.convert_layout (%\w+) : tensor<(\d+)x(bf16|f16|f32|i32|i16), (#\w+)> -> "
    r"tensor<\2x\3, #ttg\.slice<\{dim = ([01]), parent = (#\w+)\}>>"
)
_DEFINITION = re.compile(r"^[ \t]*(%\w+) = ([^\n]+)$", re.MULTILINE)
_BUFFER_LOAD = re.compile(r"hcug\.buffer_load (%arg\d+)\[(%\w+)\], (%\w+)(?=[ ,:{])")
_CONSTANT = re.compile(r"arith\.constant (?:dense<(-?\d+)>|(-?\d+)) : ")


def _operands(definition):
    return re.findall(r"%\w+", definition.partition(":")[0])


def _constant(definition):
    match = _CONSTANT.match(definition)
    return int(match[1] or match[2]) if match else None


def _aligned_tile(expressions, offset, mask, length):
    offset_expression = expressions.get(offset, "")
    terms = _operands(offset_expression)
    if not offset_expression.startswith("arith.addi ") or len(terms) != 2:
        return False
    contiguous = f"tt.make_range {{end = {length} : i32, start = 0 : i32}}"
    ranges = [value for value in terms if expressions.get(value, "").startswith(contiguous)]
    splats = [value for value in terms if expressions.get(value, "").startswith("tt.splat ")]
    if len(ranges) != 1 or len(splats) != 1:
        return False
    splat = _operands(expressions[splats[0]])
    if len(splat) != 1:
        return False
    tile_index = expressions.get(splat[0], "")
    if not tile_index.startswith("arith.muli "):
        return False
    factors = [_constant(expressions.get(value, "")) for value in _operands(tile_index)]
    if not any(factor is not None and factor % length == 0 for factor in factors):
        return False
    predicate = expressions.get(mask, "")
    operands = _operands(predicate)
    if not predicate.startswith("arith.cmpi slt, ") or len(operands) != 2 or operands[0] != offset:
        return False
    limit = _constant(expressions.get(operands[1], ""))
    return limit is not None and limit % length == 0


def _geometry(length, element_bytes, source, parent, removed):
    source_spt = source.size_per_thread[0]
    vector_width = min(source_spt, 16 // element_bytes)
    active_axis = 1 - removed
    active_lanes = parent.threads_per_warp[active_axis]
    active_spt = parent.size_per_thread[active_axis]
    period = lcm(64 * source_spt, active_lanes * active_spt)
    origins = [set() for _ in range(active_lanes)]
    for index in range(min(length, period)):
        origins[(index // active_spt) % active_lanes].add((index // source_spt) % 64)
    lane_stride = 1 if parent.order[0] == active_axis else parent.threads_per_warp[removed]
    fan_in = max(len(origins[(lane // lane_stride) % active_lanes] - {lane}) for lane in range(64))
    groups = (length + 64 * vector_width - 1) // (64 * vector_width)
    return groups, fan_in


def normal_read_terms(module, *, collect_sites=False):
    """Identify one layout conversion of a masked, aligned contiguous buffer read.

    Use canonical printing for the small op/encoding subset since the Python IR
    bindings do not expose these integer/dense attributes or blocked encodings.
    Values are local to a single function. Unknown forms are ineligible.
    """
    if module.get_int_attr("ttg.num-warps") != 1 or module.get_int_attr("ttg.threads-per-warp") != 64:
        return None
    assembly = module.str_nodebug()
    functions = re.findall(r"^[ \t]*tt\.func [^\n]+", assembly, re.MULTILINE)
    if len(functions) != 1:
        return None
    blocked = {
        name: Blocked(*(tuple(map(int, values.split(","))) for values in fields))
        for name, *fields in _BLOCKED.findall(assembly)
    }
    definitions = _DEFINITION.findall(assembly)
    expressions = dict(definitions)
    if collect_sites and (len(expressions) != len(definitions) or "scf." in assembly or
                          "cf.cond_br " in assembly or "cf.br " in assembly):
        return None
    found = []
    for result, definition in expressions.items():
        conversion = _CONVERT.fullmatch(definition)
        if conversion is None:
            continue
        producer, length, dtype, source_name, removed, parent_name = conversion.groups()
        length, removed = int(length), int(removed)
        source, parent = blocked.get(source_name), blocked.get(parent_name)
        if source is None or parent is None or length <= 0 or length % 64:
            continue
        if source.threads_per_warp != (64,) or source.warps_per_cta != (1,) or source.order != (0,):
            continue
        if parent.warps_per_cta != (1, 1) or sorted(parent.order) != [0, 1] or prod(parent.threads_per_warp) != 64:
            continue
        load = _BUFFER_LOAD.match(expressions.get(producer, ""))
        if load is None:
            continue
        base, offset, mask = load.groups()
        alignment = re.search(
            rf"{re.escape(base)}: !tt\.ptr<{dtype}> \{{[^}}]*\btt\.divisibility = (\d+) : i32\b",
            functions[0],
        )
        if alignment is None or int(alignment[1]) % 16 or int(alignment[1]) < 16:
            continue
        if not _aligned_tile(expressions, offset, mask, length):
            continue
        groups, fan_in = _geometry(length, 4 if dtype in ("f32", "i32") else 2, source, parent, removed)
        found.append(dict(length=length, dtype=dtype, pointer_argument=int(base[4:]), removed_axis=removed,
                          parent_size_per_thread=parent.size_per_thread, parent_threads_per_warp=parent.threads_per_warp,
                          parent_warps_per_cta=parent.warps_per_cta, load_groups=groups, remote_sources=fan_in))
        if collect_sites:
            found[-1].update(conversion_result=result, buffer_load_result=producer,
                             offset_result=offset, mask_result=mask)
    return found[0] if len(found) == 1 else None


def collect_execution_facts(baseline, rows, dynamic_report, load_normal=None):
    """Read all available mask facts independently of the old weighted-mean proposal."""
    evidence = dict(policy=POLICY, decision="facts-only", candidates=[])
    for row, projection in projected_members(baseline, rows, dynamic_report):
        record = dict(num_warps=row["num_warps"], trial=row["trial"])
        try:
            facts = dynamic_activity_facts(projection)
            if not facts:
                record["unavailable"] = (projection or {}).get("unavailable") or "no native dynamic activity receipt for this frozen key"
                evidence["candidates"].append(record)
                continue
            if not facts["memory_operations"]:
                record["not_matched"] = "no native masked memory operation"
                evidence["candidates"].append(record)
                continue
            facts["input_sha256"] = row.get("input_sha256")
            if not facts["input_sha256"]:
                raise ValueError("native dynamic activity has no frozen input identity")
            if load_normal is not None and row["num_warps"] == 1:
                try:
                    module = load_normal(row)
                    if isinstance(module, tuple):
                        module = module[0]
                    normal_sha = verified_normal_identity(module, row)
                    terms = normal_read_terms(module, collect_sites=True)
                    if terms is not None:
                        if verified_normal_identity(module, row) != normal_sha:
                            raise ValueError("normal masked read geometry changed the input")
                        facts.update(normal_sha256=normal_sha, normal_read_geometry=terms)
                        record["normal_sha256"] = normal_sha
                except (AttributeError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
                    facts["normal_geometry_unavailable"] = str(error)
            record["execution_facts"] = facts
        except (AttributeError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
            record["unavailable"] = str(error)
        evidence["candidates"].append(record)
    return evidence


def _balance(neighbors, get_normal):
    alternatives = []
    for time, row in neighbors:
        module, normal_sha = get_normal(row)
        terms = normal_read_terms(module)
        if terms is None:
            return None, alternatives, "unsupported layout pattern"
        alternatives.append(dict(num_warps=row["num_warps"], trial=row["trial"], service_ns=time,
                                 normal_sha256=normal_sha, **terms))
    def signature(terms):
        return tuple(terms[key] for key in (
            "length", "dtype", "pointer_argument", "removed_axis", "parent_size_per_thread",
            "parent_threads_per_warp", "parent_warps_per_cta",
        ))
    if any(signature(terms) != signature(alternatives[0]) for terms in alternatives):
        return None, alternatives, "non-comparable read"
    groups = min(terms["load_groups"] for terms in alternatives)
    fan_in = min(max(1, terms["remote_sources"]) for terms in alternatives)
    for terms in alternatives:
        terms["balance"] = max(terms["load_groups"] / groups, max(1, terms["remote_sources"]) / fan_in)
    return min(alternatives, key=lambda terms: (terms["balance"], terms["service_ns"], terms["trial"])), alternatives, None


def choose(rows, dynamic_report, load_normal):
    """Choose solely from current static reports and retained ordinary TTGIR."""
    evidence = dict(policy=POLICY, decision="compiler-default", candidates=[])
    if not dynamic_report or "baseline" not in dynamic_report:
        return None, evidence
    reference = dynamic_report["baseline"]
    baseline_ns = mean_service(reference, reference)
    if baseline_ns is None:
        return None, evidence
    evidence["baseline_service_ns"] = baseline_ns

    def key(row):
        return row["num_warps"], row["trial"]

    members = {key(row): row for row in rows}
    services = []
    for candidate in dynamic_report["candidates"]:
        row = members.get(key(candidate))
        if row is None or "work" not in candidate or candidate["input_sha256"] != row.get("input_sha256"):
            continue
        time = mean_service(candidate, reference)
        if time is None:
            continue
        services.append((time, row))
        evidence["candidates"].append(dict(num_warps=row["num_warps"], trial=row["trial"], service_ns=time))
    if not services:
        return None, evidence
    time, row = min(services, key=lambda member: (member[0], member[1]["trial"], member[1]["input_sha256"]))
    speedup = baseline_ns / time
    if DEFAULT_ADMISSION.rejects_speedup(speedup):
        return None, evidence
    width, trial = key(row)
    evidence["mean_selection"] = dict(num_warps=width, trial=trial, estimated_speedup=speedup)

    def get_normal(candidate):
        module = load_normal(candidate)
        if module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != candidate["num_warps"]:
            raise ValueError("retained normal TTGIR unavailable")
        return module, sha256(module.str_nodebug().encode()).hexdigest()

    neighbors = [(cost, member) for cost, member in services
                 if member["num_warps"] == width and cost <= time * (1.0 + WITHIN_WIDTH_MARGIN)]
    try:
        refined, alternatives, reason = _balance(neighbors, get_normal)
    except (ValueError, RuntimeError, KeyError, IndexError) as error:
        refined, alternatives, reason = None, [], str(error)
    evidence["layout_comparison"] = dict(alternatives=alternatives, unavailable=reason)
    if refined is not None and DEFAULT_ADMISSION.qualifies_speedup(baseline_ns / refined["service_ns"]):
        row = members[refined["num_warps"], refined["trial"]]
        time, normal_sha = refined["service_ns"], refined["normal_sha256"]
    else:
        try:
            _, normal_sha = get_normal(row)
        except (ValueError, RuntimeError, KeyError, IndexError) as error:
            evidence["unavailable"] = str(error)
            return None, evidence
    evidence.update(decision=POLICY, selected=dict(num_warps=row["num_warps"], trial=row["trial"],
                                                  estimated_speedup=baseline_ns / time, normal_sha256=normal_sha))
    return row, evidence

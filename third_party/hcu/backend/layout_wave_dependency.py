"""Score bounded early-TTGIR wave issue schedules without lowering a target candidate."""

from dataclasses import dataclass
from itertools import product
from math import isfinite, prod


@dataclass(frozen=True)
class Operation:
    semantic: str
    parents: tuple[int, ...]
    latency_ns: float
    issue_ns_per_partition: float
    measured: bool


@dataclass(frozen=True)
class WaveProgram:
    operations: tuple[Operation, ...]
    groups_per_wave: tuple[int, ...]
    grid: tuple[int, ...]
    partitions: int
    compute_units: int
    unsupported: tuple[str, ...]

    @property
    def semantic_shape(self):
        return tuple((row.semantic, row.parents) for row in self.operations)


def semantic_type(value):
    return ("tensor:" + value["element_type"] if "shape" in value else "scalar:" + value["type"])


def tensor_encoding(value):
    # The compact analyzer prints canonical MLIR tensor types. Only simple
    # numerical element types are admitted below, so the first comma begins
    # the encoding independently of the tensor's element bit width.
    return value["type"].partition(",")[2]


def extract_wave_program(inspection, profile, grid):
    """Read one closed, uniformly owned elementwise region from native analysis."""
    require = (inspection["schema"] == "early-layout-plan-v1" and inspection["read_only"]
               and inspection["input_unchanged"] and inspection["passes_executed"] == 0 and inspection["available"])
    grid = tuple(grid)
    bound = inspection["execution_context"]
    native_grid = tuple(bound.get("execution_grid_" + axis) for axis in ("x", "y", "z"))
    if not require or grid != native_grid or len(grid) != 3 or min(grid) <= 0:
        raise ValueError("wave dependency requires read-only native analysis and a bound nonempty grid")
    partitioning = profile["compute_partitioning"]
    partitions = partitioning["count"]
    hardware = profile["hardware_profile"]
    wave_size = hardware["wave_size"]
    compute_units = hardware["resources"]["compute_units"]["value"]
    values = {row["id"]: row for row in inspection["values"]}
    if inspection["wave_size"] != wave_size or not isinstance(partitions, int) or partitions < 1:
        raise ValueError("wave or partition geometry does not match the calibration")
    instructions = {row["id"]: row for row in inspection["nodes"]}
    functions = [row for row in instructions.values() if row["operation"] == "tt.func"]
    if len(functions) != 1:
        raise ValueError("expected one kernel entry")
    blocks = [row for row in inspection["blocks"] if row["parent_operation"] == functions[0]["id"]]
    if len(blocks) != 1:
        raise ValueError("one entry block is required for the dense wave schedule")
    parents, ops = {}, []
    shape = None
    groups = None
    exclusions = set()
    for key in blocks[0]["operations"]:
        inst = instructions[key]
        name = inst["operation"]
        if inst["region_count"]:
            exclusions.add("region:" + name)
        if len(inst["outputs"]) != 1 or inst["memory_effect"] != "none":
            continue
        result = values[inst["outputs"][0]]
        if ("shape" not in result or result["element_type"] != "f32"
                or not name.startswith(("arith.", "math.")) or name in ("arith.constant", "arith.extf")):
            continue
        args = [values[i] for i in inst["inputs"]]
        if not args:
            continue
        signature = f"{name}|{','.join(semantic_type(arg) for arg in args)}->{semantic_type(result)}"
        price = profile["semantic_services"].get(signature)
        if not price or price["pipeline"] not in partitioning["pipelines"]:
            exclusions.add("unpriced:" + signature)
            continue
        owned = tuple(result.get("register_groups_per_wave", ()))
        # Equality and uniform counts on the whole logical shape prove that
        # this region has neither empty waves nor duplicate register work.
        if (not result["ownership_available"] or len(owned) != inspection["num_warps"] or len(set(owned)) != 1
                or min(owned) <= 0 or sum(owned) * wave_size != prod(result["shape"])):
            exclusions.add("incomplete-or-replicated-ownership:" + name)
            continue
        if any(arg.get("shape") != result["shape"] or tensor_encoding(arg) != tensor_encoding(result)
               for arg in args if "shape" in arg):
            exclusions.add("different-owner-mapping:" + name)
            continue
        physical = tuple(result["shape"]), tensor_encoding(result)
        if shape is None:
            shape, groups = physical, owned
        if physical != shape or owned != groups:
            exclusions.add("multiple-owner-islands")
            continue
        deps = tuple(sorted({parents[arg["id"]] for arg in args if arg["id"] in parents}))
        latency, rate = price["latency_ns"], price["rate_elements_per_ns_cu"]
        if not all(isfinite(v) and v > 0 for v in (latency, rate)):
            raise ValueError("typed semantic price must be finite and positive")
        parents[result["id"]] = len(ops)
        ops.append(Operation(signature, deps, latency, wave_size * partitions / rate, price["status"] == "measured"))
    return WaveProgram(tuple(ops), groups or (), grid, partitions, compute_units, tuple(sorted(exclusions)))


def wave_order(registers, operation_count, ordering):
    if ordering == "operation-major":
        return tuple(product(range(operation_count), range(registers)))
    if ordering == "register-major":
        return tuple((op, register) for register, op in product(range(registers), range(operation_count)))
    raise ValueError("unsupported wave instruction order")


def schedule_partition(program, loads, ordering):
    """Issue a ready head of one wave at a time; independent waves can cover stalls."""
    orders = [wave_order(groups, len(program), ordering) for groups in loads]
    cursor = [0] * len(loads)
    issued_completion = [{} for _ in loads]
    issue_time = 0.0
    last = 0.0
    stalled = 0.0
    while True:
        choices = []
        for wave, index in enumerate(cursor):
            if index == len(orders[wave]):
                continue
            op, group = orders[wave][index]
            dependency = max((issued_completion[wave][parent, group]
                              for parent in program[op].parents), default=0.0)
            choices.append((dependency, index, wave, op, group))
        if not choices:
            return dict(completion_ns=last, dependency_idle_ns=stalled, issue_ns=issue_time - stalled)
        dependency, _, wave, op, group = min(choices)
        dispatch = max(dependency, issue_time)
        stalled += dispatch - issue_time
        service = program[op]
        completion = dispatch + service.latency_ns
        issued_completion[wave][op, group] = completion
        last = max(last, completion, dispatch + service.issue_ns_per_partition)
        issue_time = dispatch + service.issue_ns_per_partition
        cursor[wave] += 1


def wave_dependency(program):
    """Return scheduling scenarios for one CTA per active CU."""
    if not program.operations or not program.groups_per_wave:
        return dict(available=False, reason="no-uniform-priced-wave-work", exclusions=program.unsupported)
    if prod(program.grid) > program.compute_units:
        return dict(available=False, reason="multiple-cta-residency-not-modeled")
    groups = tuple(program.groups_per_wave)
    per_partition = tuple(groups[index::program.partitions] for index in range(program.partitions))
    scenarios = {}
    for ordering in ("operation-major", "register-major"):
        schedules = [schedule_partition(program.operations, assigned, ordering) for assigned in per_partition if assigned]
        isolated = [schedule_partition(program.operations, (count,), ordering) for count in groups]
        scenarios[ordering] = dict(
            device_window_ns=max(row["completion_ns"] for row in schedules),
            longest_isolated_wave_ns=max(row["completion_ns"] for row in isolated),
            last_partition_dependency_idle_ns=max(row["dependency_idle_ns"] for row in schedules),
            maximally_loaded_partition_issue_ns=max(row["issue_ns"] for row in schedules),
        )
    return dict(
        available=True, grid=program.grid, groups_per_wave=groups, packed_partition_waves=tuple(map(len, per_partition)),
        typed_work_per_cta=sum(groups) * len(program.operations), scenarios=scenarios,
        unmeasured_prices=tuple(row.semantic for row in program.operations if not row.measured),
        exclusions=program.unsupported,
    )


def compare_wave_dependency(reference, candidate, *, traffic_matched, allocation_matched, calibrated_order,
                            common_service_upper_ns, margin=1.02):
    """A conservative opt-in selector; unsupported comparisons keep the seed."""
    if (reference.semantic_shape != candidate.semantic_shape or reference.grid != candidate.grid
            or reference.partitions != candidate.partitions or reference.compute_units != candidate.compute_units):
        return dict(eligible=False, reason="different-typed-work-or-grid")
    base, proposed = wave_dependency(reference), wave_dependency(candidate)
    if not base["available"] or not proposed["available"]:
        return dict(eligible=False, reason="unavailable-wave-schedule", base=base, proposed=proposed)
    if base["typed_work_per_cta"] != proposed["typed_work_per_cta"]:
        return dict(eligible=False, reason="different-executed-wave-work", base=base, proposed=proposed)
    if not isfinite(common_service_upper_ns) or common_service_upper_ns < 0:
        raise ValueError("the common service bound must be finite and nonnegative")
    ratios = {}
    for order, time in base["scenarios"].items():
        a, b = time["device_window_ns"], proposed["scenarios"][order]["device_window_ns"]
        ratios[order] = (common_service_upper_ns + a) / (common_service_upper_ns + b)
    reasons = []
    if not traffic_matched:
        reasons.append("unverified-traffic-equivalence")
    if not allocation_matched:
        reasons.append("unverified-residency-equivalence")
    if base["unmeasured_prices"] or proposed["unmeasured_prices"]:
        reasons.append("unmeasured-typed-service")
    if base["exclusions"] or proposed["exclusions"]:
        reasons.append("unpriced-or-dependent-regions")
    if calibrated_order not in ratios:
        reasons.append("unvalidated-wave-issue-order")
    if min(ratios.values()) <= margin:
        reasons.append("insufficient-advantage-across-issue-orders")
    return dict(eligible=not reasons, reasons=reasons, predicted_speedup=min(ratios.values()),
                by_order=ratios, base=base, proposed=proposed)


def compare_collective_ownership(reference, candidate, *, fixed_waves=True):
    """Report changes in register folds, lane exchange and warp rendezvous."""
    if fixed_waves and reference["num_warps"] != candidate["num_warps"]:
        return dict(available=False, reason="wave-count-also-changed")
    lhs, rhs = reference["collective_sites"], candidate["collective_sites"]
    def site_signature(row):
        return row["operation"], row["axis"], row["axis_elements"], row["axis_groups"]

    if list(map(site_signature, lhs)) != list(map(site_signature, rhs)):
        return dict(available=False, reason="collective-axis-or-count-changed")
    axes = ("register_axis_rank", "lane_axis_rank", "warp_axis_rank")
    reductions = [
        dict(site=index, reference=[a[k] for k in axes], candidate=[b[k] for k in axes],
             reference_local_fold_edges=(1 << a["register_axis_rank"]) - 1,
             candidate_local_fold_edges=(1 << b["register_axis_rank"]) - 1)
        for index, (a, b) in enumerate(zip(lhs, rhs)) if any(a[k] != b[k] for k in axes)
    ]
    conversions = [
        [dict(route=row["route"], logical_bytes=row["logical_bytes"]) for row in inspection["conversion_sites"]]
        for inspection in (reference, candidate)
    ]
    return dict(available=True, modified_reduction_axis_ownership=reductions,
                reference_conversion_routes=conversions[0], candidate_conversion_routes=conversions[1],
                requires_independent_transport_price=True)

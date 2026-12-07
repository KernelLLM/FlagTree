"""TTGIR-only nomination for recurring cross-wave atomic mask exchange."""

from hashlib import sha256
from itertools import product
from math import isfinite, lcm, prod
import re

from .layout_wave_policy import policy_setting


ENVIRONMENT = "FLAGTREE_EARLY_ANALYTIC_ATOMIC_EXCHANGE"
POLICY = "projected-atomic-mask-exchange-v2"
ACTIVITY = (("sparse", 0.25), ("nominal", 0.5), ("dense", 0.25))
WORK_METRICS = (
    "global_payload_bytes", "vmem_wave_packets", "compute_service_ns_cu",
    "service_demand_ns", "service_demand_opaque_segment_sensitivity_ns",
)
_ATOMIC = "hcug.buffer_atomic_rmw"
_STORE = "hcug.buffer_store"
_LOOPS = ("scf.for", "scf.while")
_ATOMIC_ATTRS = re.compile(r"\bhcug\.buffer_atomic_rmw\s+([^\n]*)")
_BLOCKED_TENSOR = re.compile(
    r"tensor<((?:[1-9]\d*x)+)([bfi]+\d+), #ttg\.blocked<\{"
    r"sizePerThread = \[([\d, ]+)\], threadsPerWarp = \[([\d, ]+)\], "
    r"warpsPerCTA = \[([\d, ]+)\], order = \[([\d, ]+)\]\}>>"
)


def selected_policy():
    return POLICY if policy_setting(ENVIRONMENT) == "1" else None


def _type_layout(value, wave_count):
    # Integer layout fields are not exposed by the Python IR binding.
    match = _BLOCKED_TENSOR.fullmatch(str(value.get_type()))
    if match is None:
        return None
    dimensions, dtype, *dims = match.groups()
    shape = tuple(map(int, dimensions.rstrip("x").split("x")))
    per_lane, lanes, waves, order = (tuple(map(int, values.split(","))) for values in dims)
    if any(len(values) != len(shape) for values in (per_lane, lanes, waves, order)):
        return None
    if sorted(order) != list(range(len(shape))) or prod(lanes) != 64 or prod(waves) != wave_count:
        return None
    if any(value <= 0 for values in (per_lane, lanes, waves) for value in values):
        return None
    repeat = tuple(a * b * c for a, b, c in zip(per_lane, lanes, waves, strict=True))
    if any(size % period for size, period in zip(shape, repeat, strict=True)):
        return None  # An undersized tile can replicate the logical element.
    return shape, dtype, per_lane, lanes, waves, order, repeat


def _owners(index, per_lane, lanes, waves, order):
    lane = wave = 0
    lane_stride = wave_stride = 1
    for axis in order:
        position = index[axis] // per_lane[axis]
        lane += position % lanes[axis] * lane_stride
        wave += position // lanes[axis] % waves[axis] * wave_stride
        lane_stride *= lanes[axis]
        wave_stride *= waves[axis]
    return wave, lane


def _exchange(operation, wave_count):
    source = _type_layout(operation.get_operand(0), wave_count)
    target = _type_layout(operation.get_result(0), wave_count)
    if source is None or target is None or source[:2] != target[:2]:
        return None
    shape, dtype, *source_axes, source_period = source
    *_, target_lane, target_threads, target_warps, target_order, target_period = target
    if prod(shape) > 65536:
        return None  # Bound compilation work for this optional proof.
    period = tuple(lcm(a, b) for a, b in zip(source_period, target_period, strict=True))
    copies = prod(shape) // prod(period)
    moved = lane_only = 0
    for indices in product(*(range(length) for length in period)):
        source_wave, source_lane = _owners(indices, *source_axes)
        target_wave, dst_lane = _owners(indices, target_lane, target_threads, target_warps, target_order)
        if source_wave != target_wave:
            moved += 1
        elif source_lane != dst_lane:
            lane_only += 1
    return dict(shape=shape, dtype=dtype, moved=moved * copies, lane_only=lane_only * copies)


def _operands(operation):
    return [operation.get_operand(i).id() for i in range(operation.get_num_operands())]


def _in_loop(operation, loop_regions):
    region = operation.get_block().get_parent()
    while region is not None:
        if region.id() in loop_regions:
            return True
        region = region.get_parent_region()
    return False


def analyze(module):
    """Bind an atomic return used by a masked store's address and predicate."""
    wave_count = module.get_int_attr("ttg.num-warps")
    if not wave_count or module.get_int_attr("ttg.threads-per-warp") != 64:
        return []
    # Enum attributes have no binding. Fail closed if the module mixes atomic
    # forms. SSA, loop regions and operand types are read from the IR objects.
    atomics = _ATOMIC_ATTRS.findall(module.str_nodebug())
    if not atomics or any(not attrs.startswith("add, relaxed, cta, ") for attrs in atomics):
        return []
    operations = []
    module.walk(operations.append)
    definitions = {}
    loop_regions = set()
    stores = []
    for operation in operations:
        name = operation.get_name()
        for result in range(operation.get_num_results()):
            definitions[operation.get_result(result).id()] = operation
        if name in _LOOPS:
            loop_regions.update(operation.get_region(i).id() for i in range(operation.get_num_regions()))
        elif name == _STORE and operation.get_num_operands() == 4:
            stores.append(operation)

    def ancestors(value):
        seen = set()
        pending = [value]
        while pending:
            current = pending.pop()
            if current not in seen and current in definitions:
                seen.add(current)
                pending.extend(_operands(definitions[current]))
        return seen

    records = []
    for store in stores:
        # Four operands with a blocked i1 tensor in the final position prove a
        # masked buffer store without a separate scalar stride operand.
        store_type = str(store.get_operand(3).get_type())
        if re.match(r"tensor<(?:[1-9]\d*x)+i1,", store_type) is None:
            continue
        shared = ancestors(store.get_operand(2).id()) & ancestors(store.get_operand(3).id())
        for value in shared:
            atomic = definitions[value]
            if atomic.get_name() != _ATOMIC or atomic.get_num_operands() != 4:
                continue
            offset = definitions.get(atomic.get_operand(1).id())
            predicate = atomic.get_operand(3)
            if offset is None or offset.get_name() != "tt.splat":
                continue
            if re.match(r"tensor<(?:[1-9]\d*x)+i1,", str(predicate.get_type())) is None:
                continue
            exchanges = []
            for dependency in ancestors(predicate.id()):
                operation = definitions[dependency]
                if operation.get_name() == "ttg.convert_layout":
                    term = _exchange(operation, wave_count)
                    if term is None:
                        # A non-provable transport cannot certify zero exchange.
                        return []
                    exchanges.append(term)
            records.append(dict(in_loop=_in_loop(store, loop_regions), conversions=exchanges))
    return records


def measure(records):
    cross = sum(term["moved"] for row in records if row["in_loop"] for term in row["conversions"])
    conversions = sum(len(row["conversions"]) for row in records)
    return cross, conversions


def comparable_work(reference, candidate):
    base, alternative = reference.get("work"), candidate.get("work")
    if not base or not alternative:
        return None

    def loops(work):
        return ([(item["source"], item["trips_by_scenario"]) for item in work["loops"]],
                [item["trips"] for item in work["exact_loops"]])

    if loops(base) != loops(alternative):
        return None
    for scenario, _ in ACTIVITY:
        before, after = base["scenarios"][scenario], alternative["scenarios"][scenario]
        for metric in WORK_METRICS:
            old, new = before[metric], after[metric]
            if not isfinite(old) or not isfinite(new) or old < 0 or new < 0 or new > old * (1 + 1e-9):
                return None
    return sum(alternative["scenarios"][scenario]["service_demand_ns"] * weight for scenario, weight in ACTIVITY)


def choose(baseline, rows, dynamic_report, load_normal):
    """Return one retained normal TTGIR and its metadata before any lowering."""
    evidence = dict(policy=POLICY, decision="compiler-default")
    reference = dynamic_report.get("baseline") if dynamic_report else None
    if not reference:
        return None, evidence

    def normal(row):
        module, metadata = load_normal(row)
        if module is None or module.get_int_attr("ttg.num-warps") != row["num_warps"]:
            return None, None, []
        return module, metadata, analyze(module)

    _, _, reference_routes = normal(baseline)
    cross, count = measure(reference_routes)
    evidence["baseline"] = dict(routes=len(reference_routes), cross_wave_elements=cross, conversions=count)
    if not cross:
        return None, evidence
    evidence["candidates"] = []
    projected = {(row["num_warps"], row["trial"]): row for row in dynamic_report["candidates"]}
    eligible = []
    for row in rows:
        width, trial = row["num_warps"], row["trial"]
        candidate = projected.get((width, trial))
        if candidate is None or candidate["input_sha256"] != row.get("input_sha256"):
            continue
        demand = comparable_work(reference, candidate)
        if demand is None:
            continue
        module, metadata, routes = normal(row)
        cross, count = measure(routes)
        admitted = (len(routes) == len(reference_routes) and cross == 0
                    and any(route["in_loop"] and route["conversions"] for route in routes))
        score = dict(num_warps=width, trial=trial, cross_wave_elements=cross, conversions=count,
                     typical_service_ns=demand, routes=len(routes), eligible=admitted)
        evidence["candidates"].append(score)
        if admitted:
            eligible.append(((count, demand, trial, row["input_sha256"]), module, metadata, score))
    if not eligible:
        return None, evidence
    _, module, metadata, selected = min(eligible, key=lambda item: item[0])
    if not module.verify():
        evidence["unavailable"] = "selected normal TTGIR failed verification"
        return None, evidence
    evidence.update(decision=POLICY, selected=dict(selected, normal_sha256=sha256(
        module.str_nodebug().encode()).hexdigest()))
    return (module, metadata, selected), evidence

"""Independent ordinary TTGIR prices under one frozen source visit contract."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import ceil, fsum, isfinite, prod
from pathlib import Path
from tempfile import TemporaryDirectory

from ..memory.region_memory import normal_memory as _normal_memory, region_memory
from .matrix_supply import compare_supply, matrix_cost, matrix_geometry, register_limits
from .active_path_cost import make_active_path_proof
from ...core.cost import can_refine_unpriced_resource_work, effective_resource_gates, resource_capacity_losses
from ...calibration.physical_tariffs import PRIVATE_SCRATCH, matrix_tariffs
from ..exchange.scan_cost import scan_prices
from ..exchange.sync import (attach_normal_sync_prices, correlate_price_controls,
                                 diagnose_entry_paths, refine_normal_segment_prices)
from ..spill_cost import (SPILL_MODES, SPILL_STRESS, compare_uncovered_pressure,
                                       observe_spill_work, price_spill_words)
from ...analysis.source_visits import map_normal_visits, observe_source_visits, pair_visit_mappings, project_visit_costs
from ..exchange.transport_estimate import physical_profile, scoped_transport, _matrix_work
from ...scheduling.issue_supply import round_up
from ...scheduling.consumer_wait import check_unknown_windows, observe_windows, region_wait


POLICY = "frozen-source-normal-service-v1"
ANALYSIS_MARKER = "hcu.normal_matrix_service_projection"
MEMORY_MODES = ("nominal", "masked-empty", "segment-upper")
OVERLAP_MODES = ("issue-ready", "serial-ready")
_UNRESOLVED_ONLY_VISITS = {"unresolved branch multiplicity", "multi-block control multiplicity unresolved",
                          "matrix issue is outside this projection"}


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _nonnegative(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("invalid-normal-physical-price-input")
    return value


def _normal_service(native, module, context, payload, grid):
    cache = getattr(native, "cached_normal_service", None)
    if callable(cache):
        return cache(module, context, payload, grid, _read_normal_service)
    return _read_normal_service(native, module, context, payload, grid)


def _read_normal_service(native, module, context, payload, grid):
    from triton._C.libtriton import ir

    text = module.str_nodebug()
    with TemporaryDirectory(prefix="normal-source-price-") as temporary:
        path = Path(temporary) / "normal.ttgir"
        path.write_text(text)
        copied = ir.parse_mlir_module(str(path), module.context)
        copied.context = module.context
        if not copied.verify() or copied.str_nodebug() != text:
            raise ValueError("normal-service-clone-changed-input")
        copied.set_attr(ANALYSIS_MARKER, ir.builder(module.context).get_unit_attr())
        scored = json.loads(native.projected_structural_service(copied, context, payload, grid))
    if scored.get("available") is not True:
        raise ValueError(scored.get("failure") or "independent-normal-service-unavailable")
    if (not scored.get("normal_matrix_projection") or scored.get("execution_context_sha256") != _digest(context)
            or scored.get("profile_payload_sha256") != _digest(payload) or module.str_nodebug() != text):
        raise ValueError("unbound-independent-normal-service")
    return scored


def matrix_controls(module, native, context, mapping):
    """Collect Normal guard DAGs even when no explicit LDS wait needs pricing."""
    from ..exchange.sync import observe_price_controls

    if mapping.get("proved") and mapping.get("private_attachments") and mapping.get("signed_loops"):
        try:
            return observe_price_controls(module, native, context)
        except (AttributeError, KeyError, ValueError, RuntimeError, TypeError):
            pass
    return None


def _resident_limit(width, lds, grid, hardware):
    rounded = round_up(lds, hardware["shared_allocation_bytes_per_cta"])
    limits = [grid, hardware["max_ctas_per_cu"], hardware["max_waves_per_cu"] // width]
    if rounded:
        limits.append(hardware["shared_bytes_per_cu"] // rounded)
    maximum = min(limits)
    if maximum < 1:
        raise ValueError("ordinary-layout-exceeds-residency-capacity")
    return maximum


def _normal_preorder(module):
    """Reconstruct the native preorder ordinals from the Python MLIR handles."""
    root, children = [], defaultdict(list)

    def collect(op):
        block = op.get_block()
        if block is None:
            root.append(op)
        else:
            children[block.get_parent().id()].append(op)

    module.walk(collect)
    if len(root) != 1 or root[0].get_name() != "builtin.module":
        return []

    def preorder(op):
        yield op
        for index in range(op.get_num_regions()):
            for child in children[op.get_region(index).id()]:
                yield from preorder(child)

    ops = list(preorder(root[0]))
    if len(ops) != 1 + sum(map(len, children.values())):
        return []
    return ops


def _direct_operand_stages(ops, closure, *, bind_exclusive=False):
    """Bind a dot's direct VMEM-fed LDS operands to native paired phases."""
    groups = defaultdict(list)
    for packet in closure["operations"]:
        if packet["transport_kind"] == "explicit-local" and packet.get("dependency_mode") == "cta-write-before-read":
            groups[packet["dependency_group"]].append(packet)
    if not groups:
        return {}, {}
    results = {op.get_result(index).id(): ordinal for ordinal, op in enumerate(ops)
               for index in range(op.get_num_results())}
    uses = defaultdict(list)
    if bind_exclusive:
        for ordinal, operation in enumerate(ops):
            for index in range(operation.get_num_operands()):
                uses[operation.get_operand(index).id()].append(ordinal)
    staged = defaultdict(set)
    bindings = defaultdict(list)
    for dot in closure["scoped_work"]["matrix"]["dots"]:
        dot_id = dot["operation"]
        if dot_id >= len(ops) or ops[dot_id].get_name() != "tt.dot":
            continue
        reduction = ops[dot_id]
        for operand in (0, 1):
            local_read = results.get(reduction.get_operand(operand).id())
            if local_read is None or ops[local_read].get_name() != "ttg.local_load":
                continue
            alloc = results.get(ops[local_read].get_operand(0).id())
            if alloc is None or ops[alloc].get_name() != "ttg.local_alloc" or ops[alloc].get_num_operands() != 1:
                continue
            incoming = results.get(ops[alloc].get_operand(0).id())
            if incoming is None or ops[incoming].get_name() not in {"tt.load", "hcug.buffer_load"}:
                continue
            packet_ids = {(packet["operation"], packet["read"], packet["frequency"]["control_region"])
                          for packet in groups.get(alloc, ())}
            region = dot["control_region"]
            if packet_ids == {(local_read, True, region), (alloc, False, region)}:
                # Restrict to the same block; a surviving SSA dominance edge
                # across a branch or loop is not the same invocation.
                block = reduction.get_block()
                blocks = [ops[index].get_block() for index in (local_read, alloc, incoming)]
                if all(parent is block for parent in blocks):
                    staged[region].add(alloc)
                if (bind_exclusive and block is not None
                        and all(parent is not None and parent.id() == block.id() for parent in blocks)
                        and uses[ops[local_read].get_operand(0).id()] == [local_read]
                        and uses[reduction.get_operand(operand).id()] == [dot_id]):
                    bindings[region].append((operand, alloc, incoming))
    return {region: sorted(ids) for region, ids in staged.items()}, dict(bindings)

def estimate_normal_arm(module, row, options, grid, native, measure_lds, profile, *, inspect_unpriced_matrix=False):
    """Price this exact normal arm without consulting another arm."""
    if module is None or not module.verify():
        raise ValueError("missing-verified-normal-ttgir")
    width = row["num_warps"]
    if (type(width) is not int or width < 1 or module.get_int_attr("ttg.num-warps") != width
            or module.get_int_attr("ttg.num-ctas") != 1):
        raise ValueError("unbound-normal-width-or-cta")
    original = _digest(module.str_nodebug())
    if row.get("physical_input_sha256", original) != original:
        raise ValueError("unbound-normal-service-input")
    ctx = options.layout_execution_context
    capacity = getattr(native, "normal_lds_capacity", None)
    shared = capacity(module, row)["allocated_bytes"] if callable(capacity) and row.get(
        "physical_input_sha256") else measure_lds(module)
    if type(shared) is not int or shared < 0:
        raise ValueError("missing-actual-normal-shared-allocation")
    grid_ctas = prod(grid)
    hardware_limit = _resident_limit(width, shared, grid_ctas, profile["caps"])
    balanced_slots = ceil(grid_ctas / profile["caps"]["compute_units"])
    resident_limit = min(hardware_limit, balanced_slots)
    closure = json.loads(native.analyze_current_layout_transport_closure(module, ctx))
    if closure.get("available") is not True:
        raise ValueError("incomplete-normal-transport-closure")
    normal = _normal_service(native, module, ctx, options.layout_analytic_resource_fallback_profile, grid)
    physical = normal["physical_wave_work"]
    unresolved = sorted(set(physical["unresolved"]) - _UNRESOLVED_ONLY_VISITS)
    if unresolved:
        raise ValueError("unpriced-normal-physical-service:" + "|".join(unresolved))
    work = physical["per_control_region_invocation"]
    inventory = region_memory(normal, work)
    if inventory is None:
        raise ValueError("unavailable-same-normal-memory-inventory")
    memory = {region: inventory[region].scenarios() for region in work}
    matrix = closure["scoped_work"]["matrix"]
    if matrix.get("available") is not True or matrix.get("complete") is not True or not matrix.get("dots"):
        raise ValueError("unavailable-normal-matrix-work")
    tariffs = matrix_tariffs(profile)
    dots = defaultdict(list)
    missing_tariffs = set()
    for dot in matrix["dots"]:
        service = dot.get("service")
        if service not in tariffs:
            if not inspect_unpriced_matrix:
                raise ValueError(f"missing-normal-matrix-instruction-tariff:{service}")
            missing_tariffs.add(service)
        _, _, instructions, chain = _matrix_work(dot, (service,))
        dots[dot["control_region"]].append(
            (instructions, chain, dot["independent_accumulators_per_wave"], service))
    scans = defaultdict(list)
    for scan in normal["normal_scan_services"]:
        region = scan["control_region"]
        if region not in work:
            raise ValueError("unmapped-normal-scan-physical-region")
        scans[region].append(scan)
    pressure = _normal_matrix_pressure(module, native, original, normal["normal_operation_regions"], work,
                                       closure["scoped_work"]["structured_control"])
    if _digest(module.str_nodebug()) != original:
        raise ValueError("normal-observation-mutated-input")
    budget = dict(width=width, register_pressure=pressure, resident_cta_limit=resident_limit)
    from ...scheduling.matrix_pipeline import observe_operand_paths

    ops = _normal_preorder(module)
    stages, operand_bindings = _direct_operand_stages(ops, closure, bind_exclusive=row.get("trial") == 0)
    operand_paths = observe_operand_paths(ops, closure) if row.get("trial") == 0 else None
    access = normal["projected_memory_request_bounds"]
    windows = observe_windows(ops, normal["normal_operation_regions"], access["operations"],
                              matrix["dots"], closure)
    return dict(normal_sha256=original, width=width, normal_shared_bytes=shared, first_use_windows=windows,
                issue_residency=register_limits(budget, profile["caps"]), partitions=profile["partitions"],
                resident_cta_limit=resident_limit, hardware_resident_cta_limit=hardware_limit,
                balanced_ctas_per_cu=balanced_slots, grid_ctas=grid_ctas, physical_regions=work,
                memory_regions=memory, normal_memory_accesses=access["operations"],
                memory_inventory={key: vars(row) for key, row in inventory.items() if row.issue_slots_upper},
                matrix_memory_program_sha256=access.get("logical_program_sha256"),
                matrix_geometry=matrix_geometry(matrix["dots"], width),
                missing_matrix_tariffs=sorted(missing_tariffs),
                dot_regions=dict(dots), scan_regions=dict(scans),
                synchronous_local_only=_synchronous_local_only(module, priced_scans=True),
                closure=closure, register_pressure=pressure,
                direct_operand_stages=stages, matrix_operand_bindings=operand_bindings,
                matrix_consumer_paths=operand_paths)


def _matrix_issue_per_partition(arm, partitions):
    active = arm["register_pressure"]["active_matrix_waves"]
    resident = arm["resident_cta_limit"]
    # Normal arms guarantee positive active waves and a resident CTA.
    # A malformed profile must leave this supplemental quote unavailable.
    if any(type(value) is not int or value <= 0 for value in (active, resident, partitions)):
        return {}
    supply = min(partitions, active * resident)
    return {region: {service: fsum(n for n, _, _, kind in dots if kind == service) / supply
                     for service in {dot[3] for dot in dots}}
            for region, dots in arm["dot_regions"].items()}


def _normal_matrix_pressure(normal, native, identity, operation_regions, physical_regions, controls):
    from ..matrix_pressure import PRESSURE_FIELDS, VGPRS_PER_LANE

    facts = json.loads(native.projected_mmac_replica_facts(normal, True, True))
    pressure = facts.get("encoded_register_pressure", {})
    dots = facts.get("dots", ())
    if (facts.get("input_sha256") != identity or facts.get("input_unchanged") is not True or
            facts.get("complete") is not True or not dots or pressure.get("available") is not True or
            pressure.get("unknown_values") != [] or any(dot.get("available") is not True for dot in dots)):
        raise ValueError("unproved-normal-register-or-live-matrix-shape")
    peaks = tuple(pressure[key] for key in PRESSURE_FIELDS)
    if any(type(value) is not int or value < 0 for value in peaks):
        raise ValueError("invalid-normal-register-pressure")
    mapped = {op: region for op, region in operation_regions.items() if region in physical_regions}
    spill_work = observe_spill_work(pressure, mapped, VGPRS_PER_LANE, controls=controls, tariff=PRIVATE_SCRATCH, dots=dots)
    return dict(vgprs_per_lane=VGPRS_PER_LANE, peak_words_per_lane=peaks,
                spill_work=spill_work, spill_price_available=PRIVATE_SCRATCH is not None,
                overflow_words_per_lane=tuple(max(0, peak - VGPRS_PER_LANE) for peak in peaks),
                active_matrix_waves=min(dot["warps_per_cta"] for dot in dots),
                maximum_accumulator_elements=max(dot["accumulator_elements_per_lane"] for dot in dots),
                maximum_operand_elements=(max(dot["lhs_elements_per_lane"] for dot in dots),
                                          max(dot["rhs_elements_per_lane"] for dot in dots)),
                maximum_mmac_services_per_wave=max(dot["services_per_wave"] for dot in dots))


def physical_regression(reference, candidate, partitions):
    """Keep capacity guards independent of a relative service estimate."""
    old, new = (arm["register_pressure"] for arm in (reference, candidate))
    slots = max(reference["resident_cta_limit"], candidate["resident_cta_limit"])
    for slot in range(1, slots + 1):
        before = old["active_matrix_waves"] * min(slot, reference["resident_cta_limit"])
        after = new["active_matrix_waves"] * min(slot, candidate["resident_cta_limit"])
        if min(partitions, after) < min(partitions, before):
            return "lost-normal-matrix-issue-partitions"
        if (reference["width"] != candidate["width"] and before > after and
                (any(old["overflow_words_per_lane"]) or any(new["overflow_words_per_lane"]))):
            return "lost-normal-ready-wave-reserve-under-register-overflow"
    return None


def _synchronous_local_only(module, *, priced_scans=False):
    present = set()
    module.walk(lambda op: present.add(op.get_name()))
    # Other scratch sources follow HCU's AllocationAnalysis. Ordinary
    # reduction scratch is checked by the per-region native price. Async
    # routes have a distinct wait insertion path.
    if not priced_scans and "tt.scan" in present:
        return False
    return not any("async" in op or "wait" in op or op in {
        "tt.call", "func.call", "tt.gather", "tt.histogram",
        "tt.atomic_rmw", "tt.atomic_cas", "ttng.tensormap_create", "ttg.warp_specialize",
        "hcug.init_barrier", "hcug.arrive_barrier",
    } for op in present)


def _operand_drain(terms, producers, barrier_latency):
    """Longest qualified operand tail after its reserved issue and fences."""
    return max((max(0., stage["dependency_ns"] - stage["issue_ns"] -
                    stage["cta_barriers"] * barrier_latency)
                for term in terms if term["operation"] in producers
                for stage in (term["bounds"][1],)), default=0.)

def price_normal_regions(arm, profile, scheduler_slots, mode, overlap, *, spill_mode="none", ctas_per_cu=None,
                         symbolic_matrix=False):
    """Charge resource issue and DAG readiness once at each physical end."""
    resident = min(scheduler_slots, arm["resident_cta_limit"])
    issue = min(profile["partitions"], arm["width"] * resident)
    caps, params = profile["caps"], profile["parameters"]
    first_use = overlap.startswith("first-use-")
    overlap = overlap.removeprefix("first-use-")
    index = int(overlap != "issue-ready")
    normal_profile = profile | {"normal_lds_endpoint": index, "normal_width": arm["width"],
                                "normal_single_resident": arm.get("hardware_resident_cta_limit") == 1,
                                "normal_resident_ctas_in_price": resident}
    local = scoped_transport(arm["closure"], normal_profile, issue, arm["normal_shared_bytes"],
                             allow_explicit_intervals=arm["synchronous_local_only"])
    calibrated = [(region, entry["operation"]) for region, terms in local.items() for entry in terms
                  if entry["bounds"][0].get("calibration")]
    if calibrated:
        arm["measured_lds8_sites"] = sorted(calibrated)
    has_independent_stages = any(term["kind"] == "explicit-local-interval"
                                 for terms in local.values() for term in terms)
    exact_sync = arm.get("exact_normal_sync") if has_independent_stages else None
    dot_work, work, memory = arm["dot_regions"], arm["physical_regions"], arm["memory_regions"]
    scans = arm.get("scan_regions", {})
    spill = arm["register_pressure"]["spill_work"]["scenarios"][spill_mode] if spill_mode != "none" else {}
    tariffs = matrix_tariffs(profile)
    grid = arm["grid_ctas"]
    waves_of_ctas = ceil(grid / caps["compute_units"]) if ctas_per_cu is None else ctas_per_cu
    result = {}
    for region in work.keys() | local.keys() | dot_work.keys() | scans.keys() | spill.keys():
        items = work.get(region, {})
        terms = local.get(region, ())
        dots = dot_work.get(region, ())
        alu = (_nonnegative(items.get("valu_ns_cu", 0))
               + _nonnegative(items.get("unclassified_scalar_wave_groups", 0)) * caps["wave_size"]
               / params["local_compute_rate"])
        shuffle = (_nonnegative(items.get("shuffle_wave_words", 0)) * caps["wave_size"] * 4
                   / params["wave_exchange_bandwidth"])
        packet, payload = memory.get(region, {}).get(mode, (0., 0.))
        vm_issue = packet * params["global_batch_interval"] / issue
        link = payload * grid / params["global_bandwidth"]
        if symbolic_matrix:
            from ...scheduling.matrix_pipeline import _matrix_work as matrix_terms

            geometry = [dot for dot in arm["matrix_geometry"] if dot["region"] == region]
            (issue_ns, issue_axes), _, (ready_ns, ready_axes) = matrix_terms(
                geometry, tariffs, arm["width"], profile["partitions"], waves_of_ctas, resident, index)
            matrix_issue, matrix_ready = issue_ns / waves_of_ctas, ready_ns / waves_of_ctas
        else:
            matrix_issue, matrix_ready = matrix_cost(dots, tariffs, arm["width"], profile["partitions"],
                                                      waves_of_ctas, resident, index)
        scan_stages = [scan_prices(scan, profile, issue, arm["normal_shared_bytes"])[index]
                       for scan in scans.get(region, ())]
        stages = [stage["bounds"][int(index and stage["kind"] != "explicit-local-interval")]
                  for stage in terms]
        service_issue = fsum(stage["issue_ns"] for stage in stages + scan_stages)
        readiness = [max(stage["issue_ns"], stage["dependency_ns"]) for stage in stages + scan_stages]
        sync = _nonnegative(items.get("cta_barriers", 0))
        phased_sync = fsum(stage["cta_barriers"] for stage in stages)
        residual = sync if index else max(0., sync - phased_sync)
        inserted = exact_sync["per_region_inserted"].get(region, 0) if exact_sync else 0
        overhead = (residual + inserted) * params["barrier_latency"]
        # Completion and issue count the same operation from different angles.
        # On each endpoint use the larger service, rather than adding them.
        scratch_issue, scratch_ready = price_spill_words(spill.get(region), arm["width"], issue,
                                                        PRIVATE_SCRATCH, overlap)
        shared_issue = alu + shuffle + matrix_issue + service_issue + vm_issue + scratch_issue
        serial_path = matrix_ready + (fsum(readiness) if index else max(readiness, default=0.)) + scratch_ready
        if first_use:
            # Only issue already present on this branch can hide readiness.
            # Leave link and dependency branches intact and take their max.
            if symbolic_matrix or mode == "segment-upper":
                raise ValueError("unbound-first-use-endpoint")
            dot_issue = (matrix_cost([dot], tariffs, arm["width"], profile["partitions"],
                                     waves_of_ctas, resident, index)[0] for dot in dots)
            wait = region_wait(arm["first_use_windows"].get(region), params, issue, mode, terms, index, dot_issue)
            if mode == "nominal" and scheduler_slots == 1 and not index and spill_mode == "none":
                arm.setdefault("_nominal_wait_ns", {})[region] = wait
            if wait is not None:
                shared_issue += wait
        issue_span = (shared_issue + overhead) * waves_of_ctas
        ready_span = (serial_path + overhead) * waves_of_ctas
        value = max(issue_span, ready_span, link)
        if symbolic_matrix:
            lower_terms = [(issue_span, issue_axes), (ready_span, ready_axes), (link, Counter())]
        if overlap == "operand-ready" and resident == 1:
            drain = _operand_drain(terms, arm.get("direct_operand_stages", {}).get(region, ()),
                                   params["barrier_latency"])
            value = max(value, (shared_issue + overhead + drain) * waves_of_ctas)
            if symbolic_matrix:
                lower_terms.append(((shared_issue + overhead + drain) * waves_of_ctas, issue_axes))
        upper = value
        if has_independent_stages:
            if items.get("cross_wave_reduce_invocations", 0):
                raise ValueError("unpriced cross-wave reduction LDS alongside independent stages")
            unbound = [stage for stage in terms if stage["kind"] == "explicit-local-interval"]
            # No dependence or overlap correlation is assumed across arms.
            # Charge the independent operations' full ready span including
            # an inter-op membar upper bound anywhere in this arm.
            possible_fences = (0 if exact_sync else
                               fsum(stage.get("possible_membar_sites", 0) for stage in terms))
            fence_cost = possible_fences * params["barrier_latency"]
            base_ready = fsum(max(stage["bounds"][index]["dependency_ns"], stage["bounds"][index]["issue_ns"])
                              for stage in terms if stage["kind"] != "explicit-local-interval")
            full_ready = (base_ready + fsum(stage["bounds"][1]["dependency_ns"] for stage in unbound)
                          + fsum(stage["dependency_ns"] for stage in scan_stages))
            full_issue = (shared_issue + overhead + fence_cost) * waves_of_ctas
            full_serial = (matrix_ready + full_ready + overhead + fence_cost + scratch_ready) * waves_of_ctas
            upper = max(value, full_issue, full_serial)
        if symbolic_matrix:
            upper_terms = list(lower_terms)
            if has_independent_stages:
                upper_terms.extend(((full_issue, issue_axes), (full_serial, ready_axes)))
            result[region] = tuple(tuple((_nonnegative(value), axes) for value, axes in terms)
                                   for terms in (lower_terms, upper_terms))
        else:
            result[region] = (_nonnegative(value), _nonnegative(upper))
    return result

def _supported_spill_modes(reference, candidate):
    if PRIVATE_SCRATCH is None:
        return ("none",)
    modeled = zip(SPILL_MODES[1:], ("packed_unaccounted_pressure_words", "unpacked_unaccounted_pressure_words"),
                  strict=True)

    def missing(arm, key):
        pressure = arm.get("register_pressure", {})
        result = pressure.get("spill_work", {}).get(key)
        if result is None:
            return any(pressure.get("overflow_words_per_lane", (1,)))
        return bool(result)

    return ("none", *(mode for mode, key in modeled if not any(missing(arm, key) for arm in (reference, candidate))))


def _unpriced_spill_risk(reference, candidate, maps, supported):
    if supported == SPILL_MODES:
        return None
    works = [arm["register_pressure"].get("spill_work", {}) for arm in (reference, candidate)]
    if all("pressure_by_normal_region" in work for work in works):
        comparison = compare_uncovered_pressure(*works, maps)
    else:
        comparison = dict(nonincrease=False, reason="unbound-normal-pressure-region")
    if comparison["nonincrease"] is not True:
        # Missing traffic cannot supply a zero candidate cost. The direction
        # of pressure is known, but the amount of additional scratch is not.
        comparison.update(candidate_extra_scratch_cost_upper_ns=None, unbounded_extra_cost=True)
    return comparison


def _regional_prices(arm, profile, slots, memory_mode, overlap, spill_mode):
    cache = arm.setdefault("_regional_price_cache", {})
    key = min(slots, arm["resident_cta_limit"]), memory_mode, overlap, spill_mode
    if key not in cache:
        keywords = {"spill_mode": spill_mode} if spill_mode != "none" else {}
        cache[key] = price_normal_regions(arm, profile, slots, memory_mode, overlap, **keywords)
    return cache[key]


def _heavy_loop_quote(reference, candidate, maps, source, profile):
    from itertools import product
    from ...analysis.heavy_load_order import affine_visit_prices, certified_crossing, only_dynamic_axis, order_evidence

    domains = source.get("dynamic_visit_domains", {})
    if len(domains) != 1 or any(mapping["private_attachments"] or not mapping["signed_loops"] for mapping in maps):
        return None
    logical_loop, visits = next(iter(domains.items()))
    if any(not any(match["source"] == logical_loop and match["kind"] == "loop" and match["count"] is None
                   for match in mapping["shared_controls"]) for mapping in maps):
        return None
    tree = source["source_tree"]
    axis = only_dynamic_axis(tree)
    if axis is None:
        return None
    scenarios = {}
    shared_modes = _supported_spill_modes(reference, reference)
    if not set(shared_modes) <= set(_supported_spill_modes(reference, candidate)):
        return None
    slots = min(reference["balanced_ctas_per_cu"], profile["caps"]["max_ctas_per_cu"])
    for count, mode, overlap, spill in product(range(1, slots + 1), MEMORY_MODES, OVERLAP_MODES, shared_modes):
        quotes = []
        for arm, mapping in zip((reference, candidate), maps, strict=True):
            regions = _regional_prices(arm, profile, count, mode, overlap, spill)
            if set(mapping["nonempty_regions"]) - regions.keys():
                return None
            prices = project_visit_costs(mapping, regions)
            quotes.append(tuple(affine_visit_prices(tree, prices, axis, bound) for bound in (0, 1)))
        scenarios[f"slots-{count}/{mode}/{overlap}/{spill}"] = quotes
    order = order_evidence(visits, {name: pair[0][0] for name, pair in scenarios.items()},
                           {name: pair[1][1] for name, pair in scenarios.items()}, scope=dict(
                               normal_default=reference["normal_sha256"], source=source["source_sha256"],
                               context=source["context_sha256"], tree=tree, kind=POLICY))
    if order is not None:
        order["crossings_with_default"] = {name: crossing for name, pair in scenarios.items()
                                           if (crossing := certified_crossing(visits, pair[1], pair[0]))}
    return order


def _operand_visit_axes(arm, mapping):
    """Identify the exact shared logical visits covered by the operand proof."""
    if mapping.get("proved") is not True:
        return None
    axes = Counter()
    for region, producers in arm.get("direct_operand_stages", {}).items():
        terms = mapping["region_map"].get(region)
        if not terms or not producers:
            return None
        for term in terms:
            token, multiplier = term["token"], term["multiplier"]
            if type(token) is not str or not token or type(multiplier) is not int or multiplier <= 0:
                return None
            axes[token, multiplier] += 1
    return axes or None


def _project_pair(reference, candidate, maps, paired, profile, *, include_spill_stress=False,
                  memory_modes=MEMORY_MODES, absolute=None, required_regions=None, first_use=False):
    from itertools import product

    scenarios = {}
    bindings = set()
    # The common variable is an available scheduler budget. Each arm limits
    # its own occupancy; the physical cap is not a claim about actual waves.
    max_slots = max(reference["resident_cta_limit"], candidate["resident_cta_limit"])
    has_spill_model = (PRIVATE_SCRATCH is not None and any(
        any(arm.get("register_pressure", {}).get("spill_work", {}).get("scenarios", {}).values())
        for arm in (reference, candidate)))
    spill_modes = _supported_spill_modes(reference, candidate) if has_spill_model else ("none",)
    if has_spill_model and include_spill_stress:
        spill_modes = (*SPILL_MODES, SPILL_STRESS)

    def weighted(arm, mapping, slots, memory_mode, overlap, spill_mode):
        regional = _regional_prices(arm, profile, slots, memory_mode, overlap, spill_mode)
        return project_visit_costs(mapping, regional), regional.keys()

    left_axes, right_axes = (_operand_visit_axes(arm, mapping)
                            for arm, mapping in zip((reference, candidate), maps, strict=True))
    has_paired_operand_path = left_axes is not None and left_axes == right_axes
    for slots in range(1, max_slots + 1):
        paired_limits = tuple(min(slots, arm["resident_cta_limit"]) for arm in (reference, candidate))
        if paired_limits in bindings:
            continue
        bindings.add(paired_limits)
        cases = OVERLAP_MODES + ("operand-ready",) if slots == 1 and has_paired_operand_path else OVERLAP_MODES
        if first_use:
            cases = tuple("first-use-" + mode for mode in OVERLAP_MODES)
        for memory_mode, overlap, spill_mode in product(memory_modes, cases, spill_modes):
            if overlap == "operand-ready" and memory_mode == "segment-upper":
                continue
            (left, left_regions), (right, right_regions) = (
                weighted(arm, mapping, slots, memory_mode, overlap, spill_mode)
                for arm, mapping in zip((reference, candidate), maps, strict=True))
            prices = {}
            for token in paired["priced_region_ids"]:
                lo, hi = left.get(token, (0., 0.))
                next_lo, next_hi = right.get(token, (0., 0.))
                prices[token] = (lo - next_hi, hi - next_lo)
            name = f"slots-{slots}-{paired_limits[0]}-{paired_limits[1]}/{memory_mode}/{overlap}"
            if has_spill_model:
                name += f"/spill-{spill_mode}"
            scenarios[name] = prices
            if absolute is not None:
                # A refined quote can replace the coarse row for this key.
                absolute.pop(name, None)
                if required_regions is not None and all(
                        required <= priced for required, priced in zip(required_regions,
                                                                       (left_regions, right_regions), strict=True)):
                    absolute[name] = left, right
    return scenarios


def _project_matrix_pipeline(reference, candidate, maps, paired, profile, pipeline, required_regions):
    """Add complete operand-pipeline endpoints to the whole source-visit quote."""
    from ...scheduling.matrix_pipeline import source_pipeline_windows

    scenarios, absolute = {}, {}
    if required_regions is None or profile.get("arch") != "gfx936":
        return scenarios, absolute
    modes = _supported_spill_modes(reference, candidate)
    for (count, residents, memory, endpoint), bounds in source_pipeline_windows(pipeline).items():
        overlap = OVERLAP_MODES[endpoint]
        for spill in modes:
            quote = []
            for arm, mapping, resident, required, additions in zip(
                    (reference, candidate), maps, residents, required_regions, bounds, strict=True):
                regional = price_normal_regions(arm, profile, resident, memory, overlap, spill_mode=spill,
                                                ctas_per_cu=count)
                if (required | additions.keys()) - regional.keys():
                    return {}, {}
                for region, (low, high) in additions.items():
                    prior_low, prior_high = regional[region]
                    # This envelope covers the same matrix, VMEM and LDS
                    # work as the base quote. It adds a constraint on the
                    # ready window and no second charge for those operations.
                    regional[region] = max(prior_low, low), max(prior_high, high)
                quote.append(project_visit_costs(mapping, regional))
            name = f"matrix-pipeline/ctas-{count}/resident-{residents[0]}-{residents[1]}/{memory}/{overlap}/spill-{spill}"
            left, right = quote
            scenarios[name] = {}
            for token in paired["priced_region_ids"]:
                low, high = left.get(token, (0., 0.))
                next_low, next_high = right.get(token, (0., 0.))
                scenarios[name][token] = low - next_high, high - next_low
            absolute[name] = left, right
    return scenarios, absolute


def _project_symbolic_matrix_pipeline(reference, candidate, maps, paired, profile, pipeline):
    """Prove signed whole-source differences with unpriced matrix axes intact."""
    from ...scheduling.matrix_pipeline import _difference, source_pipeline_windows

    arms = reference, candidate
    if profile.get("arch") != "gfx936" or any("nonempty_regions" not in mapping for mapping in maps):
        return {}
    regions = [tuple(section["regions"]) for section in pipeline["regions"]]
    tokens = set(paired["priced_region_ids"])
    visits = []
    for left, right in regions:
        a, b = (mapping["region_map"][region] for mapping, region in zip(maps, (left, right), strict=True))
        if not a or a != b:
            return {}
        visits.append(a)
    scenarios = {}
    windows = source_pipeline_windows(pipeline, symbolic=True)
    for (count, residents, memory, endpoint), bounds in windows.items():
        overlap = OVERLAP_MODES[endpoint]
        for spill in _supported_spill_modes(reference, candidate):
            regional = []
            for arm, mapping, resident, additions in zip(arms, maps, residents, bounds, strict=True):
                prices = price_normal_regions(arm, profile, resident, memory, overlap, spill_mode=spill,
                                              ctas_per_cu=count, symbolic_matrix=True)
                if (set(mapping["nonempty_regions"]) | additions.keys()) - prices.keys():
                    return {}
                for region, terms in additions.items():
                    prices[region] = tuple(a + b for a, b in zip(prices[region], terms, strict=True))
                regional.append(prices)
            differences = defaultdict(list)
            for (left, right), bindings in zip(regions, visits, strict=True):
                a, b = (prices.pop(region) for prices, region in zip(regional, (left, right), strict=True))
                low, high = _difference(a[0], b[1]), _difference(b[0], a[1])
                if low is None or high is None:
                    return {}
                for binding in bindings:
                    weight = binding["multiplier"]
                    if type(weight) is not int or weight < 0:
                        return {}
                    differences[binding["token"]].append((weight * low, -weight * high))
            other_regions = []
            for mapping, prices in zip(maps, regional, strict=True):
                if any(axes for quote in prices.values() for branch in quote for _, axes in branch):
                    return {}
                other_regions.append(project_visit_costs(mapping, {
                    region: tuple(max(value for value, _ in branch) for branch in quote)
                    for region, quote in prices.items()
                }))
            a, b = other_regions
            if (differences.keys() | a.keys() | b.keys()) - tokens:
                return {}
            name = f"matrix-symbolic/ctas-{count}/resident-{residents[0]}-{residents[1]}/{memory}/{overlap}/spill-{spill}"
            scenarios[name] = {}
            for token in paired["priced_region_ids"]:
                lo, hi = a.get(token, (0., 0.))
                next_lo, next_hi = b.get(token, (0., 0.))
                samples = [(lo - next_hi, hi - next_lo), *differences[token]]
                scenarios[name][token] = tuple(map(fsum, zip(*samples, strict=True)))
    return scenarios


def _segment_scenario(name):
    return "/segment-upper/" in name


def _nonsector_regressions(certificate, scenarios):
    from .shared_loop_cost import compare_same_control

    independent = {name: data for name, data in scenarios.items() if not _segment_scenario(name)}
    prices = compare_same_control(certificate, independent,
                                  require_unknown=False, require_strict_scenarios=False)
    return [name for name, result in prices.get("scenarios", {}).items()
            if result["negative_unbounded"] or
            (result["minimum_delta_ns"] is not None and result["minimum_delta_ns"] < 0)]


def compare_frozen_pool(source, baseline, rows, options, grid, native, load_normal, measure_lds, lineage,
                        *, audit_all_segments=False):
    """Compare independent prices; audit mode refines all applicable sector pairs."""
    from .shared_loop_cost import compare_same_control

    if (lineage is None or lineage.get("layout_only") is not True or baseline is None or
            load_normal is None or "tt.dot" not in source.str_nodebug()):
        return None
    rows = [row for row in rows if row is not baseline and row.get("materialized_input_sha256")]
    if not rows:
        return None
    report = dict(policy=POLICY, reference=None, candidates=[], lineage=lineage,
                  service_measurement="independent-normal-ttgir-with-source-visit-counts",
                  occupancy_assumed=False, segment_refinement_mode="audit-all" if audit_all_segments else "on-demand")
    source_sha = lineage["source_sha256"]
    ctx = options.layout_execution_context
    try:
        profile = physical_profile(options)
        source_contract = observe_source_visits(source, native, ctx, source_sha256=source_sha,
                                                observe_active_path=True)
    except (AttributeError, KeyError, ValueError, RuntimeError, TypeError) as error:
        report["candidates"] = [dict(num_warps=row["num_warps"], trial=row["trial"],
                                     first_block="source-visits", reason=str(error)) for row in rows]
        return report

    def observe(row):
        arm_id = "off" if row is baseline else f"W{row['num_warps']}/t{row['trial']}"
        module = load_normal(row)
        mapping = None
        if module is None:
            return None, None, None, "normal-ttgir", "missing-verified-normal-ttgir"
        mapping = map_normal_visits(source_contract, module, native, ctx, source_sha256=source_sha, arm_id=arm_id)
        if not mapping.get("proved"):
            return None, mapping, None, "normal-visit-map", mapping["reason"]
        try:
            try:
                price = estimate_normal_arm(module, row, options, grid, native, measure_lds, profile)
            except ValueError as missing_tariff:
                if not str(missing_tariff).startswith("missing-normal-matrix-instruction-tariff:"):
                    raise
                try:
                    price = estimate_normal_arm(module, row, options, grid, native, measure_lds, profile,
                                                inspect_unpriced_matrix=True)
                except (AttributeError, KeyError, ValueError, RuntimeError, TypeError, OSError):
                    raise missing_tariff
        except (AttributeError, KeyError, ValueError, RuntimeError, TypeError, OSError) as error:
            return None, mapping, None, "normal-service-price", str(error)
        if price["normal_sha256"] != mapping["normal_sha256"]:
            return None, mapping, None, "normal-identity", "normal-arm-mapping-and-price-differ"
        if missing := price.get("missing_matrix_tariffs"):
            price = attach_normal_sync_prices(price, module, options, native)
            if mapping.get("private_attachments") and not price.get("ordinary_price_controls"):
                price["ordinary_price_controls"] = matrix_controls(module, native, ctx, mapping)
            return price, mapping, module, "normal-service-price", f"missing-normal-matrix-instruction-tariff:{missing[0]}"
        price = attach_normal_sync_prices(price, module, options, native)
        if mapping.get("private_attachments") and not price.get("ordinary_price_controls"):
            price["ordinary_price_controls"] = matrix_controls(module, native, ctx, mapping)
        return price, mapping, module, None, None

    reference, reference_map, reference_module, reference_block, reference_reason = observe(baseline)
    if reference is None:
        report["reference"] = dict(first_block=reference_block, reason=reference_reason)
        report["candidates"] = [dict(num_warps=row["num_warps"], trial=row["trial"],
                                     first_block="reference-" + reference_block, reason=reference_reason) for row in rows]
        return report
    evidence = ("normal_sha256", "normal_shared_bytes", "resident_cta_limit", "hardware_resident_cta_limit",
                "balanced_ctas_per_cu", "width", "register_pressure")
    report["reference"] = {name: reference[name] for name in evidence}
    if reference_block:
        report["reference"].update(first_block=reference_block, reason=reference_reason)
    if "matrix_geometry" in reference:
        report["reference"].update({key: reference[key] for key in ("matrix_geometry", "issue_residency", "partitions")})
    report["reference"]["matrix_issue_per_partition"] = _matrix_issue_per_partition(reference, profile["partitions"])
    if domains := source_contract.get("dynamic_visit_domains"):
        report["loop_visit_domains"] = {key: dict(minimum=domain.minimum, maximum=domain.maximum)
                                         for key, domain in domains.items()}
    qualified = {}
    refined_reference = None
    reference_status = "not-requested"
    segment_arms = 0

    def refine(arm, module):
        nonlocal segment_arms
        if arm.get("segment_geometry_applicable"):
            segment_arms += 1
        return refine_normal_segment_prices(arm, module, options, native)

    if audit_all_segments and reference_block is None:
        refined_reference, reference_status = refine(reference, reference_module)
    for row in rows:
        pipeline_pair = row["num_warps"] != reference["width"] and row["trial"] == 0
        if reference_block and not pipeline_pair:
            report["candidates"].append(dict(num_warps=row["num_warps"], trial=row["trial"], admitted=False,
                                             first_block="reference-" + reference_block, reason=reference_reason))
            continue
        candidate, candidate_map, candidate_module, block, reason = observe(row)
        entry = dict(num_warps=row["num_warps"], trial=row["trial"], admitted=False, first_block=block, reason=reason)
        report["candidates"].append(entry)
        if candidate is None:
            continue
        entry.update({name: candidate[name] for name in evidence})
        if "matrix_geometry" in candidate:
            entry.update({key: candidate[key] for key in ("matrix_geometry", "issue_residency", "partitions")})
        entry["matrix_issue_per_partition"] = _matrix_issue_per_partition(candidate, profile["partitions"])
        if reference_block:
            entry.update(first_block="reference-" + reference_block, reason=reference_reason)
        if pipeline_pair and (reference_block or block):
            from ...scheduling.matrix_pipeline import compare_matrix_pipeline

            maps = reference_map, candidate_map
            try:
                pipeline_control = pair_visit_mappings(*maps)
                correlated = correlate_price_controls(reference.get("ordinary_price_controls"),
                                                      candidate.get("ordinary_price_controls"), maps)
                if correlated is not None:
                    correlated_maps, pipeline_control = correlated
                    maps = tuple(mapped | {"nonempty_regions": original["nonempty_regions"]}
                                 for mapped, original in zip(correlated_maps, maps, strict=True))
                entry["matrix_pipeline_control_sha256"] = pipeline_control["control_sha256"]
                pipe = compare_matrix_pipeline(reference, candidate, maps, profile)
                entry["matrix_pipeline"] = pipe
                if not pipe["available"]:
                    continue
                guard = physical_regression(reference, candidate, profile["partitions"])
                supply = compare_supply(reference, candidate, maps, profile)
                if supply is not None:
                    entry["matrix_supply"] = supply
                if guard and supply and supply["compensated"]:
                    supply["replaced_width_guard"] = guard
                    guard = None
                spill = _unpriced_spill_risk(reference, candidate, maps, _supported_spill_modes(reference, candidate))
                if guard or (spill and spill.get("unbounded_extra_cost")):
                    entry.update(physical_guard=guard, uncovered_spill_pressure_comparison=spill)
                    continue
                signed = _project_symbolic_matrix_pipeline(reference, candidate, maps, pipeline_control, profile, pipe)
                pipe["symbolic_source_scenarios"] = sorted(signed)
                if not signed:
                    continue
                result = compare_same_control(pipeline_control | {"operations": []}, signed,
                                              require_unknown=False, require_strict_scenarios=True)
                pipe["symbolic_source_result"] = result
                if not result["admitted"] or any(point["minimum_delta_ns"] <= 0
                                                  for point in result["scenarios"].values()):
                    continue
                entry.update(result, policy=POLICY, first_block=None, reference_normal_sha256=reference["normal_sha256"],
                             shared_logical_visits=True, symbolic_nonregression=True, region_deltas_ns=signed,
                             cross_width=True, uncovered_spill_pressure_comparison=spill,
                             visit_binding=dict(reference=baseline.get("normal_ttgir_sha256"),
                                                candidate=row.get("normal_ttgir_sha256"), scenarios=sorted(signed),
                                                control=pipeline_control["control_sha256"],
                                                context=lineage.get("context_sha256"),
                                                program=lineage.get("fixed_program_sha256")))
            except (ArithmeticError, KeyError, ValueError, RuntimeError, TypeError) as error:
                entry["matrix_pipeline_control_failure"] = str(error)
                if "matrix_pipeline" not in entry:
                    entry["matrix_pipeline"] = compare_matrix_pipeline(reference, candidate, maps, profile)
        if reference_block or block:
            continue
        priced_reference, priced_candidate = reference, candidate
        skip_reason = None
        negative_scenarios = []
        candidate_status = "not-requested"
        if audit_all_segments:
            priced_candidate, candidate_status = refine(candidate, candidate_module)
        try:
            maps = reference_map, candidate_map
            paired = pair_visit_mappings(*maps)
            original = paired["control_sha256"]
            refined = correlate_price_controls(reference.get("ordinary_price_controls"),
                                               candidate.get("ordinary_price_controls"), maps)
            if refined is not None:
                maps, paired = refined
            # Every common or arm-private token is assigned an explicit price,
            # including a zero only when that verified arm has no work there.
            certificate = paired | {"operations": []}
            supported = _supported_spill_modes(reference, candidate)
            invalid = tuple(f"/spill-{mode}" for mode in (*SPILL_MODES, SPILL_STRESS) if mode not in supported)
            supply = compare_supply(reference, candidate, maps, profile)
            if supply is not None:
                entry["matrix_supply"] = supply
            guard = physical_regression(reference, candidate, profile["partitions"])
            if guard and supply and supply["compensated"]:
                # Only the width veto is discharged. Check scratch and the
                # signed cost of every path separately below.
                supply["replaced_width_guard"] = guard
                guard = None
            spill_pressure = _unpriced_spill_risk(reference, candidate, maps, supported)
            unpriced_increase = bool(spill_pressure and spill_pressure.get("unbounded_extra_cost"))

            absolute = {}
            required = (tuple(set(mapping["nonempty_regions"]) for mapping in (reference_map, candidate_map))
                        if all("nonempty_regions" in mapping for mapping in (reference_map, candidate_map)) else None)
            quotations = _project_pair(reference, candidate, maps, paired, profile, include_spill_stress=True,
                                       absolute=absolute, required_regions=required)
            applicable = reference.get("segment_geometry_applicable") or candidate.get("segment_geometry_applicable")
            if applicable:
                if guard:
                    skip_reason = "physical-guard"
                elif unpriced_increase:
                    skip_reason = "unbounded-unpriced-spill-increase"
                else:
                    negative_scenarios = _nonsector_regressions(
                        certificate, {key: value for key, value in quotations.items() if not key.endswith(invalid)})
                    if negative_scenarios:
                        skip_reason = "nonsector-regression"
                if audit_all_segments or skip_reason is None:
                    if refined_reference is None:
                        refined_reference, reference_status = refine(reference, reference_module)
                    priced_reference = refined_reference
                    if not audit_all_segments:
                        priced_candidate, candidate_status = refine(candidate, candidate_module)
                    if "tightened" in (reference_status, candidate_status):
                        quotations.update(_project_pair(priced_reference, priced_candidate, maps, paired, profile,
                                                        include_spill_stress=True, memory_modes=("segment-upper",),
                                                        absolute=absolute, required_regions=required))
                    status = "evaluated"
                    applied_reference = reference_status
                else:
                    status = "skipped"
                    applied_reference = candidate_status = "coarse"
            else:
                status = applied_reference = candidate_status = "not-applicable"
            entry["segment_refinement"] = dict(status=status, cutoff=skip_reason,
                                                negative_scenarios=negative_scenarios,
                                                reference=applied_reference, candidate=candidate_status)
            if pipeline_pair:
                from ...scheduling.matrix_pipeline import compare_matrix_pipeline

                pipe = compare_matrix_pipeline(priced_reference, priced_candidate, maps, profile)
                entry["matrix_pipeline"] = pipe
                pipe["control_sha256"] = paired["control_sha256"]
                try:
                    windows, prices = _project_matrix_pipeline(priced_reference, priced_candidate, maps, paired,
                                                               profile, pipe, required)
                except (ArithmeticError, KeyError, RuntimeError, TypeError, ValueError) as error:
                    pipe["source_price_failure"] = str(error)
                else:
                    pipe["source_price_scenarios"] = sorted(windows)
                    quotations.update(windows)
                    absolute.update(prices)
            scenarios = {key: value for key, value in quotations.items() if not key.endswith(invalid)}
            spill_stress = {key: value for key, value in quotations.items() if key.endswith(invalid)}
            result = compare_same_control(certificate, scenarios, require_unknown=False, require_strict_scenarios=False)
            # Add a sensitivity test only after the original signed proof.
            # It can veto or corroborate an offer, never rescue a failed one.
            if (result["admitted"] and not guard and not unpriced_increase
                    and "first_use_windows" in priced_reference and "first_use_windows" in priced_candidate):
                check_unknown_windows((priced_reference, priced_candidate), maps)
                exposed = _project_pair(priced_reference, priced_candidate, maps, paired, profile,
                                        memory_modes=("nominal", "masked-empty"), absolute=absolute,
                                        required_regions=required, first_use=True)
                scenarios.update(exposed)
                result = compare_same_control(certificate, scenarios, require_unknown=False,
                                              require_strict_scenarios=False)
                entry["first_use_service"] = {
                    key: dict(nominal_single_cta_wait_ns=arm.get("_nominal_wait_ns", {}),
                              regions=arm["first_use_windows"])
                    for key, arm in (("reference", priced_reference), ("candidate", priced_candidate))}
            nominal = {name: data for name, data in scenarios.items() if "/nominal/" in name}
            nominal_result = compare_same_control(paired | {"operations": []}, nominal,
                                                  require_unknown=False, require_strict_scenarios=False)
        except (KeyError, ValueError, RuntimeError, TypeError) as error:
            entry.update(first_block="projected-visit-price", reason=str(error))
            continue
        if spill_pressure is not None:
            entry["uncovered_spill_pressure_comparison"] = spill_pressure
        if spill_stress:
            entry["spill_observed_values_sensitivity"] = compare_same_control(
                paired | {"operations": []}, spill_stress, require_unknown=False, require_strict_scenarios=False)
        entry.update(original_control_sha256=original, refined_price_control=refined is not None,
                     coarse_memory_per_invocation={key: arm.get("memory_inventory", {}) for key, arm in
                                                   (("reference", reference), ("candidate", candidate))},
                     normal_sync_evidence={key: arm.get("exact_normal_sync") for key, arm in
                                           (("reference", reference), ("candidate", candidate))},
                     normal_sync_failure={key: arm.get("normal_sync_failure") for key, arm in
                                          (("reference", reference), ("candidate", candidate))},
                     measured_lds8_sites={key: arm.get("measured_lds8_sites", ()) for key, arm in
                                          (("reference", reference), ("candidate", candidate))},
                     scalar_segment_bound_evidence={key: arm.get("scalar_segment_bound_evidence", ()) for key, arm in
                                                    (("reference", priced_reference), ("candidate", priced_candidate))})
        spill_summary = {}
        for mode in SPILL_MODES:
            selected = [cost for name, cost in result.get("scenarios", {}).items()
                        if name.endswith(f"/spill-{mode}")]
            if selected:
                minima = [row["minimum_delta_ns"] for row in selected]
                spill_summary[mode] = dict(scopes=len(selected),
                                           minimum_ns=None if None in minima else min(minima),
                                           negative_unbounded=any(row["negative_unbounded"] for row in selected),
                                           positive_path_ns=max(row["modeled_positive_path_delta_ns"] for row in selected))
        if spill_summary:
            entry["spill_scenarios"] = spill_summary
        if refined is not None:
            entry["entry_price_paths"] = diagnose_entry_paths(
                paired, scenarios, (reference["dot_regions"], candidate["dot_regions"]), maps)
        from ..exchange.sync import matrix_entry_arms
        from ...diagnostics.path_cost_breakdown import POLICY as PATH_POLICY, path_cost_breakdown

        if scenarios.keys() - absolute.keys():
            entry["path_cost_breakdown"] = dict(available=False, policy=PATH_POLICY,
                                               reason="missing-nonempty-ordinary-region-price")
        else:
            try:
                entry_arms = matrix_entry_arms(certificate, (reference["dot_regions"], candidate["dot_regions"]),
                                               maps) if refined is not None else None
                entry["path_cost_breakdown"] = path_cost_breakdown(certificate, scenarios, absolute,
                                                                  entry_arms=entry_arms)
            except (IndexError, KeyError, OverflowError, TypeError, ValueError) as error:
                entry["path_cost_breakdown"] = dict(available=False, policy=PATH_POLICY, reason=str(error))
        # Record the evaluated scenario universe and both descriptor-bearing
        # identities at the producer. A partial copy is not a signed proof.
        entry["visit_binding"] = dict(
            reference=baseline.get("normal_ttgir_sha256"), candidate=row.get("normal_ttgir_sha256"),
            scenarios=sorted(scenarios), control=certificate["control_sha256"],
            context=lineage.get("context_sha256"), program=lineage.get("fixed_program_sha256"))
        if (not guard and not unpriced_increase and scenarios.keys() <= absolute.keys()
                and result.get("admitted") and all(p.get("minimum_delta_ns") == 0
                                                   for p in result["scenarios"].values())):
            proof = make_active_path_proof(source_contract, certificate, result, scenarios, entry["visit_binding"])
            if proof is not None:
                entry["visit_binding"]["active_path_basis_sha256"] = proof["basis_sha256"]
                entry["active_path_proof"] = proof
        entry.update(result, policy=POLICY, first_block=None if result["admitted"] else "scenario-difference",
                     reference_normal_sha256=reference["normal_sha256"], region_deltas_ns=scenarios,
                     nominal_comparison=nominal_result, cross_width=candidate["width"] != reference["width"],
                     shared_logical_visits=True, symbolic_nonregression=result["admitted"], physical_guard=guard)
        if guard:
            entry.update(admitted=False, first_block="normal-physical-resources", reason=guard)
        elif entry["admitted"] and unpriced_increase:
            entry.update(admitted=False, first_block="normal-price-uncertainty",
                         reason="unbounded-normal-spill-cost-increase")
        if entry["admitted"]:
            qualified[row["num_warps"], row["trial"]] = (priced_candidate, candidate_map)
        if not guard and not unpriced_increase and source_contract.get("dynamic_visit_domains"):
            try:
                order = _heavy_loop_quote(priced_reference, priced_candidate, (reference_map, candidate_map),
                                          source_contract, profile)
            except (KeyError, OverflowError, TypeError, ValueError) as error:
                entry["heavy_loop_order_failure"] = str(error)
            else:
                if order is not None:
                    entry["heavy_loop_order"] = order
    report["pareto_dominance"] = _dominance(qualified, profile)
    report["coverage"] = dict(total=len(rows), independently_priced=sum("region_deltas_ns" in x for x in report["candidates"]),
                              admitted=sum(x["admitted"] for x in report["candidates"]),
                              segment_geometry_arms=segment_arms,
                              segment_geometry_reference=reference_status)
    return report


def _dominance(qualified, profile):
    from itertools import permutations

    from .shared_loop_cost import compare_same_control

    dominates = []
    for worse, better in permutations(sorted(qualified), 2):
        (old, old_map), (new, new_map) = qualified[worse], qualified[better]
        try:
            maps = old_map, new_map
            pair = pair_visit_mappings(*maps)
            refined = correlate_price_controls(old.get("ordinary_price_controls"),
                                               new.get("ordinary_price_controls"), maps)
            if refined is not None:
                maps, pair = refined
            risk = _unpriced_spill_risk(old, new, maps, _supported_spill_modes(old, new))
            if risk and risk.get("unbounded_extra_cost"):
                continue
            scenarios = _project_pair(old, new, maps, pair, profile)
            result = compare_same_control(pair | {"operations": []}, scenarios,
                                          require_unknown=False, require_strict_scenarios=False)
        except (KeyError, ValueError, RuntimeError, TypeError):
            continue
        if result["admitted"]:
            dominates.append(dict(better=better, worse=worse, control_sha256=result["control_sha256"]))
    return dominates


def _heavy_shadow(source_report, admitted):
    scope = (source_report.get("reference") or {}).get("normal_sha256")
    if not scope:
        return None
    quotes = {(row["num_warps"], row["trial"]): row["heavy_loop_order"] for row in source_report["candidates"]
              if row.get("heavy_loop_order") and row.get("reference_normal_sha256") == scope}
    groups = defaultdict(list)
    for row in admitted:
        key = row["num_warps"], row["trial"]
        quote = quotes.get(key)
        if quote is not None:
            groups[quote["basis_sha256"]].append(dict(key=key, worst_time_ratio=quote["worst_time_ratio"],
                startup_ratio_correction=quote.get("startup_ratio_correction", 0.)))
    if not groups:
        return None
    positions = {(row["num_warps"], row["trial"]): rank for rank, row in enumerate(admitted)}
    ranked = [dict(basis_sha256=basis, order=sorted(items, key=lambda item: (
                   item["worst_time_ratio"], item["startup_ratio_correction"], positions[item["key"]])))
              for basis, items in groups.items()]
    return dict(scope=scope, groups=ranked, admitted=len(admitted), priced=sum(len(items) for items in groups.values()))


def freeze_source_order(source_report, pool, event_evidence, resource_report=None):
    """Respect existing complete prices and actual resource regressions."""
    events = {(x["num_warps"], x["trial"]): x for x in event_evidence}
    decisions = {(x["num_warps"], x["trial"]): x for x in pool["decisions"]}
    resources = {(x["num_warps"], x["trial"]): effective_resource_gates(x)
                 for x in (resource_report or {}).get("evidence", {}).get("candidate_admission", ())}
    admitted, rejected = [], []
    for row in source_report["candidates"]:
        if not row.get("admitted"):
            continue
        key = row["num_warps"], row["trial"]
        event, decision = events.get(key), decisions.get(key)
        reason = None
        hard_losses = sorted(resource_capacity_losses(resources.get(key, ())))
        if event is None or decision is None or event["comparable"] or event["blocked"]:
            reason = "complete-or-blocked-event-comparison"
        elif hard_losses:
            reason = "physical-resource-loss:" + "|".join(hard_losses)
        elif decision["comparable"] or decision["blocked"]:
            partial_resource = can_refine_unpriced_resource_work(decision)
            if not partial_resource:
                reason = "complete-or-hard-resource-comparison"
        if reason:
            rejected.append(dict(num_warps=key[0], trial=key[1], reason=reason))
            continue
        admitted.append(dict(
            num_warps=key[0], trial=key[1], materialized_input_sha256=event["materialized_input_sha256"],
            first_visible_wave_budget=event.get("first_visible_wave_budget", key[1]), source=POLICY,
            normal_projection_sha256=row["normal_sha256"], baseline_normal_sha256=row["reference_normal_sha256"],
            control_sha256=row["control_sha256"]))
    eligible = {(item["num_warps"], item["trial"]) for item in admitted}
    dominators = defaultdict(list)
    for proof in source_report.get("pareto_dominance", ()):
        better, worse = tuple(proof["better"]), tuple(proof["worse"])
        if better in eligible and worse in eligible:
            dominators[worse].append(better)
    for key, better in sorted(dominators.items()):
        rejected.append(dict(num_warps=key[0], trial=key[1], reason="dominated-in-source-service-scenarios",
                             dominators=better))
    admitted = [x for x in admitted if (x["num_warps"], x["trial"]) not in dominators]
    admitted.sort(key=lambda x: (x["first_visible_wave_budget"], x["trial"], x["num_warps"],
                                 x["materialized_input_sha256"]))
    shadow = _heavy_shadow(source_report, admitted)
    frozen = dict(policy=POLICY, admitted=admitted, rejected=rejected)
    if shadow is not None:
        frozen["heavy_loop_shadow"] = shadow
    return frozen

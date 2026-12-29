"""Fixed-reference R17 mechanism evidence; no candidate nomination or ranking."""

from hashlib import sha256
import json
from math import prod

from ..core.cost import has_aggregate_execution, valid_cost
from ..registry import R17_ORDER
from .sector_search import bind_normal_fact, normal_tensor_reads_use_buffer, prepare_physical

SCHEMA = "hcu-layout-r17-guard-evidence-v1"

# All historical guards prove a positive, restricted structural comparison.
# Their nonqualification does not establish that a candidate cannot run or
# cannot win a different valid whole-kernel comparison.
GUARD_DOMAINS = {
    "projected-sector-guard": (
        "calibrated Wave64 buffer-read widths/strides, matched pointer phases and residual work",
        "independent read intervals with projected traffic/issue envelope",
    ),
    "projected-collective-guard": (
        "censored collective, estimated-trip collective or observable shared conversion",
        "projected structural work and conditional register capacity",
    ),
    "projected-mmac-guard": (
        "single calibrated FP16 MMAC tile, same logical contraction and visible consumer, removable replicas",
        "independent matrix counter calibration with projected operand/work/capacity",
    ),
    "projected-loop-exchange-guard": (
        "bound repeated CTA collective, matched domains/frequencies and proved removed cross-wave stages",
        "native synchronization/work counts with conditional legacy service prices",
    ),
    "projected-wave-pair-guard": (
        "single CTA per active CU, one versus two waves per issue partition, matched dense FP32 program and boundary",
        "conditional projected arithmetic dependency schedule",
    ),
}

_ERRORS = (ValueError, RuntimeError, KeyError, TypeError, AttributeError, ArithmeticError)


def _key(row):
    return row["num_warps"], row["trial"]


def _identity(row):
    fields = ("num_warps", "trial", "materialized_input_sha256", "input_sha256",
              "physical_input_sha256", "first_visible_wave_budget")
    return {field: row[field] for field in fields if field in row}


def _digest(value):
    return sha256(value.encode()).hexdigest()


def _guard_result(row, applicability, reason, *, qualified=None, cost=None, details=None):
    return dict(_identity(row), applicability=applicability, qualified=qualified,
                hard_reject=False, reason=reason, cost=cost, details=details or {})


def _cost(basis, before, after):
    if before.keys() != after.keys() or not before:
        return None
    if not all(valid_cost(value) for prices in (before, after) for value in prices.values()):
        return None
    ratios = {name: before[name] / after[name] for name in before}
    return dict(basis=basis, time_unit="ns", reference=before, candidate=after,
                scenario_speedups=ratios, conservative_speedup=min(ratios.values()),
                whole_kernel_time=False)


def _structural_cost(before, after):
    def prices(record):
        work = record["work"]
        return dict(nominal=work.get("service_demand_ns"),
                    eight_trip=work.get("eight_trip_demand_ns"))
    return _cost("projected-structural-demand", prices(before), prices(after))


class _ProjectedPool:
    """One disposable projected TTGIR per frozen candidate, shared fact cache."""

    def __init__(self, reference, grid, payload, load, hcu, project, geometry):
        self.reference = reference
        self.grid = grid
        self.payload = payload
        self.load = load
        self.hcu = hcu
        self.project = project
        self.geometry = geometry
        self.records = {}
        self.facts = {}
        self.context = None
        self.projection_calls = 0
        self.fact_queries = {}

    def _project(self, row):
        module, options = self.load(*_key(row))
        if not module.verify() or options.num_warps != row["num_warps"]:
            raise ValueError("invalid frozen module or launch-width mismatch")
        projected = prepare_physical(module, options, row, check_early=True, project_early=self.project)
        if "physical_input_sha256" not in row:
            self.projection_calls += 1
        context = options.layout_execution_context
        if _key(row) == self.reference and self.context is None:
            self.context = context
        if context != self.context:
            raise ValueError("guard comparison mixed launch contexts")
        return dict(row=row, module=module, options=options, projected=projected,
                    context=context, warps=row["num_warps"], grid=self.grid)

    def record(self, row):
        key = _key(row)
        if key not in self.records:
            try:
                self.records[key] = self._project(row)
            except _ERRORS as error:
                self.records[key] = str(error) or type(error).__name__
        record = self.records[key]
        if isinstance(record, str):
            raise ValueError(record)
        return record

    def obtain(self, record, field, fn):
        # Each fact is associated with an exact post-projection input hash.
        cache = self.facts.setdefault(record["projected"], {})
        if field not in cache:
            value = fn()
            if _digest(record["module"].str_nodebug()) != record["projected"]:
                raise ValueError("read-only guard fact changed the projected input")
            if (value.get("input_unchanged") is False or
                    value.get("input_sha256", record["projected"]) != record["projected"]):
                raise ValueError("guard fact differs from the projected TTGIR")
            cache[field] = value
            self.fact_queries[field] = self.fact_queries.get(field, 0) + 1
        return cache[field]

    def native(self, record, field, method, *args):
        return self.obtain(record, field, lambda: json.loads(
            getattr(self.hcu, method)(record["module"], *args)))

    def work(self, record):
        work = self.native(record, "structural_work", "projected_structural_service",
                           record["context"], self.payload, self.grid)
        if "physical_input_sha256" in record["row"]:
            bind_normal_fact(record["module"], record["projected"], work,
                             context=record["context"], profile=self.payload)
        return work

    def sector_geometry(self, record):
        return self.obtain(record, "sector_geometry", lambda: self.geometry(
            record["module"], record["context"], self.grid))

    def collective(self, record):
        return self.native(record, "collective_facts", "early_collective_supply_facts")

    def pressure(self, record):
        return self.native(record, "live_footprint", "early_wave_supply_resources")

    def plan(self, record):
        return self.native(record, "collective_plan", "analyze_current_layout_collective_facts",
                           record["context"])

    def mmac(self, record, pressure=False):
        field = "matrix_with_pressure" if pressure else "matrix_facts"
        return self.native(record, field, "projected_mmac_replica_facts", pressure)

    def buffer(self, record, check):
        # Address passes are mutating. Never run them on the shared projection.
        key = "buffer_mapping"
        cache = self.facts.setdefault(record["projected"], {})
        if key not in cache:
            if "physical_input_sha256" in record["row"]:
                cache[key] = normal_tensor_reads_use_buffer(record["module"])
            else:
                disposable = self._project(record["row"])
                if disposable["projected"] != record["projected"]:
                    raise ValueError("buffer eligibility replay changed the projection")
                cache[key] = bool(check(disposable["module"], disposable["options"]))
            self.fact_queries[key] = self.fact_queries.get(key, 0) + 1
        return cache[key]

    def sector_graph(self, record):
        scenario = json.dumps(dict(schema="early-layout-scenario-v1", program_id=[0, 0, 0],
                                   loop_iterations=[], report_wave_stride=True))
        graph = self.native(record, "sector_graph", "early_sector_graph", record["context"], scenario)
        # The extractor explicitly asks for the immutable projected graph.
        return dict(graph, input_unchanged=True)


def _collective_record(pool, record, *, pressure=False, plan=False):
    result = dict(record, work=pool.work(record), facts=pool.collective(record))
    if pressure:
        result["pressure"] = pool.pressure(record)
    if plan:
        from .collective_fallback import collective_kinds
        result["plan"] = pool.plan(record) if "tt.reduce" in collective_kinds(result["facts"]) else {}
    return result


def _sector_compare(pool, reference, candidate, prices, hardware, resources, partitions):
    from ..backend.addressing import tensor_reads_map_to_buffer
    from ..calibration.sector_services import evaluate, read_service, stripe_improvement
    from ..models.exchange.loop_exchange import residency
    from ..models.matrix.mmac_issue_supply import compare as compare_supply

    row = candidate["row"]
    base_geo, alt_geo = pool.sector_geometry(reference), pool.sector_geometry(candidate)
    if not alt_geo.get("in_scope") or any(scene["unknown"] for scene in alt_geo["scenes"].values()):
        return _guard_result(row, "unknown", "candidate sector geometry unavailable")
    before, after = pool.work(reference), pool.work(candidate)
    if not all(map(has_aggregate_execution, (before, after))):
        return _guard_result(row, "unknown", "aggregate structural work unavailable")
    if before["execution_context_sha256"] != after["execution_context_sha256"]:
        return _guard_result(row, "unknown", "structural work launch context differs")

    paired = {name: (read_service(scene, prices), read_service(alt_geo["scenes"][name], prices))
              for name, scene in base_geo["scenes"].items()}
    matched = all(a[1] == b[1] for a, b in paired.values())
    cost = None
    if matched:
        cost = _cost("calibrated-buffer-read-service-per-CTA",
                     {k: a[0] for k, (a, _) in paired.items()},
                     {k: b[0] for k, (_, b) in paired.items()})
    details = dict(matched_unpriced_residual_work=matched)
    if not stripe_improvement(base_geo, alt_geo):
        return _guard_result(row, "in-domain", "no proved reduction across common pointer phases",
                             qualified=False, cost=cost, details=details)
    evaluated = evaluate((before, base_geo), (after, alt_geo), pool.grid, hardware, prices)
    if evaluated is None:
        return _guard_result(row, "in-domain", "paired read/traffic service envelope did not qualify",
                             qualified=False, cost=cost, details=details)
    details["traffic_envelope"] = evaluated
    if not (pool.buffer(reference, tensor_reads_map_to_buffer) and
            pool.buffer(candidate, tensor_reads_map_to_buffer)):
        return _guard_result(row, "unknown", "ordinary buffer address mapping not verified",
                             cost=cost, details=details)
    records = [dict(x, pressure=pool.pressure(x), work=w)
               for x, w in ((reference, before), (candidate, after))]
    capacity = {pack: [residency(resources, x, pack) for x in records]
                for pack in ("packed", "unpacked")}
    supply = compare_supply(pool.grid, resources["compute_units"], partitions,
                            (reference["warps"], candidate["warps"]), capacity, "single-wave")
    details["conditional_issue_supply"] = supply
    return _guard_result(row, "in-domain", "qualified sector envelope" if supply["qualified"]
                         else "conditional balanced issue supply is not preserved",
                         qualified=supply["qualified"], cost=cost, details=details)


def _collective_compare(pool, reference, candidate, resources):
    from . import collective_fallback as provider

    row = candidate["row"]
    before, after = [_collective_record(pool, record) for record in (reference, candidate)]
    if not all(has_aggregate_execution(x["work"]) for x in (before, after)):
        return _guard_result(row, "unknown", "aggregate collective work unavailable")
    cost = _structural_cost(before, after)
    metrics = provider.compare(after, before, resources)
    if metrics["possible_without_pressure"]:
        before["pressure"] = pool.pressure(reference)
        after["pressure"] = pool.pressure(candidate)
        metrics = provider.compare(after, before, resources)
    qualified = any(metrics.get(field, False) for field in (
        "floor_collective", "observable_shared_conversion", "repeated_collective"))
    return _guard_result(row, "in-domain", "qualified collective comparison" if qualified
                         else metrics.get("reason", "collective work, latency or conditional capacity did not qualify"),
                         qualified=qualified, cost=cost, details=metrics)


def _mmac_compare(pool, reference, candidate, resources, partitions):
    from ..models.matrix import mmac_fallback as provider
    from ..models.matrix.mmac_issue_supply import compare as compare_supply

    row = candidate["row"]
    if candidate["warps"] >= reference["warps"]:
        return _guard_result(row, "outside-domain", "matrix replica removal requires a narrower candidate")
    records = []
    for record in (reference, candidate):
        facts = pool.mmac(record)
        if not facts.get("complete"):
            return _guard_result(row, "unknown", "matrix ownership facts unavailable")
        records.append(dict(record, facts=facts, work=pool.work(record),
                            pressure=pool.mmac(record, True)["encoded_register_pressure"]))
    before, after = records
    cost = _structural_cost(before, after)
    metrics = provider.compare(before, after, pool.grid, resources)
    qualified = metrics["qualifying"]
    if qualified:
        supply = compare_supply(pool.grid, resources["compute_units"], partitions,
                                (reference["warps"], candidate["warps"]),
                                metrics["bounded_resident_cta_scenarios"], "single-wave")
        metrics["conditional_issue_supply"] = supply
        qualified = supply["qualified"]
    return _guard_result(row, "in-domain", "qualified matrix replica evidence" if qualified
                         else metrics.get("reason") or "conditional balanced issue supply is not preserved",
                         qualified=qualified, cost=cost, details=metrics)


def _loop_compare(pool, reference, candidate, resources):
    from ..models.exchange import loop_exchange as provider

    row = candidate["row"]
    before, after = [_collective_record(pool, record, plan=True) for record in (reference, candidate)]
    if not after["plan"].get("available") or not all(has_aggregate_execution(x["work"]) for x in (before, after)):
        return _guard_result(row, "unknown", "bound collective plan or aggregate work is unavailable")
    metrics, _ = provider.price_repeated_exchange(after, before)
    quote = metrics.get("service_prices_ns", {})
    cost = _cost("projected-repeated-collective-service", quote.get("reference", {}), quote.get("candidate", {}))
    if metrics["possible_without_pressure"]:
        before["pressure"] = pool.pressure(reference)
        after["pressure"] = pool.pressure(candidate)
        metrics = provider.apply_capacity(metrics, after, before, resources)
    qualified = metrics["qualified"]
    return _guard_result(row, "in-domain", "qualified repeated-collective comparison" if qualified
                         else metrics.get("reason") or "conditional balanced issue supply is not preserved",
                         qualified=qualified, cost=cost, details=metrics)


def _wave_pair_compare(pool, reference, candidate, profile, hardware, partitions):
    from . import resident_wave_pair as provider
    from ..scheduling.wave_dependency import extract_wave_program

    row = candidate["row"]
    if candidate["warps"] != 2 * partitions:
        return _guard_result(row, "outside-domain", "candidate is not two waves per issue partition")
    records = []
    for record in (reference, candidate):
        graph = pool.sector_graph(record)
        program = extract_wave_program(graph, profile, pool.grid)
        if program.unsupported or not program.groups_per_wave:
            return _guard_result(row, "outside-domain", "outside closed dense FP32 wave program")
        records.append(provider.Candidate(program, graph["resources"],
                                          pool.sector_geometry(record), pool.work(record)))
    metrics = provider.compare(*records, hardware)
    windows = metrics.get("max_partition_completion_ns", {})
    cost = _cost("isolated-arithmetic-partition-window",
                 {key: before for key, (before, _) in windows.items()},
                 {key: after for key, (_, after) in windows.items()})
    return _guard_result(row, "in-domain" if windows or metrics["qualified"] else "outside-domain",
                         metrics["reason"], qualified=metrics["qualified"] if windows or metrics["qualified"] else None,
                         cost=cost, details=metrics)


def collect_guards(rows, default_w, grid, structural_profile, sector_prices, load, *, reference_trial=0):
    """Return independent candidate-local evidence for all five legacy R17 guard mechanisms.

    The loader supplies frozen TTGIR and its width-specific options.
    No ordered winner, alternative ranking, target timing or hardware veto is produced.
    """
    reference_key = default_w, reference_trial
    keys = {_key(row): row for row in rows}
    if len(keys) != len(rows):
        raise ValueError("R17 guard pool contains duplicate candidate identities")
    reference_row = keys.get(reference_key)
    alternatives = [row for row in rows if _key(row) != reference_key]
    guards = {name: dict(scope=GUARD_DOMAINS[name][0], evidence_level=GUARD_DOMAINS[name][1],
                         hard_rejection_allowed=False,
                         hard_rejection_reason="specialized positive condition is not a physical infeasibility proof",
                         comparisons=[]) for name in R17_ORDER}
    result = dict(schema=SCHEMA, reference=_identity(reference_row) if reference_row else
                  dict(num_warps=default_w, trial=reference_trial),
                  guards=guards, target_timings_used=False, target_candidate_timings_used=False,
                  learned_model_used=False, backend_lowering_during_selection=0,
                  reference_available=reference_row is not None, reference_verified=False)

    def unavailable(name, state, reason):
        guards[name]["configuration"] = state
        guards[name]["comparisons"] = [_guard_result(row, "unknown", reason) for row in alternatives]

    if reference_row is None or not structural_profile:
        reason = "missing frozen reference" if reference_row is None else "structural guard profile not configured"
        for name in guards:
            unavailable(name, "unavailable", reason)
        return result
    from triton._C.libtriton import hcu
    from . import collective_fallback as collective
    from ..models.exchange import loop_exchange as loop
    from ..models.matrix import mmac_fallback as mmac
    from .sector_search import geometry, project, validate_prices

    try:
        profile = json.loads(structural_profile)
        hardware = profile["hardware_profile"]
        if (hardware["target"] != "gfx936" or hardware["wave_size"] != 64 or len(grid) != 3 or
                any(type(n) is not int or n <= 0 for n in grid)):
            raise ValueError("guard profile or launch outside gfx936 Wave64 scope")
        resources = collective.hardware_resources(structural_profile)
    except _ERRORS as error:
        for name in guards:
            unavailable(name, "unavailable", str(error))
        return result
    partitions = profile.get("compute_partitioning", {}).get("count")
    pool = _ProjectedPool(reference_key, grid, structural_profile, load, hcu, project, geometry)
    result["structural_profile_sha256"] = _digest(structural_profile)
    if isinstance(sector_prices, str) and sector_prices:
        result["sector_price_sha256"] = _digest(sector_prices)
    try:
        reference = pool.record(reference_row)
    except _ERRORS as error:
        for name in guards:
            unavailable(name, "unavailable", str(error))
        return result
    result["reference_verified"] = True
    result["reference"]["projected_sha256"] = reference["projected"]
    result["guards"]["projected-mmac-guard"]["independent_counter_evidence_sha256"] = mmac.CALIBRATION_SHA256

    for name in R17_ORDER:
        entry = guards[name]
        entry["configuration"] = "configured"
        scope_reason = None
        candidate_error = None
        try:
            if name == "projected-sector-guard":
                if not isinstance(sector_prices, str) or not sector_prices:
                    raise ValueError("sector price table not configured as a JSON payload")
                if type(partitions) is not int or partitions <= 0:
                    raise ValueError("conditional issue partitioning not configured")
                prices = validate_prices(sector_prices)
                geo = pool.sector_geometry(reference)
                if not geo.get("in_scope") or any(s["unknown"] for s in geo["scenes"].values()):
                    candidate_error = "reference sector geometry is unresolved or outside the buffer-read domain"
                elif not all(any(b["effect"]=="read" and b["lane_stride"] is not None and
                                 b["lane_stride"]>b["bytes"] for b in s["batch_widths"])
                             for s in geo["scenes"].values()):
                    scope_reason = "reference has no strided Wave64 buffer-read signal"
                compare = lambda candidate: _sector_compare(pool, reference, candidate, prices, hardware, resources, partitions)
            elif name == "projected-collective-guard":
                reference_work = pool.work(reference)
                if not has_aggregate_execution(reference_work):
                    candidate_error = "reference aggregate structural work unavailable"
                elif not collective.preflight(reference_work, pool.collective(reference)):
                    scope_reason = "reference has no collective or observable transport preflight signal"
                compare = lambda candidate: _collective_compare(pool, reference, candidate, resources)
            elif name == "projected-mmac-guard":
                if type(partitions) is not int or partitions <= 0:
                    raise ValueError("conditional issue partitioning not configured")
                facts = pool.mmac(reference)
                if facts.get("dots") and not facts.get("complete"):
                    candidate_error = "reference matrix ownership facts unavailable"
                else:
                    scope_reason = mmac.preflight(facts)
                compare = lambda candidate: _mmac_compare(pool, reference, candidate, resources, partitions)
            elif name == "projected-loop-exchange-guard":
                if type(partitions) is not int or partitions <= 0:
                    raise ValueError("conditional issue partitioning not configured")
                if "tt.reduce" not in collective.collective_kinds(pool.collective(reference)):
                    scope_reason = "reference has no reduction to localize"
                else:
                    plan = pool.plan(reference)
                    if not plan.get("available"):
                        candidate_error = "reference collective frequency plan unavailable"
                    elif not loop.repeated_cross_wave(plan):
                        scope_reason = "reference has no proved repeated cross-wave collective"
                loop_resources = dict(resources, issue_partitions=partitions)
                compare = lambda candidate: _loop_compare(pool, reference, candidate, loop_resources)
            else:
                if type(partitions) is not int or partitions <= 0:
                    raise ValueError("conditional issue partitioning not configured")
                if default_w != partitions or prod(grid) > resources["compute_units"]:
                    scope_reason = "outside single-CTA one-wave-per-partition scope"
                compare = lambda candidate: _wave_pair_compare(pool, reference, candidate, profile, hardware, partitions)
        except _ERRORS as error:
            unavailable(name, "unavailable", str(error))
            continue

        for row in alternatives:
            if candidate_error:
                detail = _guard_result(row, "unknown", candidate_error)
            elif scope_reason:
                detail = _guard_result(row, "outside-domain", scope_reason)
            elif row.get("materialized_input_sha256") == reference_row.get("materialized_input_sha256"):
                detail = _guard_result(row, "outside-domain", "same frozen materialization")
            else:
                try:
                    candidate = pool.record(row)
                    detail = compare(candidate)
                    detail["projected_sha256"] = candidate["projected"]
                except _ERRORS as error:
                    detail = _guard_result(row, "unknown", str(error))
            entry["comparisons"].append(detail)
    result["projection_calls"] = pool.projection_calls
    result["native_fact_queries"] = pool.fact_queries
    return result

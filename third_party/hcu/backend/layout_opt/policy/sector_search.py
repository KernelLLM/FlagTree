"""Probe HCU layout-propagated TTGIR for strided Wave64 reads and rank eligible layouts."""

from dataclasses import replace
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ..backend.addressing import tensor_reads_map_to_buffer
from ..analysis.sector_geometry import summarize
from ..calibration.sector_services import evaluate, stripe_improvement
from ..core.identity import digest, physical_input_identity


def validate_prices(payload):
    doc=json.loads(payload)
    if doc.get("schema")!="bw1000-full-wave-buffer-read-intervals-v1" or doc.get("target")!="gfx936":
        raise ValueError("expected measured BW1000 Wave64 read intervals")
    prices=doc["interval_ns"]
    if set(prices)!={"1","2","4"} or any(set(v)!={"2","4","8","16"} for v in prices.values()):
        raise ValueError("full-wave price table must cover three strides and four access widths")
    if any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for v in prices.values() for x in v.values()):
        raise ValueError("invalid HCU buffer interval")
    return prices


def project(module,options):
    from triton._C.libtriton import hcu, ir, passes
    pm=ir.pass_manager(module.context)
    hcu.passes.ttgpuir.add_layout_thread_locality_and_tle(pm)
    hcu.passes.ttgpuir.add_layout_matmul_prefix(pm,options.arch,options.matrix_instr_nonkdim,
                                                options.kpack,options.mmac_layout_force)
    passes.common.add_canonicalizer(pm)
    passes.common.add_cse(pm)
    pm.run(module,"early-hcu-sector-projection")
    if not module.verify() or module.get_int_attr("ttg.num-warps")!=options.num_warps:
        raise ValueError("sector projection changed launch shape or yielded invalid TTGIR")


def prepare_physical(module, options, row, *, check_early=False, project_early=None):
    if "physical_input_sha256" in row:
        physical = physical_input_identity(row)
        if (not physical or digest(module.str_nodebug()) != physical
                or not module.verify() or module.get_int_attr("ttg.num-warps") != row["num_warps"]):
            raise ValueError("frozen Normal TTGIR identity unavailable or changed")
        return physical
    if check_early and digest(module.str_nodebug()) != physical_input_identity(row):
        raise ValueError("frozen materialized TTGIR identity unavailable or changed")
    (project_early or project)(module, options)
    return digest(module.str_nodebug())


def bind_normal_fact(module, physical, fact, *, context=None, profile=None):
    if (digest(module.str_nodebug()) != physical
            or fact.get("input_sha256", physical) != physical
            or fact.get("input_unchanged") is False):
        raise ValueError("physical analysis differs from frozen Normal TTGIR")
    if context is not None and fact.get("available") is True and (
            fact.get("execution_context_sha256") != digest(context)
            or fact.get("profile_payload_sha256") != digest(profile)):
        raise ValueError("structural work differs from the frozen execution context or profile")
    return fact


def normal_tensor_reads_use_buffer(module):
    # The production suffix has already performed address lowering.
    reads = set()

    def visit(op):
        name = op.get_name()
        if name in ("tt.load", "hcug.buffer_load") and str(op.get_result(0).get_type()).startswith("tensor<"):
            reads.add(name)
        elif name in ("ttg.async_copy_global_to_local", "hcug.buffer_load_to_local", "hcug.matrix_load_to_local",
                      "tt.descriptor_load", "tt.matrix_load", "hcug.masked_load"):
            reads.add(name)

    module.walk(visit)
    return reads == {"hcug.buffer_load"}


def geometry(module, context, grid):
    from triton._C.libtriton import hcu
    if re.search(r"\btt\.(dot|dot_scaled|atomic_rmw|atomic_cas)\b",module.str_nodebug()):
        return dict(in_scope=False)
    def sample(pid,iters):
        scene=dict(schema="early-layout-scenario-v1",program_id=pid,loop_iterations=iters,report_wave_stride=True)
        report=json.loads(hcu.early_sector_graph(module,context,json.dumps(scene)))
        if not report.get("available"):
            return None
        return report
    seed=sample([0,0,0],[])
    if seed is None:
        return dict(in_scope=False)
    loops=seed["execution_graph"]["loops"]
    scenes={}
    for name,pid,fraction in (("first",[0,0,0],0),("middle",[v//2 for v in grid],.5),
                              ("last",[v-1 for v in grid],1)):
        iters=[dict(operation=l["operation"],iteration=int((l["trip_count"]-1)*fraction))
               for l in loops if (l.get("trip_count") or 0)>0]
        report=seed if pid==[0,0,0] and not iters else sample(pid,iters)
        if report is None:
            return dict(in_scope=False)
        scenes[name]=summarize(report)
    return dict(in_scope=True,scenes=scenes)


def seed_probe(source, options, backend, grid, *, require_buffer_mapping=False,
               check_buffer=tensor_reads_map_to_buffer):
    from triton._C.libtriton import ir
    flags={}
    with TemporaryDirectory(prefix="early-sector-seeds-") as tmp:
        path=Path(tmp)/"input.ttir"
        path.write_text(str(source))
        for waves in options.layout_num_warps or (options.num_warps,):
            option=replace(options,num_warps=waves,layout_num_warps=())
            candidate=ir.parse_mlir_module(str(path),source.context)
            candidate.context=source.context
            try:
                backend.make_ttgir_layout_prefix(candidate,option,prepare_addresses=False)
                project(candidate,option)
                facts=geometry(candidate,option.layout_execution_context,grid)
                flags[waves]=facts["in_scope"] and all(not scene["unknown"] and any(
                    b["effect"]=="read" and b["lanes"]==64 and
                    b["lane_stride"] in (2*b["bytes"],4*b["bytes"]) for b in scene["batch_widths"])
                    for scene in facts["scenes"].values())
                if flags[waves] and require_buffer_mapping:
                    flags[waves] = check_buffer(candidate, option)
            except (ValueError,RuntimeError):
                flags[waves]=False
    return flags


def choose(rows, initial, grid, profile, prices, load, *, projected_work=None, require_buffer_mapping=False, issue_supply="",
           reference_trial=None, collect_admission=False, admission_keys=None, check_buffer=tensor_reads_map_to_buffer):
    from triton._C.libtriton import hcu
    by_index={}
    cache={}
    hardware=json.loads(profile)["hardware_profile"]
    reference_key = (initial, 0 if reference_trial is None else reference_trial)
    rows_by_key = {(row["num_warps"], row["trial"]): row for row in rows}
    unavailable = []

    def load_physical(key):
        module, options = load(*key)
        row = rows_by_key.get(key, {})
        return module, options, prepare_physical(module, options, row), "physical_input_sha256" in row

    if collect_admission:
        # The event cutoff is common in bandwidth-limited kernels; prove a
        # strided tensor-read reference before projecting every alternative.
        try:
            module, options, physical, normal = load_physical(reference_key)
            facts = geometry(module, options.layout_execution_context, grid)
            if normal:
                bind_normal_fact(module, physical, facts)
            if not facts["in_scope"] or any(scene["unknown"] for scene in facts["scenes"].values()):
                return None, dict(qualifying=0, reason="no bound reference sector geometry", admission=[])
        except (RuntimeError, ValueError) as error:
            return None, dict(qualifying=0, reason=str(error), admission=[])
    for row in rows:
        wave,trial=row["num_warps"],row["trial"]
        try:
            module, options, key, normal = load_physical((wave, trial))
            if key not in cache:
                context = options.layout_execution_context
                facts = geometry(module, context, grid)
                work = json.loads(hcu.projected_structural_service(module, context, profile, grid))
                if normal:
                    bind_normal_fact(module, key, facts)
                    bind_normal_fact(module, key, work, context=context, profile=profile)
                    if not work.get("available"):
                        raise ValueError(work.get("failure") or "missing Normal sector structural work")
                cache[key] = work, facts
            by_index[wave,trial]=cache[key]
            if projected_work is not None:
                projected_work[wave, trial] = key, cache[key][0]
        except (RuntimeError, ValueError) as error:
            by_index[wave, trial] = None
            if "physical_input_sha256" in row:
                unavailable.append(dict(num_warps=wave, trial=trial, physical_input_sha256=row["physical_input_sha256"],
                                        reason=str(error)))
    reference=by_index.get(reference_key)
    picks=[]
    mapped = {}

    def uses_buffer(key):
        if key not in mapped:
            try:
                module, options, _, normal = load_physical(key)
                mapped[key] = normal_tensor_reads_use_buffer(module) if normal else check_buffer(module, options)
            except (RuntimeError, ValueError):
                mapped[key] = False
        return mapped[key]

    if reference:
        for row in rows:
            wave,trial=row["num_warps"],row["trial"]
            if admission_keys is not None and (wave, trial) not in admission_keys:
                continue
            current=by_index[wave,trial]
            seed=by_index.get((wave,0))
            if not current or (reference_trial is None and not seed):
                continue
            result=evaluate(reference,current,grid,hardware,prices)
            if result is None:
                continue
            if require_buffer_mapping and not (uses_buffer(reference_key) and uses_buffer((wave,trial))):
                continue
            if (stripe_improvement(reference[1],current[1]) or
                    (reference_trial is None and stripe_improvement(seed[1],current[1]) and
                     (not require_buffer_mapping or uses_buffer((wave,0))))):
                picks.append((row,result))
    picks.sort(key=lambda pair:(-pair[1]["minimum_predicted_speedup"],-pair[1]["predicted_speedup"],
                                -pair[1]["minimum_cu_service_speedup"],pair[0]["trial"],
                                abs(pair[0]["num_warps"]-initial),pair[0]["num_warps"]))
    supply = None
    if issue_supply and picks:
        from .collective_fallback import hardware_resources
        from ..models.exchange.loop_exchange import residency
        from ..models.matrix.mmac_issue_supply import compare as compare_supply

        resources = hardware_resources(profile)
        partitions = json.loads(profile)["compute_partitioning"]["count"]
        checked = {}
        def capacity(warps, trial):
            key = warps, trial
            if key not in checked:
                module, _, physical, normal = load_physical(key)
                pressure = json.loads(hcu.early_wave_supply_resources(module))
                if normal:
                    bind_normal_fact(module, physical, pressure)
                if physical != pressure.get("input_sha256"):
                    raise ValueError("sector pressure and candidate differ")
                record = dict(pressure=pressure, work=by_index[key][0], warps=warps)
                checked[key] = {pack: residency(resources,record,pack) for pack in ("packed","unpacked")}
            return checked[key]

        admitted = []
        supply = dict(mode=issue_supply, before=len(picks), comparisons=[])
        for row, result in picks:
            warps, trial = row["num_warps"], row["trial"]
            try:
                before = capacity(*reference_key)
                after = capacity(warps,trial)
                pair = {k:[before[k],after[k]] for k in before}
                grid_supply = compare_supply(grid,resources["compute_units"],partitions,(initial,warps),pair,issue_supply)
                supply["comparisons"].append(dict(num_warps=warps,trial=trial,**grid_supply))
                if grid_supply["qualified"]:
                    admitted.append((row,result))
                    if not collect_admission:
                        # Historical single-winner review consumes only the first proved entry.
                        break
            except (KeyError,RuntimeError,ValueError) as e:
                supply["comparisons"].append(dict(num_warps=warps,trial=trial,qualified=False,reason=str(e)))
        picks = admitted
    decision, metrics=picks[0] if picks else (None,None)
    evidence = {}
    if collect_admission:
        from ..core.evidence import comparison_evidence
        from ..core.cost import WaveCostComparison

        judgments = []
        for row, detail in picks:
            weakest = detail["minimum_predicted_speedup"]
            scenarios = (("shared-traffic-and-sector-worst", weakest),
                         ("nominal-sector-envelope", detail["predicted_speedup"]),
                         ("paired-read-service", detail["minimum_cu_service_speedup"]))
            price = WaveCostComparison(True, weakest > 1., None, scenarios, weakest)
            identity = {"physical_input_sha256": row["physical_input_sha256"]} if "physical_input_sha256" in row else {}
            judgments.append(comparison_evidence(row, "projected-sector-event-cutoff", price, **identity))
        evidence["admission"] = judgments
    if unavailable:
        evidence["normal_unavailable"] = unavailable
    return decision,dict(qualifying=len(picks),projected_candidates=len(rows),
                         distinct_projected_scores=len(cache),metrics=metrics,
                         **({"issue_supply":supply} if issue_supply else {}),
                         buffer_mapping_required=require_buffer_mapping,
                         verified_buffer_layouts=sum(mapped.values()), **evidence)

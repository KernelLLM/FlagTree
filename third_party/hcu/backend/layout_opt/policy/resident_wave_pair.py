"""A read-only early comparison for one versus two resident waves per issue partition."""

from dataclasses import dataclass
from math import ceil, prod

from ..scheduling.wave_dependency import WaveProgram, wave_dependency


POLICY = "fixed-cta-wave-dependency-pareto-v1"


@dataclass(frozen=True)
class Candidate:
    program: WaveProgram
    resource: dict
    geometry: dict
    service: dict


def common_geometry(reference, candidate):
    if not reference.get("in_scope") or not candidate.get("in_scope"):
        return False
    early, late = reference["scenes"], candidate["scenes"]
    if set(early) != {"first", "middle", "last"} or early.keys() != late.keys():
        return False

    def batches(scene):
        return sorted(tuple(sorted(b.items())) for b in scene["batch_widths"])

    for name, a in early.items():
        b = late[name]
        if a["unknown"] or b["unknown"] or a["scalar_sites"] or b["scalar_sites"]:
            return False
        if (a["phase_requests"] != b["phase_requests"] or a["traffic"] != b["traffic"]
                or batches(a) != batches(b)):
            return False
        if not a["traffic"].get("write", {}).get("payload"):
            return False
    return True


def residency(candidate, hardware):
    resource = candidate.resource
    if (not resource.get("available") or resource.get("unknown_values")
            or not resource.get("shared_footprint_complete") or resource.get("shared_bytes") != 0):
        return None
    p = candidate.program
    h = {n: row["value"] for n, row in hardware["resources"].items()}
    wave_size = hardware["wave_size"]
    nwaves = len(p.groups_per_wave)
    if nwaves > h["max_waves_per_cu"] or nwaves * wave_size > h["max_threads_per_cta"]:
        return None
    granule = h["register_allocation_words_per_wave"]
    banks = h["register_words_per_cu"] // p.partitions
    peak = {kind: resource.get(f"{kind}_peak_words_per_thread") for kind in ("packed","unpacked")}
    if any(type(n) != int or n <= 0 for n in peak.values()):
        return None
    peak_alloc = {
        kind: ceil(value * wave_size / granule) * granule * ceil(nwaves/p.partitions)
        for kind,value in peak.items()
    }
    if max(peak_alloc.values()) > banks:
        return None
    return dict(per_wave_words=peak, per_partition_allocated_words=peak_alloc, per_partition_capacity_words=banks)


def untouched_service(reference, candidate):
    if not reference.get("available") or not candidate.get("available"):
        return False
    if reference["execution_context_sha256"] != candidate["execution_context_sha256"]:
        raise ValueError("dependency comparison mixed launch contexts")
    for scope in ("per_cta","eight_trip_per_cta"):
        a, b = reference[scope], candidate[scope]
        if any(row[field] for row in (a,b) for field in ("barriers","shuffle_bytes","lds_bytes")):
            return False
        if any(a[field] != b[field] for field in ("global_payload_bytes","vmem_wave_packets")):
            return False
    return True


def compare(reference, candidate, hardware, *, margin=1.02):
    """Favor a shorter dependency schedule under matched whole-CTA boundary service."""
    lhs, rhs = reference.program, candidate.program

    def reject(reason, **diagnostics):
        return dict(policy=POLICY, qualified=False, reason=reason, **diagnostics)

    if lhs.grid != rhs.grid or lhs.compute_units != rhs.compute_units or lhs.partitions != rhs.partitions:
        return reject("different-launch-or-hardware")
    if prod(lhs.grid) > lhs.compute_units:
        return reject("multiple-cta-on-active-cu")
    if len(lhs.groups_per_wave) != lhs.partitions or len(rhs.groups_per_wave) != 2 * lhs.partitions:
        return reject("not-one-versus-two-wave-per-partition")
    if (lhs.unsupported or rhs.unsupported or lhs.semantic_shape != rhs.semantic_shape
            or sum(lhs.groups_per_wave) != sum(rhs.groups_per_wave)):
        return reject("different-or-incomplete-dense-fp32-program")
    if not any(len(lhs.operations[parent].parents) for op in lhs.operations for parent in op.parents):
        return reject("no-two-consecutive-dependency-edges")
    if not untouched_service(reference.service,candidate.service):
        return reject("collective-or-memory-boundary-service-changed")
    if not common_geometry(reference.geometry,candidate.geometry):
        return reject("unresolved-or-different-global-request-geometry")
    sizing = [residency(value,hardware) for value in (reference,candidate)]
    if None in sizing:
        return reject("unresolved-residency-for-cta")
    if any(sizing[1]["per_wave_words"][kind] > sizing[0]["per_wave_words"][kind]
           for kind in ("packed","unpacked")):
        return reject("larger-per-wave-register-demand", residency=sizing)

    a, b = (wave_dependency(value) for value in (lhs,rhs))
    if not (a["available"] and b["available"]):
        return reject("unavailable-compute-schedule")
    windows = {order: (point["device_window_ns"], b["scenarios"][order]["device_window_ns"])
               for order,point in a["scenarios"].items()}
    isolated = {order: (point["longest_isolated_wave_ns"], b["scenarios"][order]["longest_isolated_wave_ns"])
                for order,point in a["scenarios"].items()}
    speedup = {name: x/y for name,(x,y) in windows.items()}
    observation = dict(fixed_tile_typed_wave_work=a["typed_work_per_cta"],
                       arithmetic_stage_predicted_speedups=speedup,
                       max_partition_completion_ns=windows, longest_wave_completion_ns=isolated,
                       residency=sizing, transfer_priced_semantics=a["unmeasured_prices"])
    if min(speedup.values()) + 1e-12 < 1 or max(speedup.values()) <= margin:
        return reject("no-robust-pareto-arithmetic-window", **observation)
    if any(proposed >= original for original,proposed in isolated.values()):
        return reject("no-shorter-independent-wave-completion", **observation)
    return dict(policy=POLICY, qualified=True, reason="matched-boundary-and-shorter-wave-work", **observation)


def choose(qualified):
    return min(qualified, key=lambda row: (
        -min(row["comparison"]["arithmetic_stage_predicted_speedups"].values()),
        -max(row["comparison"]["arithmetic_stage_predicted_speedups"].values()),
        row["trial"]), default=None)


def choose_projected(rows, initial, grid, profile_payload, load, *, reference_trial=0):
    """Build matched early services for the optional compiler rule."""
    import hashlib
    import json

    from triton._C.libtriton import hcu
    from .sector_search import bind_normal_fact, geometry, prepare_physical
    from ..scheduling.wave_dependency import extract_wave_program

    profile = json.loads(profile_payload)
    hardware = profile["hardware_profile"]
    partitions = profile["compute_partitioning"]["count"]
    evidence = dict(policy=POLICY, comparisons=[], additional_beam_calls=0,
                    selection_backend_lowering_calls=0, target_timings_used=False)
    if (hardware["target"] != "gfx936" or initial != partitions
            or prod(grid) > hardware["resources"]["compute_units"]["value"]):
        return None, dict(evidence, outcome="outside-single-cta-one-wave-per-partition-scope")
    if not all(hasattr(hcu, name) for name in ("early_sector_graph", "projected_structural_service")):
        return None, dict(evidence, outcome="native-projection-facts-unavailable")
    options = {(row["num_warps"], row["trial"]): row for row in rows}
    reference_key = initial, reference_trial
    if reference_key not in options:
        return None, dict(evidence, outcome="ordinary-seed-not-in-frozen-pool")
    cache = {}

    def from_point(key):
        warps, trial = key
        module, opts = load(warps,trial)
        row = options[key]
        physical = prepare_physical(module, opts, row, check_early=True)
        if physical not in cache:
            context = opts.layout_execution_context
            scenario = json.dumps(dict(schema="early-layout-scenario-v1",program_id=[0,0,0],
                                       loop_iterations=[],report_wave_stride=True))
            inspection = json.loads(hcu.early_sector_graph(module,context,scenario))
            inspection["input_unchanged"] = hashlib.sha256(module.str_nodebug().encode()).hexdigest() == physical
            if inspection.get("input_sha256") != physical or not inspection["input_unchanged"]:
                raise ValueError("projected ownership fingerprint changed")
            program = extract_wave_program(inspection,profile,grid)
            if program.unsupported or not program.groups_per_wave:
                raise ValueError("outside closed dense FP32 wave program")
            facts = geometry(module, context, grid)
            work = json.loads(hcu.projected_structural_service(module, context, profile_payload, grid))
            if "physical_input_sha256" in row:
                bind_normal_fact(module, physical, facts)
                bind_normal_fact(module, physical, work, context=context, profile=profile_payload)
                if not work.get("available"):
                    raise ValueError(work.get("failure") or "missing Normal wave-pair structural work")
            cache[physical] = Candidate(program, inspection["resources"], facts, work)
        return cache[physical]

    try:
        reference = from_point(reference_key)
    except (RuntimeError, ValueError) as error:
        return None, dict(evidence,outcome="unsupported-ordinary-seed",reason=str(error))
    qualified = []
    for key, row in options.items():
        if key[0] != 2*partitions:
            continue
        try:
            alternative = from_point(key)
            metrics = compare(reference,alternative,hardware)
        except (RuntimeError, ValueError) as error:
            metrics = dict(qualified=False,reason=str(error))
        entry = dict(num_warps=key[0], trial=key[1], comparison=metrics,
                     physical_sha256=row.get("physical_input_sha256", row["materialized_input_sha256"]))
        if "physical_input_sha256" in row:
            entry.update(physical_input_sha256=row["physical_input_sha256"],
                         materialized_input_sha256=row["materialized_input_sha256"])
        evidence["comparisons"].append(entry)
        if metrics["qualified"]:
            qualified.append(entry)
    selection = choose(qualified)
    if selection is None:
        return None, dict(evidence,outcome="no-qualified-ordinary-alternative")
    return options[selection["num_warps"],selection["trial"]], dict(evidence,
        outcome="qualified-ordinary-alternative", chosen=selection)

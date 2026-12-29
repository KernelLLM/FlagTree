"""Price an ordinary TTGIR recurrence at independently measured physical points."""

from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

from triton._C.libtriton import ir, passes

from .memory.dual_recurrence_geometry import (
    VARIABLE, PhysicalPoint, from_region, match_region, without_indexed_fetch, without_region,
)
from ..calibration.dual_recurrence_price_data import INDEPENDENT_SERVICE


POLICY = "ordinary_dual_fp32_recurrence_exact_grid_v1"
POINTS = {PhysicalPoint(**row["point"]): row["processes"] for row in INDEPENDENT_SERVICE["rows"]}
NONEXACT_NATIVE_REASONS = {"buffer-static-masked-packet-composition", "buffer-address-basis-composition"}
ASSIGN = re.compile(rf"^    ({VARIABLE}) = ([^\n]+)$", re.M)
SINGLETON = re.compile(r" : (tensor<1x(?:1x)?(?:i64|bf16), [^\n]+>)$")
INT_OPERANDS = re.compile(VARIABLE)
PROGRAM_ID = re.compile(rf"^(    {VARIABLE} = )tt\.get_program_id ([xyz]) : i32$",re.M)
INVERSE_COMPARE = dict(eq="ne",ne="eq",slt="sge",sle="sgt",sgt="sle",sge="slt",
                       ult="uge",ule="ugt",ugt="ule",uge="ult")
SINGLETON_STORE_LAYOUT = re.compile(
    r"^(#\w+) = #ttg\.blocked<\{sizePerThread = \[(\d+)\], threadsPerWarp = \[64\], "
    r"warpsPerCTA = \[(\d+)\], order = \[0\]\}>$",re.M)
SINGLETON_STORE = re.compile(
    rf"^    hcug\.buffer_store ({VARIABLE}), ({VARIABLE})\[({VARIABLE})\](?:, ({VARIABLE}))?"
    r" : tensor<1x(bf16|f16|f32|i8|i16|i32|i64), (#\w+)>$",re.M)


def accepts_context(execution_context, options):
    """Cheap necessary screening. Each candidate still undergoes a fresh SSA match."""
    try:
        binding = json.loads(execution_context)
        if binding["schema"] != "hcu-layout-execution-context-v1" or getattr(options, "launch_cooperative_grid", False):
            return False
        grid = binding["grid"]
        if grid[0] != 1 or grid[2] != 1:
            return False
        return any(
            point.rows == grid[1] and point.arch == options.arch and point.cta_groups == options.num_ctas
            and point.pipeline_depth == options.num_stages and point.waves_per_execution_unit == options.waves_per_eu
            and point.fp_fusion == options.enable_fp_fusion and point.flush_denorm == options.allow_flush_denorm
            and any(arg.get("tensor", {}).get("shape") == [point.rows, point.pitch]
                    and arg["tensor"]["strides"] == [point.pitch, 1] and arg["tensor"]["element_bytes"] == 2
                    for arg in binding["arguments"])
            and any(arg.get("value") == point.active_columns for arg in binding["arguments"])
            for point in POINTS)
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def singleton_label_projection(text, binding, source, pitch, columns):
    """Create affine gather scenarios in a scoring-only copy of the current suffix.

    The original loaded label still feeds every non-address consumer. The
    removed address dependency is charged separately in the candidate envelope.
    """
    if "%wave_typical_column" in text:
        raise ValueError("temporary SSA name already used")
    assignments = dict(ASSIGN.findall(text))
    loads = {value: body for value, body in assignments.items() if body.startswith("hcug.buffer_load ") and SINGLETON.search(body)}
    vector_reads = [(value, body) for value, body in loads.items()
                    if body.split()[1].startswith(source + "[") and "xbf16, " in SINGLETON.search(body)[1]]
    if len(vector_reads) != 1:
        raise ValueError("expected one bounded singleton across-column gather")
    _, gather_body = vector_reads[0]
    _, gather_address, gather_predicate, _ = INT_OPERANDS.findall(gather_body.split(" {",1)[0])
    if not assignments[gather_predicate].startswith("arith.constant dense<true>"):
        raise ValueError("gather has an independent runtime predicate")
    args = {f"%arg{row['index']}": row for row in binding["arguments"]}

    def uses(body):
        return INT_OPERANDS.findall(body.split(" : ",1)[0])

    @lru_cache(None)
    def affine(value):
        if value in args:
            return args[value]["value"], 0, ()
        definition = assignments[value]
        opcode, tail = definition.split(" ",1)
        enumerated = uses(tail)
        if opcode == "arith.constant":
            return int(tail.split(" ",1)[0]), 0, ()
        if opcode == "tt.get_program_id":
            return 0, int(tail.startswith("y ")), ()
        if opcode in ("arith.extsi", "arith.trunci", "tt.splat", "tt.expand_dims", "ttg.convert_layout"):
            operand, = enumerated
            return affine(operand)
        if opcode == "arith.addi":
            a, b = map(affine, enumerated)
            return a[0]+b[0], a[1]+b[1], a[2]+b[2]
        if opcode == "arith.muli":
            a, b = map(affine, enumerated)
            if b[1:] == (0,()):
                return a[0]*b[0], a[1]*b[0], a[2]*b[0]
            if a[1:] == (0,()):
                return b[0]*a[0], b[1]*a[0], b[2]*a[0]
        if value in loads and "xi64, " in SINGLETON.search(definition)[1]:
            vector, address, pred = uses(definition.split(" {",1)[0])
            if (args[vector]["tensor"]["shape"] == [binding["grid"][1]] and
                    args[vector]["tensor"]["strides"] == [1] and affine(address) == (0,1,()) and
                    assignments[pred].startswith("arith.constant dense<true>")):
                return 0, 0, (value,)
        raise ValueError("indirect address is outside matched singleton domain")

    start, stride, labels = affine(gather_address)
    if start != 0 or stride != pitch or len(labels) != 1 or columns != pitch:
        raise ValueError("gather does not index a single label in the current row")
    label, = labels
    native_type = SINGLETON.search(loads[label])[1]
    if binding["grid"][1]*pitch >= 2**31:
        raise ValueError("label address does not fit the signed offset")

    @lru_cache(None)
    def dependent(value):
        if value == label:
            return ()
        if value not in assignments:
            return None
        edges = []
        for operand in uses(assignments[value]):
            ancestors = dependent(operand)
            if ancestors is not None:
                edges.extend(ancestors)
                if operand == label:
                    edges.append(value)
        return tuple(edges) if edges else None

    projections = dependent(gather_address)
    if not projections:
        raise ValueError("no separately projectable gather graph")

    def copy_with(typical_column):
        annotated = text
        for projection in dict.fromkeys(projections):
            original = assignments[projection]
            offset = original.split(" : ",1)[0]
            current = re.sub(re.escape(label)+r"(?![\w#])", "%wave_typical_column", offset)
            line = f"    {projection} = {original}"
            annotation = f"    %wave_typical_column = arith.constant dense<{typical_column}> : {native_type}"
            replacement = f"    {projection} = " + current + original[len(offset):]
            annotated = annotated.replace(line, annotation+"\n"+replacement, 1)
        return annotated

    return copy_with


def normalized_scoring_text(module, grid, workspace):
    """Apply only launch-proved constant bindings and ordinary TTGIR cleanup."""
    ordinary = module.str_nodebug()

    def replace_known_id(match):
        axis = "xyz".index(match[2])
        return match[1]+"arith.constant 0 : i32" if grid[axis] == 1 else match[0]

    def canonicalize(text):
        path = workspace / (sha256(text.encode()).hexdigest()+".ttgir")
        path.write_text(text)
        clone = ir.parse_mlir_module(str(path),module.context)
        clone.context = module.context
        if not clone.verify():
            raise ValueError("ordinary TTGIR scoring clone failed verification")
        manager = ir.pass_manager(module.context)
        passes.common.add_sccp(manager)
        passes.common.add_canonicalizer(manager)
        passes.common.add_cse(manager)
        passes.common.add_licm(manager)
        passes.common.add_cse(manager)
        manager.run(clone,"static-dual-recurrence-projection")
        if not clone.verify():
            raise ValueError("normalized ordinary TTGIR scoring clone failed verification")
        return clone.str_nodebug()

    binding_normal = canonicalize(PROGRAM_ID.sub(replace_known_id,ordinary))
    declarations = dict(ASSIGN.findall(binding_normal))

    def invert_comparison(match):
        value, body = match.groups()
        if not body.startswith("arith.xori "):
            return match[0]
        operands, _, typ = body.partition(" : ")
        values = INT_OPERANDS.findall(operands)
        if len(values) != 2 or "xi1, " not in typ:
            return match[0]
        for mask, comparison in (values,tuple(reversed(values))):
            if declarations.get(mask) != f"arith.constant dense<true> : {typ}":
                continue
            op = re.match(r"arith\.cmpi (\w+)(, .+)",declarations.get(comparison,""))
            if op and op[1] in INVERSE_COMPARE:
                return f"    {value} = arith.cmpi {INVERSE_COMPARE[op[1]]}{op[2]}"
        return match[0]

    inverted = ASSIGN.sub(invert_comparison,binding_normal)
    return ordinary,canonicalize(inverted) if inverted != binding_normal else binding_normal


def normalize_singleton_buffer_stores(text):
    """Group-zero is the unique packet for a blocked rank-one singleton store.

    In one CTA with no coordinate basis on a length-one dimension, the
    register, lane, and warp representatives of the single element are all
    zero. Register groups after zero are aliases discarded by a unique
    store. Move just the consumer operands into a one-register alias at the
    same lane and warp geometry. Loads and other uses keep their old layouts
    and the store keeps the same predicate and byte address.
    """
    mark = "wave_scalar_store_"
    if (f"%{mark}" in text or f"#{mark}" in text
            or '"ttg.num-ctas" = 1 : i32' not in text):
        return text,[]
    layouts = {name:(int(spt),int(waves)) for name,spt,waves in SINGLETON_STORE_LAYOUT.findall(text)}
    operands = dict(ASSIGN.findall(text))
    declarations = {}
    edits = []

    def project_store(match):
        value, ptr, offset, mask, dtype, old = match.groups()
        size, waves = layouts.get(old,(1,0))
        if size <= 1:
            return match[0]
        if mask is not None and operands.get(mask) != f"arith.constant dense<true> : tensor<1xi1, {old}>":
            return match[0]
        new = declarations.setdefault(old,f"#{mark}{len(declarations)}")
        selected = []
        assignments = []
        arguments = [(value,dtype),(offset,"i32")] + ([(mask,"i1")] if mask is not None else [])
        for index,(operand,element) in enumerate(arguments):
            key = f"%{mark}{len(edits)}_{index}"
            assignments.append(f"    {key} = ttg.convert_layout {operand} : "
                               f"tensor<1x{element}, {old}> -> tensor<1x{element}, {new}>")
            selected.append(key)
        data, address, *predicate = selected
        existing_mask = f", {predicate[0]}" if predicate else ""
        assignments.append(f"    hcug.buffer_store {data}, {ptr}[{address}]{existing_mask} : tensor<1x{dtype}, {new}>")
        edits.append(dict(old_layout=old,duplicate_register_groups=size-1,waves_per_cta=waves,
                          unique_register=0,unique_lane=0,unique_wave=0,packets=1,
                          pointer_ssa=ptr,byte_width={"bf16":2,"f16":2,"f32":4,"i8":1,"i16":2,"i32":4,"i64":8}[dtype]))
        return "\n".join(assignments)

    projected = SINGLETON_STORE.sub(project_store,text)
    definitions = []
    for old,new in declarations.items():
        _, waves = layouts[old]
        definitions.append(f"{new} = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], "
                           f"warpsPerCTA = [{waves}], order = [0]}}>")
    if definitions:
        projected = "\n".join(definitions)+"\n"+projected
    return projected,edits


def model_remainder(module, text, matched, contract, options, native, profile, grid, stage, workspace):
    projected = without_region(text,matched)
    binding = json.loads(options.layout_execution_context)
    phase = singleton_label_projection(projected, binding, contract["source_value"], contract["row_pitch_elements"],
                                       contract["affine_column_bound"])
    # A singleton aligned row address spans one hardware service segment; all legal
    # disjoint columns have one active lane. Check boundary residues and the last row offset.
    columns = contract["affine_column_bound"]
    alignment = contract["aligned_bytes"]
    probes = (phase(0), phase(alignment//2-1), phase(columns-1), without_indexed_fetch(projected))
    prices = []
    reasons = set()
    singleton_stores = []
    for sample in probes:
        sample, singleton_stores = normalize_singleton_buffer_stores(sample)
        path = workspace / (sha256(sample.encode()).hexdigest()+".ttgir")
        path.write_text(sample)
        reconstructed = ir.parse_mlir_module(str(path),module.context)
        reconstructed.context = module.context
        if not reconstructed.verify():
            raise ValueError("remainder-only TTGIR failed verification")
        report = json.loads(native.score_early_layout(reconstructed,options.layout_execution_context,stage,profile,grid,
                            options.layout_analytic_allow_assumptions,task_budget=options.layout_analytic_unified_task_budget))
        eligibility = set(report.get("deployment_ineligible_reasons", ()))
        if not report.get("score_available") or eligibility - NONEXACT_NATIVE_REASONS:
            reason = report.get("failure") or ",".join(sorted(eligibility))
            raise ValueError(reason or "unpriced native remainder")
        reasons.update(eligibility)
        prices.append(report["predicted_kernel_time_ns"])
    if max(prices[:3])-min(prices[:3]) > 1.0:
        raise ValueError("legal singleton address phases differ in native price")
    return dict(typical_ns=prices[0], min_ns=min(prices), max_ns=max(prices),
                legal_column_phase_ns=prices[:3], absent_indexed_fetch_ns=prices[-1],
                remaining_qualifiers=sorted(reasons), proven_singleton_stores=singleton_stores)


@lru_cache(maxsize=2)
def remainder_profile(payload):
    """Fill only missing calibrated singleton address bases in the caller's profile."""
    data = json.loads(payload)
    buffer = data["buffer_concurrency"]["cases"]

    def key(entry):
        return json.dumps({k:v for k,v in entry.items() if k not in ("issue_ns","completion_ns")},sort_keys=True)

    known = {key(entry) for entry in buffer}
    missing = [price for price in INDEPENDENT_SERVICE["singleton_delta"] if key(price) not in known]
    buffer.extend(missing)
    global_latency = data["hardware_profile"]["parameters"]["global_latency"]["value"]
    return json.dumps(data,separators=(",",":")),global_latency,len(missing)


def quote_candidates(normal_by_candidate, default, options, grid, native, profile_payload, *, stage):
    """Price a disjoint recurrence plus a separately projected native remainder."""
    result = dict(model=dict(policy=POLICY, calibration=INDEPENDENT_SERVICE["training_sha256"]),
                  default=default, selected=None, candidates=[], target_candidate_timings_used=False,
                  remaining_assumption="one unknown singleton label priced over legal columns with cold/ignored sensitivity")
    if not accepts_context(options.layout_execution_context,options):
        result["reason"] = "unpriced launch binding, compiled options, or workload"
        return result
    binding = json.loads(options.layout_execution_context)
    if tuple(grid) != tuple(binding["grid"]):
        result["reason"] = "binding and actual grid differ"
        return result
    key_options = {name:getattr(options,name) for name in ("arch","num_ctas","num_stages","waves_per_eu",
                                                          "enable_fp_fusion","allow_flush_denorm")}
    try:
        profile, lost_edge_ns, supplied_keys = remainder_profile(profile_payload)
    except (KeyError,TypeError,ValueError) as error:
        result["reason"] = f"native remainder has no compatible price profile: {error}"
        return result
    result["independent_singleton_prices_added"] = supplied_keys
    with TemporaryDirectory(prefix="wave-recurrence-score-") as directory:
        workspace = Path(directory)
        for identity,module in normal_by_candidate:
            arm = dict(identity=identity)
            result["candidates"].append(arm)
            try:
                ordinary,text = normalized_scoring_text(module,grid,workspace)
                matched, contract = match_region(text,binding)
                point = from_region(contract,key_options)
                service = POINTS.get(point)
                if not service:
                    raise ValueError("no exact physical grid/recurrence price")
                residual = model_remainder(module,text,matched,contract,options,native,profile,grid,stage,workspace)
            except (AttributeError, KeyError, TypeError, IndexError, RuntimeError, ValueError) as error:
                arm["failure"] = str(error)
                continue
            cold = lost_edge_ns + INDEPENDENT_SERVICE["cold_singleton_ns"]*contract["participating_waves"]
            arm.update(physical_point=asdict(point), remainder=residual, cold_dependency_ns=cold,
                       ordinary_ttgir_sha256=sha256(ordinary.encode()).hexdigest(),
                       normalized_score_ttgir_sha256=sha256(text.encode()).hexdigest(),
                       predicted_ns=[entry["typical_ns"]+residual["typical_ns"] for entry in service],
                       pessimistic_ns=[entry["upper_ns"]+residual["max_ns"]+cold for entry in service],
                       optimistic_ns=[entry["lower_ns"] for entry in service])
    return result


def choose_dual_recurrence_price(normal_by_candidate, default, options, grid, native, profile_payload, *, stage):
    """Return a conditional candidate and an all-pool candidate/default receipt.

    There are no extra backend compilations. A missing price or mismatched current
    suffix in any arm keeps the actual default. The receiving experimental policy
    owns handling of the conditional label assumption.
    """
    result = quote_candidates(normal_by_candidate, default, options, grid, native, profile_payload, stage=stage)
    if "reason" in result:
        return None, result
    candidates = result["candidates"]
    choices = {arm["identity"]:arm for arm in candidates}
    if len(choices) != len(candidates) or default not in choices or any("failure" in arm for arm in candidates):
        result["reason"] = "native remainder or physical contract unavailable for the complete pool"
        return None,result
    baseline = choices[default]
    for arm in candidates:
        arm["typical_speedup"] = median(d/c for d,c in zip(baseline["predicted_ns"],arm["predicted_ns"],strict=True))
        arm["worst_speedup"] = min(d/c for d,c in zip(baseline["optimistic_ns"],arm["pessimistic_ns"],strict=True))
    process_choices = []
    for process in range(len(baseline["predicted_ns"])):
        top = min(candidates,key=lambda arm: arm["predicted_ns"][process])
        close = [arm for arm in candidates if arm["identity"][0] == top["identity"][0]
                 and arm["predicted_ns"][process] <= 1.01*top["predicted_ns"][process]]
        process_choices.append(min(close,key=lambda arm: arm["identity"][1])["identity"])
    selected = process_choices[0]
    result["per_process_selected"] = process_choices
    if selected == default or len(set(process_choices)) != 1 or choices[selected]["worst_speedup"] <= 1.10:
        result["reason"] = "no complete candidate clears the common 1.10 interval"
        return None,result
    result.update(selected=selected,selected_weakest_speedup=choices[selected]["worst_speedup"],
                  reason="independent exact-point price with measured conditional remainder",
                  continuation_scope="scoring projection only; ordinary TTGIR and ABI unchanged")
    return selected,result

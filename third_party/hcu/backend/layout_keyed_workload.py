"""Opt-in service projection for a padded tile stream indexed by a runtime key."""

import json
import math
import re

from .layout_wave_policy import policy_setting
from .layout_analytic import digest
from .layout_scoped_estimate import MINIMUM_SPEEDUP
from .layout_transport_estimate import lds_phase, physical_profile
from . import layout_paired_operand_service as paired


POLICY = "keyed-tile-workload-v1"
CAPACITY_LIMIT = 65_536
VALUE = re.compile(r"%[\w.]+")
TENSOR = re.compile(r"tensor<((?:\d+x)+)(?:!tt\.ptr<)?((?:bf|f|i)\d+)")
INTEGER_OPERATIONS = {
    "arith.addi": lambda x, y: x + y,
    "arith.subi": lambda x, y: x - y,
    "arith.muli": lambda x, y: x * y,
    "arith.divsi": lambda x, y: x // y,
    "arith.remsi": lambda x, y: x % y,
    "arith.minsi": min,
}


def selected_policy():
    return {"1": POLICY, "joint": paired.POLICY}.get(policy_setting("FLAGTREE_WAVE_KEYED_WORKLOAD"))


def ceil_div(numerator, denominator):
    return (numerator + denominator - 1) // denominator


def activity(tokens, keys, topk, tile_rows, column_tiles, weight_bytes):
    routes = tokens * topk
    quotient, remainder = divmod(routes, keys)
    balanced_tiles = ((keys - remainder) * ceil_div(quotient, tile_rows)
                      + remainder * ceil_div(quotient + 1, tile_rows))
    balanced_keys = keys if quotient else remainder
    p = topk / keys
    if p == 1:
        random_tiles, random_keys = keys * ceil_div(tokens, tile_rows), keys
    else:
        # Evaluate the binomial from its mode outwards, so neither tail is
        # used to seed the recurrence for large static token counts.
        mode = min(tokens, math.floor((tokens + 1) * p))
        log_count = math.lgamma(tokens + 1) - math.lgamma(mode + 1) - math.lgamma(tokens - mode + 1)
        at_mode = math.exp(log_count + mode * math.log(p) + (tokens - mode) * math.log1p(-p))
        mass = at_mode
        random_tiles = ceil_div(mode, tile_rows) * mass
        for count in range(mode, 0, -1):
            mass *= count * (1 - p) / ((tokens - count + 1) * p)
            random_tiles += ceil_div(count - 1, tile_rows) * mass
        mass = at_mode
        for count in range(mode, tokens):
            mass *= (tokens - count) * p / ((count + 1) * (1 - p))
            random_tiles += ceil_div(count + 1, tile_rows) * mass
        random_tiles *= keys
        random_keys = -keys * math.expm1(tokens * math.log1p(-p))

    def result(tiles, visited):
        return dict(active_ctas=tiles * column_tiles, row_visits=routes * column_tiles,
                    real_rows_per_active_cta=routes / tiles,
                    weight_logical_bytes=tiles * weight_bytes,
                    weight_distinct_bytes=visited * weight_bytes)

    return dict(balanced=result(balanced_tiles, balanced_keys),
                independent_uniform=result(random_tiles, random_keys))


def eval_integer(node, arguments, pid):
    name = node[0]
    if name == "argument":
        return arguments[node[1]]
    attrs = dict(node[2])
    if name == "arith.constant":
        return int(attrs["value"].split()[0])
    if name == "tt.get_program_id" and attrs["axis"] == "0 : i32":
        return pid
    left, right = (eval_integer(child, arguments, pid) for child in node[3])
    if name in ("arith.divsi", "arith.remsi") and (left < 0 or right <= 0):
        raise ValueError("nonpositive program-ID division")
    return INTEGER_OPERATIONS[name](left, right)


def parse_blocks(text):
    blocks = [[]]
    definitions = {}
    for raw in text.splitlines():
        line = raw.strip()
        if re.match(r"\^bb\d+:", line):
            blocks.append([])
        elif line.startswith(("%", "cf.", "tt.return", "scf.yield", "hcug.buffer_store", "tt.store")):
            blocks[-1].append(line)
        match = re.match(r"(%[\w.]+)(?::\d+)? = (.*)", line)
        if match:
            definitions.setdefault(match[1], []).append(match[2])
        if " = scf.for " in line:
            for argument, initializer in re.findall(r"(%arg\d+) = (%[^ ,)]+)", line.partition("iter_args")[2]):
                definitions.setdefault(argument, []).append(initializer)
    return blocks, definitions


def depends_on(definitions, value, ancestor):
    pending = [value]
    seen = set()
    while pending:
        value = pending.pop()
        if value == ancestor:
            return True
        if value in seen:
            continue
        seen.add(value)
        definitions_for_value = definitions.get(value, [])
        if len(definitions_for_value) == 1:
            pending.extend(VALUE.findall(definitions_for_value[0]))
    return False


def workload_contract(text, binding, scope):
    """Recognize a single guarded row tile with an indirect, contiguous weight tile."""
    grid = binding["grid"]
    cfg, matrix = scope["cfg"], scope["matrix"]
    loops = scope["structured_control"]
    if (grid[1:] != [1, 1] or not 0 < grid[0] <= CAPACITY_LIMIT
            or len(cfg) != 2 or any(item["kind"] != "cf.cond_br" for item in cfg)
            or not matrix["complete"] or len(matrix["dots"]) != 1 or len(loops) != 1
            or loops[0]["kind"] != "scf.for" or not loops[0]["exact_trips"]):
        raise ValueError("no supported padded tile CFG")
    gate, sentinel = (item["expressions"][0] for item in cfg)
    if gate[0] != "arith.cmpi" or dict(gate[2]).get("predicate") != "5 : i64":
        raise ValueError("no signed padded row-end gate")
    position, padded = gate[3]
    if padded[0] != "tt.load" or padded[3][0][0] != "argument":
        raise ValueError("padded end must be loaded from a launch argument")
    dot = matrix["dots"][0]
    m, n = dot["result_shape"]
    lhs_m, k_tile = dot["lhs_shape"]
    rhs_k, rhs_n = dot["rhs_shape"]
    if (lhs_m, rhs_k, rhs_n) != (m, k_tile, n):
        raise ValueError("inconsistent matrix tile shape")
    tensors = {a["index"]: a["tensor"] for a in binding["arguments"] if "tensor" in a}
    scalars = {a["index"]: a["value"] for a in binding["arguments"] if a["kind"] == "integer"}
    if tensors[padded[3][0][1]]["shape"] != [1]:
        raise ValueError("padded end is not a scalar buffer")
    blocks, definitions = parse_blocks(text)
    if len(blocks) != 5 or blocks[1] != ["tt.return"] or not blocks[-1][-1].startswith("tt.return"):
        raise ValueError("cannot identify the checked early return and active path")
    if (sentinel[0] != "arith.cmpi" or dict(sentinel[2]).get("predicate") != "0 : i64"
            or not blocks[2][-1].startswith("cf.cond_br")):
        raise ValueError("no key sentinel")
    condition = VALUE.findall(blocks[2][-1])[0]
    key_loads = [
        (symbol, base, idx) for symbol, rows in definitions.items() if len(rows) == 1
        if (match := re.fullmatch(r"tt.load (%[\w.]+) : !tt.ptr<i32>", rows[0]))
        if len(address := definitions.get(match[1], [])) == 1
        if (part := re.fullmatch(r"tt.addptr %arg(\d+), (%[\w.]+) : !tt.ptr<i32>, i32", address[0]))
        for base, idx in [(int(part[1]), part[2])]
        if depends_on(definitions, condition, symbol)
    ]
    if len(key_loads) != 1:
        raise ValueError("no unique scalar tile key")
    key, key_arg, key_index = key_loads[0]
    gate_condition = VALUE.findall(blocks[0][-1])[0]
    gate_compare = definitions[gate_condition][0]
    start = VALUE.findall(gate_compare)[0]
    if not re.match(rf"arith\.muli {re.escape(key_index)}, ", definitions[start][0]):
        raise ValueError("key buffer is not indexed by the guarded row tile")
    bound_shapes = []
    for a, source in tensors.items():
        if len(source["shape"]) != 2:
            continue
        tokens, k = source["shape"]
        for b, weight in tensors.items():
            if len(weight["shape"]) != 3:
                continue
            keys, columns, other_k = weight["shape"]
            for c, output in tensors.items():
                if len(output["shape"]) != 3:
                    continue
                other_tokens, topk, other_columns = output["shape"]
                if (0 < topk <= keys and tokens == other_tokens and k == other_k and columns == other_columns
                        and not columns % n and k == k_tile * loops[0]["exact_trips"]
                        and weight["strides"] == [columns*k, k, 1]):
                    bound_shapes.append((a, b, c, tokens, keys, columns, k, topk, weight["element_bytes"]))
    if len(bound_shapes) != 1:
        raise ValueError("ambiguous bound input, keyed weight and output geometry")
    a, b, c, tokens, keys, columns, k, topk, element_bytes = bound_shapes[0]
    ntiles = columns // n
    capacity = tokens * topk + keys * (m - 1)
    if grid[0] != ntiles * ceil_div(capacity, m) or tensors[key_arg]["shape"] != [ceil_div(capacity, m)]:
        raise ValueError("padded capacity does not agree with launch size")
    if any(eval_integer(position, scalars, pid) != pid // ntiles * m for pid in range(grid[0])):
        raise ValueError("no proof of active CTA prefix")
    row_base = [
        idx for idx, tensor in tensors.items() if tensor["shape"] == [capacity]
        and any(re.search(rf"hcug\.buffer_load %arg{idx}\[", line) for line in blocks[2])
    ]
    if len(row_base) != 1:
        raise ValueError("no sorted-row gather")
    row_base = row_base[0]
    index_scale = [
        line for line in blocks[2] if " = arith.divsi " in line
        and any("dense<" + str(topk) + ">" in term for value in VALUE.findall(line.split(" = ")[1])
                for term in definitions.get(value, []))
        and any(depends_on(definitions, line.split(" = ")[0], symbol) for symbol, defs in definitions.items()
                if len(defs) == 1 and re.match(rf"hcug\.buffer_load %arg{row_base}\[", defs[0]))
    ]
    if not index_scale:
        raise ValueError("gather row does not use the bound top-k scale")
    weight_loads = [
        (line, match[1]) for line in blocks[-1]
        if (match := re.search(rf" = hcug\.buffer_load %arg{b}\[(%[\w.]+)\]\s*\{{[^}}]+\}}\s*:", line))
    ]
    if len(weight_loads) != 1 or not depends_on(definitions, weight_loads[0][1], key):
        raise ValueError("weight read is not keyed by the checked scalar")
    lhs = [line for line in blocks[-1] if f" = hcug.buffer_load %arg{a}[" in line]
    stores = [line for line in blocks[-1] if re.match(rf"hcug\.buffer_store .*?, %arg{c}\[", line)]
    if len(lhs) != 1 or len(stores) != 1 or not all("], %" in line for line in lhs + stores):
        raise ValueError("active row load and write must have explicit masks")
    row_values = [symbol for symbol, defs in definitions.items() if len(defs) == 1
                  and defs[0].startswith(f"hcug.buffer_load %arg{row_base}[")]
    route_arguments = {f"%arg{index}" for index, value in scalars.items() if value == tokens * topk}
    predicates = [
        symbol for symbol, defs in definitions.items() if len(defs) == 1 and defs[0].startswith("arith.cmpi slt, ")
        and any(depends_on(definitions, symbol, route) for route in route_arguments)
        and any(depends_on(definitions, symbol, value) for value in row_values)
    ]
    for line in lhs + stores:
        mask = VALUE.findall(line.split("], ", 1)[1])[0]
        if not any(depends_on(definitions, mask, predicate) for predicate in predicates):
            raise ValueError("cannot prove the row-validity mask on the weighted payload")
    body_dot = [line for line in blocks[-1] if " = tt.dot " in line]
    if len(body_dot) != 1:
        raise ValueError("expected one dot in the live block")
    lhs_operand, rhs_operand = VALUE.findall(body_dot[0].partition(" = tt.dot ")[2])[:2]
    if (not depends_on(definitions, lhs_operand, VALUE.findall(lhs[0])[0])
            or not depends_on(definitions, rhs_operand, VALUE.findall(weight_loads[0][0])[0])):
        raise ValueError("checked row and keyed weight reads do not feed the dot")
    return dict(tokens=tokens, keys=keys, topk=topk, tile_rows=m, column_tiles=ntiles,
                weight_bytes=columns * k * element_bytes, trips=loops[0]["exact_trips"])


def service_profile(blocks, closure, profile, waves):
    """Use the existing wave issue, LDS quote and matrix price in the normal projection."""
    caps, params = profile["caps"], profile["parameters"]
    partition_count = min(waves, profile["partitions"])
    stages = [dict(bytes=0, row_bytes=0, packets=0, lds_issue=0., lds_ready=0., matrix=0.)
              for _ in range(4)]
    inside_loop = False
    for block in (0, 2, 4):
        for line in blocks[block]:
            if " = scf.for " in line:
                inside_loop = True
            elif "scf.yield" in line:
                inside_loop = False
            if not re.search(r"\b(tt\.load|tt\.store|hcug\.buffer_load|hcug\.buffer_store)\b", line):
                continue
            phase = stages[0 if block == 0 else 1 if block == 2 else 2 if inside_loop else 3]
            tensor = TENSOR.search(line)
            element_bits = int(re.search(r"\d+", tensor[2])[0]) if tensor else 32
            payload = (math.prod(map(int, tensor[1].strip("x").split("x"))) * element_bits // 8
                       if tensor else element_bits // 8)
            phase["bytes"] += payload
            phase["packets"] += max(1, ceil_div(payload, caps["wave_size"] * 16))
            if "], %" in line:
                phase["row_bytes"] += payload

    for packet in closure["operations"]:
        if not packet["available"]:
            raise ValueError("LDS packet proof unavailable")
        index = 2 if packet["frequency"]["known_loop_trips"] else 3
        issue, ready, repeats = lds_phase(packet, profile, partition_count)
        stages[index]["lds_issue"] += repeats * issue
        stages[index]["lds_ready"] += repeats * ready
    dot = closure["scoped_work"]["matrix"]["dots"][0]
    stages[2]["matrix"] = dot["services_per_cta"] * profile["matrix_ns"] / partition_count
    return stages


def score(stages, contract, workload, profile, grid):
    """Charge launch, physical service and global demand separately."""
    caps, rate = profile["caps"], profile["parameters"]
    active = workload["active_ctas"]
    row_fraction = workload["real_rows_per_active_cta"] / contract["tile_rows"]
    cu = caps["compute_units"]
    resident = 1  # Match the existing conservative matrix one-CTA scenario.
    phase_totals = []
    all_bytes = 0.
    other_bytes = 0.
    for index, phase in enumerate(stages):
        work = grid if index == 0 else active
        times = contract["trips"] if index == 2 else 1
        byte_count = work * times * (phase["bytes"] - phase["row_bytes"] * (1 - row_fraction))
        all_bytes += byte_count
        if index != 2:
            other_bytes += byte_count
        else:
            other_bytes += byte_count - workload["weight_logical_bytes"]
        issue = max(phase["packets"] * rate["global_batch_interval"],
                    phase["lds_issue"], phase["matrix"])
        ready = phase["lds_ready"] + phase["matrix"]
        if phase["packets"]:
            ready += rate["global_latency"]
        phase_totals.append(dict(work_ctas=work, trips=times, bytes=byte_count,
                                 issue_ns=times * work / min(cu, work) * issue,
                                 dependency_ns=times * max(1., work / (cu * resident)) * ready))
    if other_bytes < 0:
        raise ValueError("keyed logical bytes exceed the projection")
    front = sum(max(phase["issue_ns"], phase["dependency_ns"]) for phase in phase_totals)
    # The two device-bandwidth endpoints are sensitivities. Repeated first-level
    # requests still pay issue and dependency, and no cache residency is assumed.
    compulsory = (other_bytes + workload["weight_distinct_bytes"]) / rate["global_bandwidth"]
    logical = all_bytes / rate["global_bandwidth"]
    return dict(compulsory_ns=max(front, compulsory), all_reads_ns=max(front, logical),
                first_service_ns=compulsory, full_device_service_ns=logical,
                issue_dependency_ns=front, phases=phase_totals)


def analyze(module, native, binding_text, options, grid):
    binding = json.loads(binding_text)
    if list(grid) != binding["grid"]:
        raise ValueError("grid does not match bound launch")
    ttgir = module.str_nodebug()
    if "cf.cond_br " not in ttgir or " tt.dot " not in ttgir or " scf.for " not in ttgir:
        raise ValueError("no keyed matrix body")
    closure = json.loads(native.analyze_current_layout_transport_closure(module, binding_text))
    contract = workload_contract(ttgir, binding, closure["scoped_work"])
    distribution = activity(contract["tokens"], contract["keys"], contract["topk"],
                            contract["tile_rows"], contract["column_tiles"], contract["weight_bytes"])
    profile = physical_profile(options)
    phases = service_profile(parse_blocks(ttgir)[0], closure, profile, module.get_int_attr("ttg.num-warps"))
    return dict(contract=contract, distribution=distribution,
                models={name: score(phases, contract, work, profile, math.prod(grid))
                        for name, work in distribution.items()})


def choose(initial, normal_rows, options, grid, native, load_normal):
    """Rank the pre-existing normal candidates, preserving an unpriced default."""
    identity = (initial, 0)
    policy = selected_policy() or POLICY
    joint = policy == paired.POLICY
    evidence = dict(policy=policy, decision="compiler-default", candidates=[])
    modules = {}
    expected = None
    if not normal_rows:
        return None, evidence
    calibration = None
    if joint:
        evidence["independent_price_sha256"] = paired.PRICE_SHA256
    for width, normal in sorted(normal_rows.items(), key=lambda entry: int(entry[0]) != initial):
        for item in sorted(normal, key=lambda row: row.get("trial") != 0):
            if item.get("trial") is None:
                continue
            key = int(width), item["trial"]
            row = dict(w=key[0], t=key[1], normal_sha256=item["normal_ttgir_sha256"])
            evidence["candidates"].append(row)
            try:
                module, metadata = load_normal(*key)
                if module is None:
                    raise ValueError("frozen normal candidate unavailable")
                abi = json.dumps(module.get_tensordesc_metadata(), sort_keys=True, separators=(",", ":"))
                if digest(abi + "\n" + module.str_nodebug()) != item["normal_ttgir_sha256"]:
                    raise ValueError("normal candidate identity changed")
                record = analyze(module, native, options.layout_execution_context, options, grid)
                if key == identity:
                    expected = record["contract"]
                if expected != record["contract"]:
                    raise ValueError("workload proof changed across candidates")
                if joint:
                    if calibration is None:
                        calibration = paired.profile()
                    binding = json.loads(options.layout_execution_context)
                    paired.geometry(options, record["contract"], binding)
                    ttgir = module.str_nodebug()
                    signature = paired.checked_signature(ttgir, parse_blocks(ttgir)[1], binding)
                    record["paired_service"] = paired.score(record, signature, calibration)
                row.update(record)
                modules[key] = module, metadata
            except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
                row["unavailable"] = str(error)
                if key == identity:
                    return None, evidence
    comparable = [row for row in evidence["candidates"] if "models" in row]
    if not comparable:
        return None, evidence
    default = next(row for row in comparable if (row["w"], row["t"]) == identity)
    if joint:
        if len(comparable) != len(evidence["candidates"]):
            evidence["unavailable"] = "paired service cannot compare the entire frozen normal pool"
            return None, evidence
        best = paired.summarize(comparable, default)
        evidence["primary"] = best
        if best["selected"]:
            evidence.update(decision="selected", selected=best)
            return modules[best["w"], best["t"]], evidence
        return None, evidence
    targets = {}
    for scenario in ("balanced", "independent_uniform"):
        ranked = []
        for item in comparable:
            gains = [default["models"][scenario][key] / item["models"][scenario][key]
                     for key in ("compulsory_ns", "all_reads_ns")]
            ranked.append((min(gains), item))
        gain, best = min(ranked, key=lambda item: (-item[0], item[1] is not default, item[1]["normal_sha256"]))
        targets[scenario] = dict(w=best["w"], t=best["t"], gain=gain,
                                 selected=gain >= MINIMUM_SPEEDUP)
    evidence["scenarios"] = targets
    best = targets["balanced"]
    if not best["selected"]:
        return None, evidence
    evidence.update(decision="selected", selected=best)
    return modules[best["w"], best["t"]], evidence

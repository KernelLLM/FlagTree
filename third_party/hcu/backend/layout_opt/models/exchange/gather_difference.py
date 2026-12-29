"""Pair closed, wave-local fixed gathers in verified normal TTGIR.

Keep logical SSA effects separate from physical copies and compare LDS using
the native route and the existing transport prices. All work is per CTA.
"""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from math import isfinite, prod
import re
from types import SimpleNamespace

from ...core.cost import DEFAULT_ADMISSION
from ...scheduling.issue_envelope import minimum_traffic_speedup, shared_traffic_curves
from .transport_estimate import physical_profile, scoped_transport


POLICY = "normal-fixed-gather-local-difference-v1"
_GAP = "gather physical packets unresolved"
_LIMIT = 4096
_VALUE_LIMIT = 32768
_NAME = r"%[\w.$-]+"
_DEF = re.compile(rf"^({_NAME}) = (.+)$")
_TYPE = re.compile(r"tensor<((?:[1-9][0-9]*x)+)([a-z][a-z0-9]*), (#[\w.]+(?:<\{[^{}]+\}>)?)>")
_BLOCK = re.compile(r"^(#\w+) = #ttg\.blocked<\{sizePerThread = (\[[^\]]+\]), threadsPerWarp = "
                    r"(\[[^\]]+\]), warpsPerCTA = (\[[^\]]+\]), order = (\[[^\]]+\])\}>$")
_LOAD = re.compile(rf"^hcug\.buffer_load ({_NAME})\[({_NAME})\](?:, ({_NAME}))?"
                   r"(?: \{hcug\.buffer_load_from_small_tensor\})? : $")
_STORE = re.compile(rf"^hcug\.buffer_store ({_NAME}), ({_NAME})\[({_NAME})\](?:, ({_NAME}))? : $")
_GATHER = re.compile(rf"^tt\.gather ({_NAME})\[({_NAME})\] \{{axis = (\d+) : i32, efficient_layout\}} : \($")
_REDUCE = re.compile(rf'^"tt\.reduce"\(({_NAME})\) <\{{axis = (\d+) : i32\}}> \(\{{$')
_INTEGER = {"arith.addi", "arith.subi", "arith.muli", "arith.andi", "arith.remsi"}
_POINTWISE = {"arith.extf", "arith.truncf", "arith.extsi", "arith.trunci", "arith.mulf", "arith.addf"}


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _points(shape):
    _require(prod(shape) <= _LIMIT, "fixed-gather tensor enumeration budget exceeded")
    return product(*(range(n) for n in shape))


def _coordinates(index, dims, order):
    result = [0] * len(dims)
    for axis in order:
        index, result[axis] = divmod(index, dims[axis])
    return result


def _lanes(tensor, layouts, width, wave_size, axis):
    shape, _, name = tensor
    registers, threads, warps, order = layouts[name]
    rank = len(shape)
    _require(all(len(x) == rank for x in (registers, threads, warps, order)) and
             sorted(order) == list(range(rank)) and all(x == 1 for x in registers) and
             prod(threads) == wave_size and prod(warps) == width and
             all(n > 0 and n & (n - 1) == 0 for n in (*shape, *threads, *warps)) and
             all(n <= a * b for n, a, b in zip(shape, threads, warps, strict=True)) and
             shape[axis] == threads[axis], "unproved single-register wave ownership")
    _require(width * wave_size <= _LIMIT, "fixed-gather wave enumeration budget exceeded")
    table = []
    for w in range(width):
        wp = _coordinates(w, warps, order)
        row = []
        for lane in range(wave_size):
            lp = _coordinates(lane, threads, order)
            row.append(tuple((l + t * p) % n for l, t, p, n in zip(lp, threads, wp, shape, strict=True)))
        table.append(row)
    copies = Counter(point for row in table for point in row)
    _require(len(copies) == prod(shape) and len(set(copies.values())) == 1 and
             all(len(set(row)) == len(row) for row in table), "incomplete wave lanes or duplicate lanes")
    return table, next(iter(copies.values()))


def _signed(n, kind):
    _require(kind.startswith("i") and kind[1:].isdigit() and 0 < int(kind[1:]) <= 64,
             "unproved integer width")
    bits = int(kind[1:])
    top = 1 << (bits - 1)
    return (n + top) % (2 * top) - top


def _integer(op, a, b, kind):
    if type(a) is int and type(b) is int:
        if op == "arith.addi":
            return _signed(a + b, kind)
        if op == "arith.subi":
            return _signed(a - b, kind)
        if op == "arith.muli":
            return _signed(a * b, kind)
        if op == "arith.andi":
            return _signed(a & b, kind)
        _require(op == "arith.remsi" and a >= 0 and b > 0, "unproved constant remainder")
        return a % b
    if op == "arith.andi" and kind == "i1":
        if a == 0 or b == 0:
            return 0
        if a == -1 or a == 1:
            return b
        if b == -1 or b == 1:
            return a
    return op, kind, a, b


def _tensor_types(expr):
    return [(tuple(map(int, dims[:-1].split("x"))), kind, layout)
            for dims, kind, layout in _TYPE.findall(expr)]


def _load_terms(expr):
    match = _LOAD.fullmatch(expr.split("tensor<", 1)[0])
    _require(match is not None, "unsupported buffer load contract")
    return match.groups()


def _parse(text):
    _require(isinstance(text, str) and len(text) <= 2**18, "unbounded fixed-gather TTGIR")
    lines = [line.strip() for line in text.splitlines() if line.strip() and not line.lstrip().startswith("//")]
    entry, = [(i, line) for i, line in enumerate(lines) if line.startswith("tt.func public @")]
    start, header = entry
    _require(start >= 1 and lines[start - 1].startswith("module attributes {") and
             lines[-2:] == ["}", "}"], "unsupported function scope")
    attrs = lines[start - 1]
    values = {}
    for attr in ("num-ctas", "num-warps", "threads-per-warp"):
        match = re.search(rf'"ttg\.{attr}" = (\d+) : i32', attrs)
        _require(match is not None, "unbound wave attributes")
        values[attr] = int(match[1])
    _require(values["num-ctas"] == 1, "multi-CTA gather ownership")
    layouts = {}
    for line in lines[:start - 1]:
        match = _BLOCK.fullmatch(line)
        _require(match is not None, "unproved non-blocked gather layout")
        layouts[match[1]] = tuple(tuple(json.loads(group)) for group in match.groups()[1:])
    signature = re.fullmatch(r"tt\.func public @([\w.$-]+)\((.*)\)(?: attributes \{[^{}]*\})? \{", header)
    _require(signature is not None, "unproved function signature")
    arg_pattern = rf"({_NAME}): (!tt\.ptr<(?:bf16|f\d+|i\d+)>|i\d+|f\d+)(?: \{{[^{{}}]*\}})?"
    args = re.findall(arg_pattern, signature[2])
    _require(bool(args) and not re.sub(arg_pattern + r"(?:, )?", "", signature[2]), "unsupported argument binding")
    definitions, types, stores, loads, gathers, reduces, conversions = {}, {}, [], [], [], [], []
    i = start + 1
    _require(lines[-3] == "tt.return", "unsupported function return")
    while i < len(lines) - 3:
        expr = lines[i]
        i += 1
        if expr.startswith("hcug.buffer_store "):
            match = _STORE.fullmatch(expr.split("tensor<", 1)[0])
            _require(match is not None, "unsupported buffer store contract")
            stores.append(match.groups())
            continue
        binding = _DEF.fullmatch(expr)
        _require(binding is not None and binding[1] not in definitions, "unsupported top-level operation")
        name, expr = binding.groups()
        kind = re.split(r"[ (]", expr, maxsplit=1)[0]
        if kind == '"tt.reduce"':
            match = _REDUCE.fullmatch(expr)
            _require(match is not None and i + 3 < len(lines), "unsupported reduction SSA")
            args_line, combine_line, ret_line, decl = lines[i:i + 4]
            block = re.fullmatch(rf"\^bb0\(({_NAME}): (f\d+), ({_NAME}): \2\):", args_line)
            _require(block is not None, "unsupported reduction block")
            combine = re.fullmatch(rf"({_NAME}) = arith\.addf {re.escape(block[1])}, {re.escape(block[3])} : {block[2]}",
                                   combine_line)
            _require(combine is not None and ret_line == f"tt.reduce.return {combine[1]} : {block[2]}" and
                     decl.startswith("}) : ("), "unsupported reduction combine order")
            tensor = _tensor_types(decl)
            _require(len(tensor) == 2 and tensor[0][1] == tensor[1][1] == block[2], "unbound reduction types")
            reduces.append((name, match[1], int(match[2]), tensor[0]))
            args_for_op = (match[1], int(match[2]), block[2])
            i += 4
        else:
            tensor = _tensor_types(expr)
            head = expr.split(" : ", 1)[0] if " : " in expr and "<" not in expr.split(" : ", 1)[0] else expr
            operands = re.findall(_NAME, head)
            args_for_op = tuple(operands)
            if kind == "tt.gather":
                match = _GATHER.fullmatch(expr.split("tensor<", 1)[0])
                _require(match is not None and len(tensor) == 3 and tensor[0] == tensor[2] and
                         tensor[1] == (tensor[0][0], "i32", tensor[0][2]), "unproved gather operand layouts")
                args_for_op = (match[1], match[2], int(match[3]))
                gathers.append((name, *args_for_op, tensor[0]))
            elif kind == "hcug.buffer_load":
                _require(not stores and len(tensor) == 1, "unproved read/write alias order")
                args_for_op = _load_terms(expr)
                loads.append(name)
            elif kind == "ttg.convert_layout":
                _require(len(operands) == 1 and len(tensor) == 2 and tensor[0][:2] == tensor[1][:2],
                         "unbound layout conversion types")
                conversions.append(tensor)
            elif kind in ("tt.make_range", "tt.expand_dims", "tt.get_program_id", "arith.constant", "arith.cmpi"):
                args_for_op = (expr, *operands)
            else:
                _require(kind in _INTEGER | _POINTWISE | {"tt.splat", "tt.broadcast", "arith.select"} and
                         not any(s in head for s in ("{", "overflow", "fastmath")),
                         f"unsupported producer operation: {kind}")
        elem = tensor[-1][1] if tensor else expr.rsplit(" : ", 1)[-1].rsplit(" to ", 1)[-1]
        shape = tensor[-1][0] if tensor else ()
        if kind == "arith.cmpi":
            elem = "i1"
        types[name] = (shape, elem)
        definitions[name] = (kind, args_for_op)
    _require(sum(prod(shape) for shape, _ in types.values()) <= _VALUE_LIMIT,
             "fixed-gather SSA coordinate budget exceeded")
    return SimpleNamespace(values=values, layouts=layouts, function=signature[1], signature=[kind for _, kind in args],
                           args=dict(args), definitions=definitions, types=types, stores=stores, loads=loads,
                           gathers=gathers, reduces=reduces, conversions=conversions)


def _observe(program):
    args = {name: ("argument", i, kind) for i, (name, kind) in enumerate(program.args.items())}

    @lru_cache(maxsize=None)
    def value(name, at):
        if name in args:
            _require(not at, "unbound tensor argument")
            return args[name]
        kind, operands = program.definitions[name]
        shape, elem = program.types[name]
        _require(len(at) == len(shape) and all(0 <= p < n for p, n in zip(at, shape, strict=True)),
                 "unbound logical coordinate")
        if kind == "arith.constant":
            match = re.match(r"arith\.constant (?:dense<(-?\d+)>|(-?\d+)) : ", operands[0])
            _require(match is not None, "unsupported constant")
            return _signed(int(match[1] or match[2]), elem)
        if kind == "tt.make_range":
            bounds = re.fullmatch(r"tt\.make_range \{end = (-?\d+) : i32, start = (-?\d+) : i32\} : .+", operands[0])
            _require(bounds is not None and len(at) == 1 and int(bounds[1]) - int(bounds[2]) == shape[0],
                     "unproved index range")
            return _signed(int(bounds[2]) + at[0], "i32")
        if kind == "tt.get_program_id":
            match = re.fullmatch(r"tt\.get_program_id ([xyz]) : i32", operands[0])
            _require(match is not None, "unsupported program ID")
            return kind, match[1]
        if kind == "tt.splat":
            source, = operands
            return value(source, ())
        if kind == "tt.expand_dims":
            statement, source = operands
            match = re.search(r" \{axis = (\d+) : i32\}", statement)
            _require(match is not None and int(match[1]) < len(at), "unbound expanded axis")
            axis = int(match[1])
            _require(shape[axis] == 1, "unproved expanded shape")
            return value(source, at[:axis] + at[axis + 1:])
        if kind == "tt.broadcast":
            source, = operands
            src_shape, _ = program.types[source]
            _require(all(s == 1 or s == d for s, d in zip(src_shape, shape, strict=True)), "unproved broadcast shape")
            return value(source, tuple(0 if s == 1 else p for s, p in zip(src_shape, at, strict=True)))
        if kind == "ttg.convert_layout":
            source, = operands
            return value(source, at)
        if kind == "arith.cmpi":
            statement, left, right = operands
            match = re.match(r"arith\.cmpi (slt|eq|ne), ", statement)
            _require(match is not None, "unsupported comparison")
            a, b = value(left, at), value(right, at)
            if type(a) is int and type(b) is int:
                pred = match[1]
                return int(a < b) if pred == "slt" else int((a == b) == (pred == "eq"))
            return kind, match[1], a, b
        if kind in _INTEGER:
            a, b = (value(v, at) for v in operands)
            return _integer(kind, a, b, elem)
        if kind == "arith.select":
            cond, yes, no = operands
            pred = value(cond, at)
            if type(pred) is int:
                return value(yes if pred else no, at)
            return kind, pred, value(yes, at), value(no, at)
        if kind == "tt.gather":
            source, index, axis = operands
            p = value(index, at)
            _require(type(p) is int and 0 <= p < shape[axis], "non-constant or out-of-range gather index")
            return value(source, at[:axis] + (p,) + at[axis + 1:])
        if kind == '"tt.reduce"':
            source, axis, typ = operands
            count = program.types[source][0][axis]
            return kind, typ, tuple(value(source, at[:axis] + (p,) + at[axis:]) for p in range(count))
        if kind == "hcug.buffer_load":
            base, offset, mask = operands
            return kind, elem, args[base], value(offset, at), value(mask, at) if mask else 1
        _require(kind in _POINTWISE, "unpriced logic producer")
        return kind, elem, tuple(value(arg, at if arg not in args else ()) for arg in operands)

    gathers, reduces = [], []
    width, wave_size = (program.values[k] for k in ("num-warps", "threads-per-warp"))
    for _, source, index, axis, tensor in program.gathers:
        shape, elem, _ = tensor
        _require(0 <= axis < len(shape) and len(shape) in (1, 2) and elem in {"i32", "f32"} and
                 program.types[source] == (shape, elem) and program.types[index] == (shape, "i32"),
                 "unsupported gather rank, axis or payload width")
        table, copies = _lanes(tensor, program.layouts, width, wave_size, axis)
        shifts, maps = set(), set()
        for wave in table:
            owners = {point: lane for lane, point in enumerate(wave)}
            routes = []
            for point in wave:
                ix = value(index, point)
                _require(type(ix) is int and 0 <= ix < shape[axis], "non-constant or out-of-range gather index")
                shifts.add((ix - point[axis]) % shape[axis])
                origin = point[:axis] + (ix,) + point[axis + 1:]
                _require(origin in owners, "gather source outside destination wave")
                routes.append(owners[origin])
            maps.add(tuple(routes))
        _require(len(shifts) == len(maps) == 1, "gather is not a uniform fixed cyclic shift")
        gathers.append(dict(shape=shape, axis=axis, element=elem, shift=next(iter(shifts)),
                            source_lanes=next(iter(maps)), replicas=copies, physical_waves=width,
                            wave_packets=width))
    for _, _, axis, tensor in program.reduces:
        _require(axis < len(tensor[0]), "unbound reduction axis")
        table, copies = _lanes(tensor, program.layouts, width, wave_size, axis)
        trees = {tuple(p[axis] for p in wave) for wave in table}
        _require(len(trees) == 1, "nonuniform reduction ordering")
        reduces.append(dict(shape=tensor[0], axis=axis, combiner="arith.addf", lanes=next(iter(trees)), replicas=copies))
    _require(bool(gathers) and bool(stores := program.stores), "missing gather or writeback")
    reads = []
    for load in program.loads:
        reads.append(frozenset(term for at in _points(program.types[load][0]) if (term := value(load, at))[-1] != 0))
    writes, active = [], []
    for payload, base, offset, mask in stores:
        row = []
        for at in _points(program.types[payload][0]):
            predicate = value(mask, at) if mask else 1
            if predicate != 0:
                row.append((args[base], value(offset, at), predicate, value(payload, at)))
        writes.append(tuple(row))
        active.append(len(row))
    return dict(gathers=gathers, reduces=reduces, reads=reads, writes=writes, active_store_lanes=active)


def _num(value):
    _require(type(value) in (int, float) and isfinite(value) and value >= 0, "invalid finite local price")
    return value


def _native(text, program, arm, hardware):
    sha = sha256(text.encode()).hexdigest()
    width = program.values["num-warps"]
    capacity, closure, work = (arm[k] for k in ("normal_lds_capacity", "closure", "work"))
    _require(arm["physical_input_sha256"] == sha == capacity["normal_sha256"] and
             capacity["available"] is True and arm["num_warps"] == width and
             closure.get("input_sha256", sha) == sha and program.values["threads-per-warp"] == hardware["caps"]["wave_size"],
             "unbound normal gather service identity")
    scope = closure["scoped_work"]
    _require(closure["schema"] == "bounded-shared-transport-closure" and closure["analysis_clone_only"] is True and
             closure["available"] is True and closure["aggregate_frequency_available"] is True and not closure["issues"] and
             not scope["cfg"] and not scope["structured_control"] and not scope["matrix"]["dots"],
             "unclosed normal gather control or transport")
    physical = work["physical_wave_work"]
    _require(work["available"] is True and work["aggregate_execution_available"] is True and
             work["normal_matrix_projection"] is True and not work["normal_scan_services"] and
             physical["unresolved"] == [_GAP] and physical["complete"] is False,
             "other unresolved normal gather services")
    assumptions = work["assumptions"]
    _require(assumptions.get("gather-lowering-sites-before-llvm-folding") == len(program.gathers) and
             not set(assumptions) - {"gather-lowering-sites-before-llvm-folding", "all-potential-mask-groups-active",
                                     "logical-payload-before-cache-and-segment-waste", "generic-issue:arith.remsi",
                                     "normal-transport-needs-typed-service"}, "unmatched native gather service assumptions")
    region = f"{program.function}/0.0"
    requests = work["projected_memory_request_bounds"]["operations"]
    _require(set(physical["per_control_region_invocation"]) == {region} and
             Counter(r["kind"] for r in requests) == {"load": len(program.loads), "store": len(program.stores)} and
             all(r["control_region"] == region and r["bound_available"] is True and
                 r["data_dependent_address"] is False for r in requests), "unbound normal memory access")
    fields = physical["per_control_region_invocation"][region]
    _require(not any(fields[k] for k in ("cta_barriers", "wave_sync_sites", "cross_wave_reduce_invocations",
                                         "reduce_cross_wave_combine_wave_groups")) and
             not any(fields[side]["wave_packets"] for side in ("lds_read", "lds_write")),
             "unbound collective scratch or synchronization")

    shared = _num(capacity["allocated_bytes"])
    _require(shared <= hardware["caps"]["shared_bytes_per_cu"], "invalid actual LDS allocation")
    order = sorted(closure["conversion_routes"], key=lambda route: route["operation"])
    packets = defaultdict(list)
    for packet in closure["operations"]:
        _require(packet["available"] is True and packet["transport_kind"] == "implicit-layout-conversion" and
                 packet["operation_name"] == "ttg.convert_layout" and packet["physical_waves"] == width and
                 packet["execution_weight"] == 1 and packet["physical_dependency_group"] == packet["operation"],
                 "unbound implicit LDS packet")
        packets[packet["operation"]].append(packet)

    summary = []
    for route, printed in zip(order, program.conversions, strict=True):
        operation, kind = route["operation"], route["route"]
        freq = route["frequency"]
        sides = packets.pop(operation, [])
        _require(route["available"] is True and freq == dict(control_region=region, known_loop_trips=[],
                                                              unknown_loop_depth=0, unknown_branch_depth=0) and
                 work["normal_operation_regions"][str(operation)] == region and
                 route["requires_lds"] is (kind == "lds") and kind in {"lds", "warp-shuffle", "register-only-or-identity"},
                 "unbound layout conversion route")
        for key, tensor in zip(("source_type", "destination_type"), printed, strict=True):
            dims = "x".join(map(str, tensor[0]))
            _require(route[key].startswith(f"tensor<{dims}x{tensor[1]}, "), "layout conversion payload differs from Normal")
        if kind == "lds":
            _require(len(sides) == 2 and {p["read"] for p in sides} == {False, True} and
                     all(p["frequency"] == freq and p["strategy"] == route["strategy"] for p in sides),
                     "unbound layout conversion phases")
        else:
            _require(not sides, "unexpected layout conversion phases")
        summary.append(dict(operation=operation, route=kind, element=printed[0][1],
                            scratch_bytes=route.get("scratch_bytes", 0), cta_barriers=route.get("cta_barriers", 0)))
    _require(not packets and bool(shared) == any(row["route"] == "lds" for row in summary),
             "orphan LDS transport or allocation")
    parts = min(width, hardware["partitions"])
    price = []
    for endpoint in (0, 1):
        configured = dict(hardware, normal_width=width, normal_lds_endpoint=endpoint)
        terms = scoped_transport(closure, configured, parts, shared)
        _require(set(terms) <= {region} and len(terms.get(region, ())) ==
                 sum(row["route"] != "register-only-or-identity" for row in summary), "incomplete priced LDS transport")
        stages = [stage["bounds"][endpoint] for stage in terms.get(region, ())]
        barrier = _num(hardware["parameters"]["barrier_latency"])
        issue = sum(_num(s["issue_ns"]) + _num(s["cta_barriers"]) * barrier for s in stages)
        serial = sum(max(_num(s["issue_ns"]), _num(s["dependency_ns"])) for s in stages)
        # In a single block an additional scratch reuse fence may occur between
        # two scratch sites. Reserve it on the dependent endpoint.
        serial += max(0, sum(row["route"] == "lds" for row in summary) - 1) * barrier
        price.append(max(issue, serial) if endpoint else issue)
    return dict(shared=shared, conversions=summary, transport_ns=price, physical=fields)


def _gather_price(gathers, hardware, width):
    # The restricted one-register wave geometry has one shuffle template.
    # The native generic gather proxy uses `rank` index operations and one
    # comparison and selection per source-register visit before LLVM folding.
    perm, alu = (hardware["wave"][p] for p in ("ds_bpermute", "lane_alu"))
    issue = dependency = 0.
    for gather in gathers:
        groups = len(gather["shape"]) + 2
        packets = gather["wave_packets"]
        issue += groups * _num(alu["issue_ns"]) * width + packets * _num(perm["issue_ns"])
        dependency += groups * _num(alu["completion_ns"]) * width + packets * _num(perm["completion_ns"])
    return [issue / min(width, hardware["partitions"]), dependency]


def _envelope(before, after, record, grid, profile, service):
    demand = []
    for arm in (before, after):
        work = arm["work"]
        summary = {k: work[k] for k in ("per_cta", "eight_trip_per_cta", "repeated_read_bytes_per_cta",
                                       "eight_trip_repeated_read_bytes_per_cta")}
        _require(all(arm[k] == work[k] for k in ("service_demand_ns", "eight_trip_demand_ns")),
                 "unbound normal resource prices")
        demand.append(dict(summary, nominal_ns=work["service_demand_ns"], eight_trip_ns=work["eight_trip_demand_ns"],
                           exposure=work["wave_exposure"]))
    base, test = [shared_traffic_curves({0: arm}, grid, profile)[0] for arm in demand]
    _require(record["cost_comparable"] is True, "unavailable frozen shared traffic envelope")
    ctas = prod(grid)
    units = profile["hardware_profile"]["resources"]["compute_units"]["value"]
    _require(ctas > 0 and units > 0, "empty gather launch")
    turns = ctas / min(ctas, units)
    gains = []
    for mode in range(2):
        for old, new in zip(base, test, strict=True):
            # Add a local service plane. The original resource planes already
            # include a bytes/barriers proxy and remain part of the max, so
            # no original charged service or uncertain traffic is removed.
            # Price identical issue/dependency endpoints on both sides.
            a, b = [planes + [(0., 0., price[mode] * turns)]
                    for planes, price in ((old, service[0]), (new, service[1]))]
            gains.append(minimum_traffic_speedup(a, b)[0])
    return gains


def compare(reference_text, candidate_text, *, before, after, record, grid, profile, admission=DEFAULT_ADMISSION):
    """Check only the ordinary gather/transport gap on the frozen resource pair."""
    result = dict(policy=POLICY, proved=False)
    try:
        _require(record["physical_input_sha256"] == after["physical_input_sha256"] and
                 record["num_warps"] == after["num_warps"] and record["trial"] == after["trial"],
                 "unbound frozen gather admission record")
        ref, cand = (_parse(text) for text in (reference_text, candidate_text))
        _require(ref.function == cand.function and ref.signature == cand.signature, "different gather entry contract")
        left, right = (_observe(program) for program in (ref, cand))
        _require(left["writes"] == right["writes"], "changed gather write addresses, masks or values")
        old_reads, new_reads = (Counter(term for load in row["reads"] for term in load) for row in (left, right))
        _require(not new_reads - old_reads, "additional logically active gather-family reads")
        for x, y in zip(left["gathers"], right["gathers"], strict=True):
            key = ("shape", "axis", "element", "shift", "source_lanes")
            _require(all(x[k] == y[k] for k in key) and y["replicas"] <= x["replicas"],
                     "changed gather lane map or increased replicas")
        for x, y in zip(left["reduces"], right["reduces"], strict=True):
            _require(all(x[k] == y[k] for k in ("shape", "axis", "combiner", "lanes")) and
                     y["replicas"] <= x["replicas"], "changed reduction tree or increased replicas")
        result.update(gather=[a["gathers"] for a in (left, right)], active_write_lanes=left["active_store_lanes"],
                      active_read_lanes=[[len(r) for r in a["reads"]] for a in (left, right)])
        hardware = physical_profile(SimpleNamespace(layout_analytic_resource_fallback_profile=json.dumps(profile)))
        x, y = (_native(text, program, row, hardware) for text, program, row in
                ((reference_text, ref, before), (candidate_text, cand, after)))
        _require(y["shared"] <= x["shared"] and all(b <= a for a, b in zip(x["transport_ns"], y["transport_ns"], strict=True)),
                 "layout transport or LDS capacity increased")
        checks = ("global_wave_packets", "global_payload_bytes", "shuffle_wave_words", "valu_wave_groups",
                  "valu_ns_cu", "unclassified_scalar_wave_groups", "reduce_intra_wave_combine_wave_groups")
        _require(all(_num(y["physical"][k]) <= _num(x["physical"][k]) for k in checks), "normal regional work increased")
        gather = [_gather_price(arm["gathers"], hardware, program.values["num-warps"])
                  for arm, program in ((left, ref), (right, cand))]
        _require(all(b <= a for a, b in zip(*gather, strict=True)), "gather issue or dependency service increased")
        combined = [[p + q for p, q in zip(cost, native["transport_ns"], strict=True)]
                    for cost, native in zip(gather, (x, y), strict=True)]
        gains = _envelope(before, after, record, grid, profile, combined)
        # Independent replica waves may overlap. Also test one dependency
        # chain per wave instead of assuming all waves serialize.
        parallel = [[pair[0], native["transport_ns"][1] + charge[1] / arm["num_warps"]]
                    for pair, native, charge, arm in zip(combined, (x, y), gather, (before, after), strict=True)]
        gains.extend(_envelope(before, after, record, grid, profile, parallel))
        result.update(layout_transport=[x["conversions"], y["conversions"]], normal_lds_bytes=[x["shared"], y["shared"]],
                      layout_transport_ns=[x["transport_ns"], y["transport_ns"]], gather_ns=gather,
                      priced_envelope_speedups=gains, conservative_speedup=min(gains))
        _require(admission.qualifies_speedup(min(gains)), "local service envelope below existing margin")
        return dict(result, proved=True, reason="fixed wave routes, logical memory and LDS service reconciled")
    except (ArithmeticError, AttributeError, KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError) as error:
        return dict(result, reason=str(error))

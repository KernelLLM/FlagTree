"""Match layout-erased SSA expressions despite duplication on physical paths."""

from collections import defaultdict
from hashlib import sha256
import re

from ...analysis.control_pairing import _normal_logical_text
from ..paired_requests import _WIDTH_TEXT
from .addressing import ACCESS_OPS, _TOKEN, access_operands


_LINE = re.compile(r'(?:(?:%[^=]+)=\s*)?(?P<name>"[\w.]+"|[\w.]+)(?:\s|\(|$)')
_SCOPED = {"scf.if", "scf.for", "tt.reduce"}
_ENDS = {"scf.yield", "tt.return", "tt.reduce.return"}
_PURE_PREFIX = ("arith.", "math.")
_PURE = {"tt.get_program_id", "tt.get_num_programs", "tt.make_range", "tt.splat", "tt.broadcast", "tt.expand_dims",
         "tt.trans", "tt.reshape", "tt.join", "tt.split", "tt.cat", "tt.addptr", "tt.bitcast", "tt.fp_to_fp"}
_INTEGER_COMBINER = re.compile(r"% = arith\.(?:addi|muli) %, % : i(?:8|16|32|64)\Z")


def _digest(value):
    return sha256(repr(value).encode()).hexdigest()


def _printed(text, nodes):
    # Bind attributes absent from the native integer ledger, including
    # dense literals, FP flags and physical-encoding-independent types.
    lines = _normal_logical_text(text, shared_views=True).splitlines()
    if len(lines) < 2 or not lines[0].startswith("module attributes ") or not lines[1].strip().startswith("tt.func "):
        raise ValueError("unbound-width-ssa-header")
    header, fn = lines[:2]
    width, = _WIDTH_TEXT.finditer(header)
    start, end = width.span(1)
    head = header[:start] + "1" + header[end:]

    def normalize(line):
        return _TOKEN.sub(lambda m: "%" if m[0][0] == "%" else m[0], line)

    signatures = []
    for line in map(str.strip, lines[2:]):
        if (not line or line in {"}", "} else {"} or line.startswith("}) : ")
                or re.fullmatch(r"\^bb0\(.+\):", line)):
            continue
        match = _LINE.match(line)
        if not match:
            raise ValueError("unbound-width-ssa-operation-text")
        signatures.append((match["name"].strip('"'), normalize(line)))
    result, cursor = {}, 0
    for node in nodes:
        name, signature = signatures[cursor] if cursor < len(signatures) else (None, None)
        if (name != "scf.yield" and node["operation"] == "scf.yield" and not node["inputs"]
                and not node["outputs"] and not node["integer_attributes"]):
            result[node["id"]] = "scf.yield"
            continue
        if name != node["operation"]:
            raise ValueError("unmatched-width-ssa-operation-text")
        result[node["id"]] = signature
        cursor += 1
    if cursor != len(signatures):
        raise ValueError("unmatched-width-ssa-operation-text")
    return (head, normalize(fn)), result


def modular_reductions(graph, text):
    """Use only ordinary modular integer arithmetic without overflow flags."""
    nodes = {n["id"]: n for n in graph["nodes"] if n["operation"] not in {"builtin.module", "tt.func"}}
    _, printed = _printed(text, nodes.values())
    return {b["parent_operation"] for b in graph["blocks"] if b["parent_operation"] in nodes
            and nodes[b["parent_operation"]]["operation"] == "tt.reduce" and len(b["operations"]) == 2
            and _INTEGER_COMBINER.fullmatch(printed[b["operations"][0]])}


def inventory(graph, text):
    """Hash typed expressions and preserve the ordered observable trace.

    Every load, store, control transfer and region result is retained.
    Identical pure expressions may have several physical definitions.
    """
    nodes = {n["id"]: n for n in graph["nodes"]}
    values = {v["id"]: v for v in graph["values"]}
    types = {i: _normal_logical_text(v["type"], shared_views=True) for i, v in values.items()}
    public, printed = _printed(text, [n for n in nodes.values() if n["operation"] not in {"builtin.module", "tt.func"}])
    function, = [n["id"] for n in nodes.values() if n["operation"] == "tt.func"]
    bodies = defaultdict(list)
    for b in graph["blocks"]:
        bodies[b["parent_operation"]].append(b)
    entry, = bodies[function]
    bindings, visits, access = {}, set(), {}

    def walk(block, path):
        if block["id"] in visits:
            raise ValueError("duplicated-width-ssa-block")
        visits.add(block["id"])
        for i, dst in enumerate(block["arguments"]):
            bindings[dst] = path, i, types[dst]
        events, controls, reductions = [], 0, 0
        for oid in block["operations"]:
            node = nodes[oid]
            name, effect = node["operation"], node["memory_effect"]
            inputs, outputs = node["inputs"], node["outputs"]
            args = tuple(bindings[v] for v in inputs)
            if name == "ttg.convert_layout":
                if len(inputs) != 1 or len(outputs) != 1 or types[inputs[0]] != types[outputs[0]] or effect != "none":
                    raise ValueError("invalid-width-distribution-erasure")
                bindings[outputs[0]] = args[0]
                continue
            signature = (printed[oid], sorted(node["integer_attributes"].items()), args, tuple(types[v] for v in outputs))
            if name in ACCESS_OPS:
                _, _, mask, _ = access_operands(node, values)
                key = path, len(events), effect, signature
                access[oid] = _digest(bindings[mask]) if mask is not None else None
                events.append(_digest(key))
            elif name in _SCOPED and effect == "none":
                # Child arguments are tied to their owner's position and
                # type. Keep branch/loop yields and reduction combiner DAG.
                index = controls if name != "tt.reduce" else reductions
                nested = sorted(bodies[oid], key=lambda b: b["region_index"])
                if len(nested) != node["region_count"] and not (name == "scf.if" and len(nested) == 1):
                    raise ValueError("unbound-width-ssa-regions")
                if len({b["region_index"] for b in nested}) != len(nested):
                    raise ValueError("unbound-width-ssa-blocks")
                child = tuple(walk(b, (*path, (name, index, b["region_index"]))) for b in nested)
                key = name, signature, child
                if name == "tt.reduce":
                    reductions += 1
                else:
                    controls += 1
                    events.append(_digest(key))
            elif name in _ENDS and effect == "none":
                key = signature
                events.append(_digest(key))
            elif effect == "none" and not node["region_count"] and (name in _PURE or name.startswith(_PURE_PREFIX)):
                key = signature
            else:
                raise ValueError("unsupported-width-ssa-expression:" + name)
            for i, dst in enumerate(outputs):
                bindings[dst] = _digest((key, i))
        return tuple(events)

    trace = walk(entry, ("entry",))
    if len(visits) != len(graph["blocks"]) - 1 or len(bindings) != len(values):
        raise ValueError("partial-width-ssa-trace")
    return dict(logical=_digest((public, trace)), masks=[access[i] for i in nodes if i in access])

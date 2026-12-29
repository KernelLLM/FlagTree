"""Pair logical memory expressions without erasing physical work.

The caller verifies both modules, their origin, launch and native inventories.
The text binds attributes absent from the graph (including dense constants).
The graph binds SSA uses, including shadowed names and individual results.
"""
from collections import Counter
from hashlib import sha256
import re

from ...analysis.control_pairing import _normal_logical_text

_CONVERT = re.compile(r"\s*%[\w.$-]+ = ttg\.convert_layout %[\w.$-]+(?:#\d+)? : "
                      r"(tensor<.+, #physical>) -> \1")
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|%[\w.$-]+')
_CONSTANT = re.compile(r"\s*% = (arith\.constant .+)")
READ_OPS = {"tt.load", "hcug.buffer_load"}
ACCESS_OPS = READ_OPS | {"tt.store", "hcug.buffer_store"}
BUFFER_OPS = {"hcug.buffer_load", "hcug.buffer_store"}


def access_operands(node, values):
    """Return the base, offset, mask and payload SSA IDs from a verified access."""
    name = node["operation"]
    inputs, outputs = node["inputs"], node["outputs"]
    load = name in READ_OPS
    if (name not in ACCESS_OPS or len(outputs) != int(load) or node["region_count"]
            or node["memory_effect"] != ("read" if load else "write")):
        raise ValueError("unsupported-access-operands")
    if name not in BUFFER_OPS:
        mask_index = 1 if load else 2
        if not mask_index <= len(inputs) <= 3 or "!tt.ptr<" not in values[inputs[0]]["type"]:
            raise ValueError("unsupported-access-operands")
        return (inputs[0], None, inputs[mask_index] if len(inputs) > mask_index else None,
                outputs[0] if load else inputs[1])

    required = 2 if load else 3
    if len(inputs) < required:
        raise ValueError("missing-buffer-access-operands")
    base, offset = inputs[required - 2:required]
    payload = outputs[0] if load else inputs[0]
    shape = values[payload].get("shape")
    if (not values[base]["type"].startswith("!tt.ptr<") or not shape
            or values[offset].get("shape") != shape or values[offset].get("element_type") != "i32"):
        raise ValueError("unsupported-buffer-base-or-offset")
    optional = inputs[required:]
    if optional and values[optional[0]]["type"] == "i32":
        optional = optional[1:]
    mask = None
    if optional and values[optional[0]].get("element_type") == "i1" and values[optional[0]].get("shape") == shape:
        # One optional i1 tensor could also be a load's fallback value.
        # A verified non-i1 payload or a separate fallback disambiguates it.
        if load and values[payload].get("element_type") == "i1" and len(optional) == 1:
            raise ValueError("ambiguous-buffer-mask")
        mask, *optional = optional
    if optional and (not load or mask is None or len(optional) != 1
                     or values[optional[0]]["type"] != values[payload]["type"]):
        raise ValueError("unsupported-buffer-mask-or-fallback")
    return base, offset, mask, payload


def _program(text, conversions):
    kept = []
    for line in _normal_logical_text(text, shared_views=True).splitlines():
        if _CONVERT.fullmatch(line):
            conversions -= 1
        else:
            kept.append(_TOKEN.sub(lambda m: "%" if m[0][0] == "%" else m[0], line))
    if conversions:
        raise ValueError("unverified-distribution-conversion")
    return "\n".join(kept)


def _leading_constant_literals(program, graph):
    """Match the leading-constant scope of native sameScoredLayout."""
    nodes = {node["id"]: node for node in graph["nodes"]}
    leading = set()
    for block in graph["blocks"]:
        for oid in block["operations"]:
            node = nodes[oid]
            if (node["operation"] != "arith.constant" or node["inputs"] or len(node["outputs"]) != 1
                    or node["memory_effect"] != "none" or node["region_count"]):
                break
            leading.add(oid)
    if not leading:
        return program, {}
    lines = program.splitlines()
    printed = [(index, match[1]) for index, line in enumerate(lines) if (match := _CONSTANT.fullmatch(line))]
    graph_constants = [node["id"] for node in graph["nodes"] if node["operation"] == "arith.constant"]
    if len(printed) != len(graph_constants):
        return program, {}
    bound = {oid: (index, literal) for oid, (index, literal) in zip(graph_constants, printed, strict=True)
             if oid in leading}
    removed = {index for index, _ in bound.values()}
    return "\n".join(line for index, line in enumerate(lines) if index not in removed), {
        oid: literal for oid, (_, literal) in bound.items()
    }


def inventory(graph, text, *, normal=False):
    """One signature per defined program and a physical type tuple per access."""
    values = {v["id"]: v for v in graph["values"]}
    types = {key: value["type"] for key, value in values.items()}
    binding, flags, constants, roots = {}, {}, {}, {}
    entry, = [n["id"] for n in graph["nodes"] if n["operation"] == "tt.func"]
    first = next((b["id"] for b in graph["blocks"] if b["parent_operation"] == entry), None)
    if first is None:
        raise ValueError("missing-entry-block")
    ops, blocks, sites, layouts = [], [], [], []
    limits = set()
    conversions = sum(node["operation"] == "ttg.convert_layout" for node in graph["nodes"])
    program = _program(text, conversions)
    program, normalized_constants = _leading_constant_literals(program, graph) if normal else (program, {})
    declarations = Counter()
    ordinary = (n for n in graph["nodes"] if n["operation"] != "ttg.convert_layout"
                and n["id"] not in normalized_constants)
    ordinal = {n["id"]: i for i, n in enumerate(ordinary)}
    for block in graph["blocks"]:
        b = block["id"]
        args = block["arguments"]
        blocks.append((b, ordinal[block["parent_operation"]], block["region_index"], len(args),
                       tuple(ordinal[k] for k in block["operations"] if k in ordinal)))
        for index, arg in enumerate(args):
            binding[arg] = ("arg", b, index)
            flags[arg] = frozenset() if b == first else frozenset({"region-argument"})
            if b == first and types[arg].startswith("!tt.ptr<"):
                roots[arg] = (index,)

    for node in graph["nodes"]:
        oid, name = node["id"], node["operation"]
        inputs, outputs = node["inputs"], node["outputs"]
        effect, attrs = node["memory_effect"], node["integer_attributes"]
        if name == "ttg.convert_layout":
            src, = inputs
            dst, = outputs
            if effect != "none" or attrs or node["region_count"]:
                raise ValueError("effectful-distribution-conversion")
            binding[dst], flags[dst] = binding[src], flags[src]
            if src in roots:
                roots[dst] = roots[src]
            if src in constants:
                constants[dst] = constants[src]
            continue
        if oid in normalized_constants:
            output, = outputs
            value_type = _normal_logical_text(types[output], shared_views=True)
            literal = normalized_constants[oid]
            key = ("leading-constant", node["block"], value_type, literal)
            binding[output], flags[output] = key, frozenset()
            declarations[key] += 1
            if types[output] == "i1" and attrs.get("value") in (-1, 0, 1):
                constants[output] = bool(attrs["value"])
            continue
        uses = tuple(binding[v] for v in inputs)
        ops.append((node.get("block"), name, uses, len(outputs), effect, sorted(attrs.items())))
        deps = frozenset().union(*(flags[v] for v in inputs))
        if name == "arith.constant" and len(outputs) == 1 and types[outputs[0]] == "i1":
            bit = attrs.get("value")
            if bit in (-1, 0, 1):
                constants[outputs[0]] = bool(bit)
        root = None
        if name in ("tt.splat", "tt.broadcast", "tt.expand_dims", "tt.reshape", "tt.trans",
                    "tt.addptr", "tt.bitcast"):
            root = roots.get(inputs[0])
            if name in ("tt.splat", "tt.broadcast", "tt.expand_dims") and inputs[0] in constants:
                dst, = outputs
                constants[dst] = constants[inputs[0]]
        if name == "arith.select":
            pred, yes, no = inputs
            if pred in constants:
                chosen = yes if constants[pred] else no
                deps, root = flags[chosen], roots.get(chosen)
            elif binding[yes] == binding[no]:
                deps, root = flags[yes], roots.get(yes)
            else:
                deps |= {"conditional"}
                if yes in roots and no in roots:
                    root = tuple(sorted(set(roots[yes] + roots[no])))
        if name in ACCESS_OPS:
            base, offset, mask, _ = access_operands(node, values)
            if attrs.get("isVolatile"):
                limits.add("volatile-access")
            # Argument indices describe possible bases, not disjoint allocations.
            # "all" means an unmasked expression per visit, not a hardware wave.
            active = True if mask is None else constants.get(mask)
            address_dependencies = flags[base] if offset is None else flags[base] | flags[offset]
            sites.append(dict(block=node["block"], op=name, masked=mask is not None,
                              mask_key=repr(binding[mask]) if mask is not None else None,
                              mask_domain={True: "all", False: "none", None: "symbolic"}[active],
                              pointer_arguments=roots.get(base), address_dependencies=sorted(address_dependencies),
                              mask_dependencies=sorted(flags[mask]) if mask is not None else []))
            layouts.append(tuple(types[v] for v in (*inputs, *outputs)))
            deps |= {"loaded-value"}
        elif effect != "none" or name.startswith("ttg.local_"):
            limits.add("unsupported-effect-order")
        if name in ("tt.reduce", "tt.scan", "ttg.local_load") or node["region_count"] and outputs:
            deps |= {"region-result"}
        for index, output in enumerate(outputs):
            binding[output] = ("result", ordinal[oid], index)
            flags[output] = deps
            if root is not None and "!tt.ptr<" in types[output]:
                roots[output] = root

    if len(binding) != len(values) or len(ops) != len(ordinal):
        raise ValueError("incomplete-access-bindings")
    if "allow_reorder" in text:
        limits.add("layout-dependent-element-order")
    logical_contract = (program, blocks, ops)
    if declarations:
        # Equal typed literals have equal SSA values. Retain each declaration
        # in the logical multiset and every original ID in the physical graph.
        logical_contract += (sorted(declarations.items()),)
    logical = sha256(repr(logical_contract).encode()).hexdigest()
    return dict(logical=logical, sites=sites, layouts=layouts, limits=limits, conversions=conversions)


def pair_accesses(left, right):
    """An identical symbolic mask is not an active-lane count or a packet price."""
    limits = left["limits"] | right["limits"]
    if left["logical"] != right["logical"] or left["sites"] != right["sites"]:
        limits.add("different-logical-ssa-or-access-order")
    if limits:
        return dict(proved=False, reasons=sorted(limits))
    changed = [i for i, (x, y) in enumerate(zip(left["layouts"], right["layouts"], strict=True)) if x != y]
    return dict(proved=True, logical_sha256=left["logical"], sites=len(left["sites"]),
                changed_layout_sites=changed, conversion_delta=right["conversions"] - left["conversions"])

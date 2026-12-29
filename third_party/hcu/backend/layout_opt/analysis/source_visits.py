"""Map each priced normal region to common source or arm-local visits."""

from collections import defaultdict
from copy import deepcopy
from functools import cache
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
import re


SCHEMA = "hcu-common-source-visits-v1"
_STAGE = "after-f32-dot-tc-remove-layout-conversions-before-optimize-thread-locality-v1"
_SCALAR = re.compile(r"(?:i\d+|index|!tt\.ptr<[^>]+>)\Z")
_SINGLE = re.compile(r"tensor<((?:1x)+)(i\d+|index|!tt\.ptr<[^>]+>)(?:, .*)?>\Z")
_SINGLE_ALIASES = {"tt.splat", "tt.expand_dims", "tt.broadcast", "tt.reshape", "ttg.convert_layout"}
_PURE_INTEGER_REDUCERS = {"arith.addi", "arith.minsi", "arith.minui", "arith.maxsi", "arith.maxui",
                          "arith.andi", "arith.ori", "arith.xori"}
_SHA = re.compile(r"[\da-f]{64}\Z")
_STRUCTURED = {"scf.for", "scf.if"}
_CFG = {"cf.br", "cf.cond_br"}
_SCALAR_OPS = {"arith.constant", "arith.addi", "arith.subi", "arith.muli", "arith.divsi", "arith.divui",
               "arith.remsi", "arith.remui", "arith.extsi", "arith.extui", "arith.trunci", "arith.index_cast",
               "arith.index_castui", "arith.cmpi", "arith.andi", "arith.ori", "arith.xori", "arith.shrsi",
               "arith.shrui", "arith.shli", "arith.minsi", "arith.minui", "arith.maxsi", "arith.maxui",
               "arith.select", "tt.addptr", "tt.get_program_id", "tt.get_num_programs", "tt.load"}
_LIMIT = 512


def _digest(text):
    return sha256(text.encode()).hexdigest()


def _hash(value):
    return _digest(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def _transport_identity(export, input_text, context):
    if not isinstance(export, dict) or export.get("schema") != "hcu-layout-transport-module-v1":
        raise ValueError("unavailable-priced-transport-module")
    text = export.get("ttgir")
    if (not isinstance(text, str) or not text or export.get("sha256") != _digest(text)
            or export.get("input_sha256") != _digest(input_text)
            or export.get("execution_context_sha256") != _digest(context)):
        raise ValueError("unbound-priced-transport-module")
    return text


def normal_transport_closure(native, module, row, context):
    """Observe transport and matrix ownership on the same immutable Normal."""
    identity = row["physical_input_sha256"]
    if (not module.verify() or _digest(module.str_nodebug()) != identity
            or module.get_int_attr("ttg.num-warps") != row["num_warps"]
            or module.get_int_attr("ttg.num-ctas") != 1):
        raise ValueError("unbound-normal-transport-input")
    closure = json.loads(native.analyze_current_layout_transport_closure(module, context))
    if closure.get("available") is not True:
        raise ValueError("incomplete-normal-transport-closure")
    if (_digest(module.str_nodebug()) != identity or closure.get("input_sha256", identity) != identity
            or closure.get("execution_context_sha256", _digest(context)) != _digest(context)):
        raise ValueError("changed-normal-transport-input")
    return closure


def normal_transport_facts(native, module, row, context):
    """Keep final Normal allocation distinct from transport and price applicability."""
    from ..core.physical import normal_lds_capacity

    capacity = normal_lds_capacity(native, module, row)
    closure = normal_transport_closure(native, module, row, context)
    return closure, {"normal_lds_capacity": capacity}


def priced_transport_visits(native, ordinary, options, grid, visits, *, arm_id, row=None):
    """Observe and price the same read-only typed transport materialization."""
    from triton._C.libtriton import ir

    from ..models.control.default_source_cost import _normal_service

    context = options.layout_execution_context
    original = ordinary.str_nodebug()
    if row and row.get("physical_input_sha256"):
        closure, resources = normal_transport_facts(native, ordinary, row, context)
        physical = _normal_service(native, ordinary, context,
                                   options.layout_analytic_resource_fallback_profile, grid)
        if not physical.get("physical_wave_work") or physical.get("normal_scan_services"):
            raise ValueError("unbound-normal-transport-physical-work")
        identity = row["physical_input_sha256"]
        mapping = map_normal_visits(visits, ordinary, native, context,
                                    source_sha256=visits["source_sha256"], arm_id=arm_id)
        if (mapping.get("proved") and mapping.get("normal_sha256") != identity
                or ordinary.str_nodebug() != original):
            raise ValueError("changed-normal-priced-transport-input")
        return dict(width=row["num_warps"], launch_grid=grid, transport_closure=closure,
                    resource_contract={"resources": resources},
                    projected={"physical": physical["physical_wave_work"]}, visit_mapping=mapping,
                    transport_module_sha256=identity, physical_input_sha256=identity)
    assets = json.loads(native.project_layout_transport_closure(
        ordinary, options.arch, options.num_stages, options.matrix_instr_nonkdim,
        options.kpack, options.mmac_layout_force, context, include_transport_module=True))
    export = assets.get("transport_module")
    text = _transport_identity(export, original, context)
    with TemporaryDirectory(prefix="hcu-priced-transport-") as temporary:
        path = Path(temporary) / "transport.ttgir"
        path.write_text(text, encoding="utf-8")
        module = ir.parse_mlir_module(str(path), ordinary.context)
        module.context = ordinary.context
    width = ordinary.get_int_attr("ttg.num-warps")
    if (not module.verify() or module.str_nodebug() != text
            or module.get_int_attr("ttg.num-warps") != width):
        raise ValueError("invalid-priced-transport-materialization")
    physical = _normal_service(native, module, context, options.layout_analytic_resource_fallback_profile, grid)
    if not physical.get("physical_wave_work"):
        raise ValueError("unbound-priced-transport-physical-work")
    mapping = map_normal_visits(visits, module, native, context, source_sha256=visits["source_sha256"], arm_id=arm_id)
    if ((mapping.get("proved") and mapping.get("normal_sha256") != export["sha256"])
            or ordinary.str_nodebug() != original or module.str_nodebug() != text):
        raise ValueError("changed-priced-transport-materialization")
    return dict(width=width, launch_grid=grid, transport_closure=assets["shared_transport"],
                resource_contract={"resources": assets["resources"]},
                projected={"physical": physical["physical_wave_work"]}, visit_mapping=mapping,
                transport_module_sha256=export["sha256"])


def _outline_graph(module):
    """Read native region nesting without an ownership projection on raw TTIR."""
    nodes, blocks, regions = [], {}, {}

    def visit(operation):
        oid = len(nodes)
        name = operation.get_name()
        for i in range(operation.get_num_regions()):
            regions[operation.get_region(i).id()] = oid, i
        block = operation.get_block()
        if block is not None:
            key = block.id()
            if key not in blocks:
                blocks[key] = dict(id=key, region=block.get_parent().id(), operations=[],
                                   arguments=[block.arg(i).id() for i in range(block.get_num_arguments())])
            blocks[key]["operations"].append(oid)
        nodes.append(dict(id=oid, operation=name, inputs=[operation.get_operand(i).id()
                         for i in range(operation.get_num_operands())], outputs=[]))

    module.walk(visit)
    for block in blocks.values():
        block["parent_operation"], block["region_index"] = regions[block.pop("region")]
    return dict(nodes=nodes, blocks=list(blocks.values()), values=[], outline_only=True)


def _inspect(module, native, execution_context, *, scope_factory=None):
    if not module.verify():
        raise ValueError("invalid-visit-input-ttgir")
    text = module.str_nodebug()
    if re.search(r"(?:unsignedCmp|scf[.]for +unsigned)", text):
        raise ValueError("unsigned-loop-comparison-not-bound-by-native-visits")
    if len(text) > 2 ** 21:
        raise ValueError("visit-input-size-limit")
    closure = json.loads(native.analyze_current_layout_transport_closure(module, execution_context))
    if module.get_int_attr("ttg.num-warps") is None and re.search(r"\btt\.scan\b", text):
        # The published ownership probe assumes distributed encodings for
        # scans. Raw TTIR has no encodings. The native control report and
        # read-only MLIR block outline suffice without making that assumption.
        graph = _outline_graph(module)
    else:
        graph = json.loads(native.analyze_early_layout(module, execution_context, _STAGE, 1))
        if (not graph.get("available") or graph.get("passes_executed") != 0 or
                graph.get("input_sha256") != _digest(text) or
                graph.get("execution_context_sha256") != _digest(execution_context)):
            raise ValueError("unbound-visit-native-graph")
    if module.str_nodebug() != text:
        raise ValueError("visit-observer-mutated-input")
    if scope_factory is not None:
        return scope_factory(module, graph, closure["scoped_work"], module.get_entry_func_name(), execution_context)
    return _Scope(graph, closure["scoped_work"], module.get_entry_func_name())


class _Scope:
    def __init__(self, graph, scope, function, *, scalar_pattern=None, scalar_ops=None,
                 guard_operands=None, guard_attributes=None, unsupported_guard_nodes=None):
        self.scalar_pattern = _SCALAR if scalar_pattern is None else scalar_pattern
        self.scalar_ops = _SCALAR_OPS if scalar_ops is None else scalar_ops
        self.guard_operands = guard_operands or {}
        self.guard_attributes = guard_attributes or {}
        self.unsupported_guard_nodes = unsupported_guard_nodes or set()
        self.nodes = {node["id"]: node for node in graph["nodes"]}
        self.outline_only = graph.get("outline_only", False)
        self.values = {value["id"]: value for value in graph["values"]}
        self.blocks = {block["id"]: block for block in graph["blocks"]}
        self.children = defaultdict(list)
        self.arguments = {}
        for block in graph["blocks"]:
            self.children[block["parent_operation"]].append(block["id"])
            for index, value in enumerate(block["arguments"]):
                self.arguments[value] = block["id"], index
        self.defs = {value: (node["id"], i) for node in graph["nodes"] for i, value in enumerate(node["outputs"])}
        owners = [node["id"] for node in graph["nodes"] if node["operation"] == "tt.func"]
        if len(owners) != 1 or not function:
            raise ValueError("visit-scope-requires-one-entry-function")
        self.function, self.function_id = function, owners[0]
        self.top = self.children[self.function_id]
        self.region_of, self.block_of, self.stems = {}, {}, {}
        structured = defaultdict(list)
        for record in scope["structured_control"]:
            structured[record["region"]].append(record)
        jumps = {record["region"]: record for record in scope["cfg"]}
        self.controls = {}
        self.jumps = {}
        self.scalar_reads = {}
        self.entry_read_prefix = set()
        for oid in self.blocks[self.top[0]]["operations"]:
            node = self.nodes[oid]
            effect = node.get("memory_effect")
            if effect not in {"none", "read"} or node.get("region_count") != 0:
                break
            if node["operation"] == "tt.load" and effect == "read":
                self.entry_read_prefix.add(oid)

        def index(block, name):
            self.region_of[block], self.block_of[name] = name, block
            ordinal = 0
            read_ordinal = 0
            for oid in self.blocks[block]["operations"]:
                node = self.nodes[oid]
                kind = node["operation"]
                if kind == "tt.load" and node["outputs"] and self.scalar_pattern.fullmatch(self.values[node["outputs"][0]]["type"]):
                    self.scalar_reads[oid] = name, read_ordinal
                    read_ordinal += 1
                if kind in _CFG:
                    fact = jumps.pop(name, None)
                    if (fact is None or fact["kind"] != kind or oid != self.blocks[block]["operations"][-1]
                            or block not in self.top):
                        raise ValueError("unsupported-normal-cfg-region")
                    slots = fact["successors"]
                    if len(slots) != (2 if kind == "cf.cond_br" else 1) or any(
                            type(i) is not int or not 0 <= i < len(self.top) for i in slots):
                        raise ValueError("invalid-native-cfg-successors")
                    self.jumps[block] = oid, fact, [self.top[i] for i in slots]
                if kind not in _STRUCTURED:
                    # Reduce, scan and other typed dataflow regions are not
                    # control nodes. Their own work remains priced by the arm.
                    continue
                if ordinal >= len(structured[name]) or structured[name][ordinal]["kind"] != kind:
                    raise ValueError("native-structured-visit-inventory-differs")
                fact = structured[name][ordinal]
                self.stems[oid] = f"{name}/{kind}.{ordinal}"
                ordinal += 1
                bodies = {self.blocks[b]["region_index"]: b for b in self.children[oid]}
                if len(bodies) != len(self.children[oid]) or set(bodies) not in ({0}, {0, 1}):
                    raise ValueError("non-single-block-structured-visit")
                if kind == "scf.for" and len(bodies) != 1:
                    raise ValueError("invalid-normal-loop-body")
                self.controls[oid] = fact, bodies
                for part, body in sorted(bodies.items()):
                    index(body, f"{self.stems[oid]}/{part}.0")
            if ordinal != len(structured.pop(name, ())):
                raise ValueError("unsupported-native-structured-visit")

        for i, block in enumerate(self.top):
            index(block, f"{function}/0.{i}")
        if structured or jumps:
            raise ValueError("unmapped-native-control-facts")
        self.incoming = defaultdict(list)
        for predecessor, (oid, _, targets) in self.jumps.items():
            node = self.nodes[oid]
            cursor = int(node["operation"] == "cf.cond_br")
            for outcome, successor in enumerate(targets):
                count = len(self.blocks[successor]["arguments"])
                self.incoming[successor].append((predecessor, outcome, node["inputs"][cursor:cursor + count]))
                cursor += count
            if cursor != len(node["inputs"]):
                raise ValueError("cfg-block-argument-arity-unproved")

    def yielded(self, block):
        node = self.nodes[self.blocks[block]["operations"][-1]]
        if node["operation"] != "scf.yield":
            raise ValueError("missing-structured-yield")
        return node["inputs"]

    def singleton_type(self, value):
        raw = self.values[value]["type"]
        if self.scalar_pattern.fullmatch(raw):
            return raw, 0
        match = _SINGLE.fullmatch(raw)
        if not match:
            raise ValueError("source-control-value-is-not-logically-scalar")
        return match[2], match[1].count("x")

    def singleton_reduce_input(self, oid, element, rank):
        node = self.nodes[oid]
        arg, = node["inputs"]
        source_element, source_rank = self.singleton_type(arg)
        block, = self.children[oid]
        args = self.blocks[block]["arguments"]
        combiner, terminator = [self.nodes[i] for i in self.blocks[block]["operations"]]
        axis = node["integer_attributes"].get("axis")
        if (source_element != element or source_rank != rank + 1 or type(axis) is not int
                or not 0 <= axis < source_rank or len(args) != 2
                or combiner["operation"] not in _PURE_INTEGER_REDUCERS or combiner["memory_effect"] != "none"
                or combiner["region_count"] != 0 or sorted(combiner["inputs"]) != sorted(args)
                or terminator["operation"] != "tt.reduce.return" or len(combiner["outputs"]) != 1
                or terminator["inputs"] != combiner["outputs"]):
            raise ValueError("unproved-singleton-integer-reduction")
        # No combiner executes when there is one element along the reduce axis.
        return arg

    def guard(self, operation, count, *, singleton=False):
        """Fingerprint only the source's scalar count/predicate recurrence."""
        pending, checked = {}, {}

        def for_carry(oid, block, index):
            key = self.stems[oid], index
            pending[key] = self.nodes[oid]["inputs"][index + 3], self.yielded(block)[index]
            return key

        @cache
        def expression(value):
            row = self.values[value]
            if singleton:
                element, rank = self.singleton_type(value)
            else:
                element, rank = row["type"], 0
                if not self.scalar_pattern.fullmatch(element):
                    raise ValueError("non-scalar-source-visit-expression")
            if value in self.arguments:
                block, index = self.arguments[value]
                owner = self.blocks[block]["parent_operation"]
                if owner == self.function_id:
                    if block == self.top[0]:
                        meaning = "argument", index
                    else:
                        key = self.region_of[block], index
                        definitions = sorted(self.incoming[block])
                        if not definitions:
                            raise ValueError("unbound-normal-cfg-value")
                        pending[key] = tuple(values[index] for _, _, values in definitions)
                        meaning = "cfg-argument", key, [(self.region_of[b], outcome) for b, outcome, _ in definitions]
                elif self.nodes[owner]["operation"] == "scf.for":
                    meaning = ("induction", self.stems[owner]) if index == 0 else (
                        "carried", for_carry(owner, block, index - 1))
                else:
                    raise ValueError("unbound-normal-structured-argument")
                return _hash([element, meaning])
            oid, result = self.defs[value]
            if oid in self.unsupported_guard_nodes:
                raise ValueError("unsupported-experimental-guard-producer")
            node = self.nodes[oid]
            kind = node["operation"]
            if kind == "scf.for":
                block = self.controls[oid][1][0]
                return _hash([element, "loop-result", for_carry(oid, block, result)])
            if kind == "scf.if":
                arms = self.controls[oid][1]
                key = self.stems[oid], result
                pending[key] = node["inputs"][0], self.yielded(arms[0])[result], self.yielded(arms[1])[result]
                return _hash([element, "if-result", key])
            if len(node["outputs"]) != 1 or result != 0:
                raise ValueError("unmodeled-source-visit-scalar-producer")
            if singleton and kind in _SINGLE_ALIASES:
                arg, = node["inputs"]
                if self.singleton_type(arg)[0] != element:
                    raise ValueError("unproved-singleton-layout-conversion")
                return expression(arg)
            if singleton and kind == "tt.reduce":
                return expression(self.singleton_reduce_input(oid, element, rank))
            if kind not in self.scalar_ops:
                raise ValueError("unmodeled-source-visit-scalar-producer")
            attributes = self.guard_attributes.get(oid, node["integer_attributes"])
            inputs = self.guard_operands.get(oid, node["inputs"])
            read = self.scalar_reads.get(oid)
            if kind == "tt.load":
                if singleton:
                    types = [self.singleton_type(arg)[0] for arg in inputs]
                    if (oid not in self.entry_read_prefix or len(types) not in (1, 3)
                            or types[0] != f"!tt.ptr<{element}>" or (len(types) == 3 and types[1:] != ["i1", element])):
                        raise ValueError("unproved-singleton-entry-read")
                    # The entire prefix is free of control, writes and opaque operations.
                    # Deduplicating here identifies values, never physical memory work.
                    read = "read-only-entry-prefix"
                elif len(inputs) != 1 or node["memory_effect"] != "read":
                    raise ValueError("unmodeled-source-visit-control-load")
            if kind == "arith.constant":
                if singleton and rank:
                    literal = node.get("singleton_integer_constant")
                    if type(literal) is not int:
                        raise ValueError("unproved-singleton-integer-constant")
                    attributes = {"value": literal}
                elif "value" not in attributes:
                    raise ValueError("unmodeled-source-visit-constant")
            if singleton and ((kind in {"tt.get_program_id", "tt.get_num_programs"} and "axis" not in attributes)
                              or (kind == "arith.cmpi" and "predicate" not in attributes)):
                raise ValueError("unbound-source-visit-operation-attribute")
            return _hash([element, kind, attributes, read, [expression(arg) for arg in inputs]])

        try:
            values = self.nodes[operation]["inputs"][:count]
            if len(values) != count:
                return None
            roots = [expression(value) for value in values]
            while unmatched := pending.keys() - checked.keys():
                key = min(unmatched)
                checked[key] = [expression(value) for value in pending[key]]
            return _hash([roots, sorted(checked.items())])
        except (KeyError, IndexError, TypeError, ValueError, RecursionError):
            return None

    def singleton_guard(self, operation, count):
        if not self.outline_only:
            signature = self.guard(operation, count, singleton=True)
            if signature is not None:
                return _hash(["singleton-logical-control-v1", signature])
        return None

    def guard_identity(self, operation, count, native):
        if native.get("scalar_expression_available") is True:
            return _hash(["native", native["expressions"]])
        if not self.outline_only:
            return self.guard(operation, count)
        return None

    def tree(self):
        seen = set()

        def render(block, active, path):
            if len(seen) >= _LIMIT or len(active) >= 64 or block in active:
                raise ValueError("cyclic-or-oversize-visit-tree")
            seen.add(path)
            if block is None:
                return dict(kind="sequence", region=None, path=path, children=[])
            result = dict(kind="sequence", region=self.region_of[block], path=path, children=[])
            # Scope equivalence to a single invocation of this block. Never
            # equate separate loads just because their address text matches.
            shared = {}
            active = active | {block}
            for oid in self.blocks[block]["operations"]:
                kind = self.nodes[oid]["operation"]
                if kind in _STRUCTURED:
                    fact, bodies = self.controls[oid]
                    if kind == "scf.for":
                        trips = fact.get("exact_trips")
                        child = render(bodies[0], active, f"{path}/{len(result['children'])}/0")
                        result["children"].append(dict(kind="loop", count=trips,
                            key=self.stems[oid], guard=self.guard_identity(oid, 3, fact) if trips is None else None,
                            singleton_guard=self.singleton_guard(oid, 3) if trips is None else None,
                            children=[child]))
                    else:
                        branch(result, fact, "scf.if", oid, [bodies.get(0), bodies.get(1)], active, path)
                elif kind in _CFG:
                    _, fact, targets = self.jumps[block]
                    if kind == "cf.br":
                        child = render(targets[0], active, f"{path}/jump")
                        # Unconditional CFG edges carry no independent visit.
                        result.setdefault("aliases", []).append(child)
                    else:
                        branch(result, fact, "cf.cond_br", oid, targets, active, path)
                if kind in _STRUCTURED or kind == "cf.cond_br":
                    child = result["children"][-1]
                    size = 3 if kind == "scf.for" else 1
                    inputs = tuple(self.nodes[oid]["inputs"][:size])
                    if child["count"] is None and len(inputs) == size and child.get("guard"):
                        _couple_siblings(shared, inputs, child)
            return result

        def branch(out, fact, kind, oid, targets, active, path):
            known = fact.get("exact_condition")
            positive = None if known is None else int(not known)
            index = len(out["children"])
            out["children"].append(dict(kind="branch", count=positive, key=f"{out['region']}/{kind}.{index}",
                guard=self.guard_identity(oid, 1, fact) if known is None else None,
                singleton_guard=self.singleton_guard(oid, 1) if known is None else None,
                children=[render(target, active, f"{path}/{index}/{arm}") for arm, target in enumerate(targets)]))

        return render(self.top[0], set(), "entry")


def _couple_siblings(seen, inputs, child):
    """Record equality using SSA identity, persist only a stable local key."""
    key = child["kind"], inputs, child["guard"]
    first = seen.setdefault(key, child)
    if first is not child:
        first["common_control"] = child["common_control"] = first["key"]


def _linear_parts(node):
    yield node
    for alias in node.get("aliases", ()):
        yield from _linear_parts(alias)


def _tree(node, prefix, *, root=False, domains=None, guards=None):
    kind = "root" if root else "sequence"
    terms = []
    out = dict(kind=kind, region_id=f"{prefix}/{node['path']}", children=terms)
    for current in _linear_parts(node):
        for i, child in enumerate(current["children"]):
            kw = "trip_count" if child["kind"] == "loop" else "taken_arm"
            term = dict(kind=child["kind"], region_id=f"{prefix}/{current['path']}/control-{i}",
                        children=[_tree(body, prefix, domains=domains, guards=guards) for body in child["children"]],
                        **{kw: child["count"]})
            # Keep the original unresolved guard in the outline used to match
            # Normal. Tighten only its common, source-bound visit domain.
            if kw == "taken_arm" and term[kw] is None and guards and child.get("guard") in guards:
                term[kw] = 1 - guards[child["guard"]]
                term["branch_proof"] = "bound-scalar-range"
            if domains and (visits := domains.get(child["key"])) is not None:
                term.update(minimum_visits=visits.minimum, maximum_visits=visits.maximum)
            if child.get("common_control"):
                term["common_control"] = _hash([prefix, current["path"], child["common_control"]])
            terms.append(term)
    return out


def observe_source_visits(source, native, execution_context, *, source_sha256, scope_factory=None,
                          observe_active_path=False):
    """Freeze the logical count tree once, before evaluating normal arms."""
    from triton.runtime._layout_model_context import parse_context

    parse_context(execution_context)
    if not isinstance(source_sha256, str) or not _SHA.fullmatch(source_sha256) or source_sha256 not in {
            _digest(str(source)), _digest(source.str_nodebug())}:
        raise ValueError("visit-source-digest-does-not-bind-input")
    inspector = (_inspect(source, native, execution_context) if scope_factory is None else
                 _inspect(source, native, execution_context, scope_factory=scope_factory))
    cfg = inspector.tree()
    from .heavy_load_order import source_visit_domain
    from .guard_bounds import known_condition, loop_domain

    visit_domains, guards = {}, {}
    if not re.search(r"(?:unsignedCmp|scf[.]for +unsigned)", source.str_nodebug()):
        execution = json.loads(execution_context)
        args = {r["index"]: r for r in execution["arguments"]}
        conditions = [fact for fact, _ in inspector.controls.values()]
        conditions.extend(fact for _, fact, _ in inspector.jumps.values())
        for fact in conditions:
            if (fact.get("kind") not in ("scf.if", "cf.cond_br") or fact.get("exact_condition") is not None
                    or fact.get("scalar_expression_available") is not True or len(fact.get("expressions", ())) != 1):
                continue
            value = known_condition(fact["expressions"][0], execution["grid"], args)
            if value is not None:
                guards[_hash(["native", fact["expressions"]])] = value
        for operation, (fact, _) in inspector.controls.items():
            if (fact["kind"] != "scf.for" or "exact_trips" in fact or
                    not fact.get("scalar_expression_available")):
                continue
            try:
                domain = source_visit_domain(fact["expressions"], execution)
            except (IndexError, KeyError, TypeError, ValueError):
                domain = None
            tighter = loop_domain(fact["expressions"], execution["grid"], args)
            if tighter is not None and (domain is None or (
                    tighter.minimum >= domain.minimum and
                    (domain.maximum is None or tighter.maximum is not None and tighter.maximum <= domain.maximum))):
                domain = tighter
            if domain is not None:
                visit_domains[inspector.stems[operation]] = domain
    contract = dict(schema=SCHEMA, source_sha256=source_sha256, context_sha256=_digest(execution_context),
                    scope=cfg, source_tree=_tree(cfg, "source", root=True, domains=visit_domains, guards=guards),
                    dynamic_visit_domains=visit_domains)
    if (observe_active_path and scope_factory is None and
            not re.search(r"(?:unsignedCmp|scf[.]for +unsigned|\bvolatile\b|\bisVolatile\s*=\s*true\b)",
                          source.str_nodebug())):
        from .active_path import observe_control_plan

        try:
            contract["active_path_plan"] = observe_control_plan(inspector, cfg, execution_context)
        except (IndexError, KeyError, TypeError, ValueError, RecursionError, StopIteration):
            pass
    return contract


def map_normal_visits(source_contract, normal, native, execution_context, *, source_sha256, arm_id="normal",
                      scope_factory=None):
    """Map one arm without reading or constraining another arm's TTGIR."""
    base = dict(schema=SCHEMA, proved=False, reason=None)
    try:
        if (source_contract.get("schema") != SCHEMA or source_contract["source_sha256"] != source_sha256 or
                source_contract["context_sha256"] != _digest(execution_context) or not arm_id):
            raise ValueError("normal-visit-scope-not-from-bound-source-pool")
        inspector = (_inspect(normal, native, execution_context) if scope_factory is None else
                     _inspect(normal, native, execution_context, scope_factory=scope_factory))
        actual = inspector.tree()
        unpaid_control = {"tt.return", "scf.yield", "cf.br", "cf.cond_br", "scf.for", "scf.if"}
        nonempty = sorted(inspector.region_of[block] for block in inspector.region_of
                          if any(inspector.nodes[oid]["operation"] not in unpaid_control
                                 for oid in inspector.blocks[block]["operations"]))
        return _map(source_contract, actual, arm_id) | dict(base, proved=True,
                    normal_sha256=_digest(normal.str_nodebug()), arm_id=arm_id, nonempty_regions=nonempty,
                    signed_loops=not re.search(r"(?:unsignedCmp|scf[.]for +unsigned)", normal.str_nodebug()))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError, RecursionError) as error:
        return dict(base, reason=str(error))


def _map(source, actual, arm):
    terms, extras, matches = defaultdict(list), defaultdict(list), []
    prefix = f"arm:{arm}"

    def charge(node, token):
        for part in _linear_parts(node):
            if part["region"] is not None:
                terms[part["region"]].append(dict(token=token, multiplier=1))

    def private(node, token):
        charge(node, token)
        for current in _linear_parts(node):
            for i, child in enumerate(current["children"]):
                extras[token].append(arm_control(child, current, i))

    def arm_control(child, parent, i):
        branches = []
        for body in child["children"]:
            token = f"{prefix}/{body['path']}"
            branches.append(dict(kind="sequence", region_id=token, children=[]))
            private(body, token)
        kw = "trip_count" if child["kind"] == "loop" else "taken_arm"
        return dict(kind=child["kind"], region_id=f"{prefix}/{parent['path']}/control-{i}", children=branches,
                    **{kw: child["count"]})

    def align(reference, node):
        target = f"source/{reference['path']}"
        charge(node, target)
        src, actual_controls = reference["children"], node["children"]
        used = set()
        for i, child in enumerate(actual_controls):
            def compatible(old):
                guards_match = any(old.get(name) and old[name] == child.get(name)
                                   for name in ("guard", "singleton_guard"))
                return old["kind"] == child["kind"] and old["count"] == child["count"] and (
                    old["count"] is not None or guards_match)
            hits = [(j, old) for j, old in enumerate(src) if j not in used and compatible(old)]
            exact = [(j, old) for j, old in hits if old["key"] == child["key"]]
            selected = exact or hits
            if len(selected) != 1:
                extras[target].append(arm_control(child, node, i))
                continue
            j, old = selected[0]
            used.add(j)
            matches.append(dict(normal=child["key"], source=old["key"], kind=child["kind"], count=child["count"]))
            for src_body, actual_body in zip(old["children"], child["children"], strict=True):
                align(src_body, actual_body)
        # An unconditional edge reaches its destination exactly once. Its
        # descendants are accounted locally when no common jump is present.
        for alias in _linear_parts(node):
            if alias is node:
                continue
            for i, child in enumerate(alias["children"]):
                extras[target].append(arm_control(child, alias, i))

    align(source["scope"], actual)
    return dict(source_sha256=source["source_sha256"], context_sha256=source["context_sha256"],
                source_tree=source["source_tree"], region_map=dict(terms), priced_region_ids=list(terms),
                private_attachments=dict(extras),
                shared_controls=matches)


def pair_visit_mappings(reference, candidate):
    """Combine two independent source projections. Private branches never cancel."""
    if not reference.get("proved") or not candidate.get("proved"):
        raise ValueError("one-arm-visit-mapping-unproved")
    if (any(reference[key] != candidate[key] for key in ("source_sha256", "context_sha256", "source_tree")) or
            reference["arm_id"] == candidate["arm_id"]):
        raise ValueError("inconsistent-visit-pool-or-arm-ids")
    remaining = defaultdict(list)
    for mapping in (reference, candidate):
        for token, children in mapping["private_attachments"].items():
            remaining[token].extend(deepcopy(children))
    tree = deepcopy(reference["source_tree"])
    tokens = []
    seen = set()

    def merge(node):
        key = node["region_id"]
        if key in seen or len(seen) >= 2 * _LIMIT:
            raise ValueError("cyclic-duplicate-or-oversize-visit-projection")
        seen.add(key)
        if node["kind"] in {"root", "sequence"}:
            tokens.append(key)
            node["children"].extend(remaining.pop(key, ()))
        for child in node["children"]:
            merge(child)

    merge(tree)
    if remaining:
        raise ValueError("unattached-private-visit-control")
    return dict(proved=True, schema=SCHEMA, region_tree=tree, priced_region_ids=tokens,
                control_sha256=_hash([reference["source_sha256"], reference["context_sha256"], tree]))


def project_complete_visits(mapping, costs):
    """Project complete early work onto proved visits from the same source."""
    if mapping is None or not mapping.get("proved"):
        reason = mapping.get("reason") if mapping else None
        raise ValueError(reason or "unproved-early-visit-mapping")
    if mapping.get("private_attachments"):
        raise ValueError("unproved-common-early-visits")
    missing = set(mapping["nonempty_regions"]) - costs.keys()
    if missing:
        raise ValueError("missing-early-price-for-region:" + "|".join(sorted(missing)))
    return project_visit_costs(mapping, costs)


def project_visit_costs(mapping, costs):
    """Keep every independently priced region, summing only on mapped visits."""
    if not mapping.get("proved"):
        raise ValueError("normal-visit-mapping-unproved")
    totals = defaultdict(list)
    for region, bounds in costs.items():
        if not mapping["region_map"].get(region):
            raise ValueError(f"priced-normal-region-has-no-visit:{region}")
        low, high = bounds
        if not isfinite(low) or not isfinite(high) or not 0 <= low <= high:
            raise ValueError("invalid-normal-per-visit-cost")
        for entry in mapping["region_map"][region]:
            totals[entry["token"]].append((entry["multiplier"] * low, entry["multiplier"] * high))
    return {token: tuple(map(fsum, zip(*samples, strict=True))) for token, samples in totals.items()}

"""Optional ordinary TTGIR witnesses for synchronizing physical price scenarios."""

from collections import Counter
from copy import deepcopy
from functools import cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ...analysis.control_pairing import _type_parts
from ...analysis.source_visits import _hash, _inspect, _map, _tree, pair_visit_mappings
from ...analysis.segment_bounds import tighten_segment_upper


_INT = re.compile(r"i[1-9][0-9]*\Z")
_INTEGER_DATAFLOW = {
    "arith.addi", "arith.andi", "arith.cmpi", "arith.constant", "arith.divsi", "arith.divui",
    "arith.extsi", "arith.extui", "arith.maxsi", "arith.maxui", "arith.minsi", "arith.minui",
    "arith.muli", "arith.ori", "arith.remsi", "arith.remui", "arith.select", "arith.shli",
    "arith.shrsi", "arith.shrui", "arith.subi", "arith.trunci", "arith.xori", "tt.addptr",
    "tt.broadcast", "tt.expand_dims", "tt.get_num_programs", "tt.get_program_id", "tt.make_range",
    "tt.reshape", "tt.splat", "tt.trans", "ttg.convert_layout", "tt.reduce",
    "tt.load", "hcug.buffer_load",
}
_ASSOCIATIVE_INTEGER_REDUCTIONS = {
    "arith.addi", "arith.andi", "arith.maxsi", "arith.maxui", "arith.minsi", "arith.minui",
    "arith.muli", "arith.ori", "arith.xori",
}


def _semantic_type(text):
    if not text.startswith("tensor<"):
        return text
    fields, end = _type_parts(text, len("tensor<"))
    if end != len(text) or len(fields) > 2:
        raise ValueError("unknown predicate tensor storage")
    return "tensor<" + fields[0] + ">"


def _interpret_reducer(scope, node):
    blocks = scope.children[node["id"]]
    if len(blocks) != 1 or len(node["inputs"]) != 1 or len(node["outputs"]) != 1:
        raise ValueError("non-single-integer reduction")
    body = scope.blocks[blocks[0]]
    steps = body["operations"]
    if len(steps) != 2 or len(body["arguments"]) != 2:
        raise ValueError("non-primitive integer reduction")
    op, returned = (scope.nodes[step] for step in steps)
    if (op["operation"] not in _ASSOCIATIVE_INTEGER_REDUCTIONS or op["memory_effect"] != "none"
            or op["integer_attributes"] or op["inputs"] != body["arguments"]
            or len(op["outputs"]) != 1 or not _INT.fullmatch(scope.values[op["outputs"][0]]["type"])
            or returned["operation"] != "tt.reduce.return" or returned["inputs"] != op["outputs"]):
        raise ValueError("unproved integer reduction combiner")
    return op["operation"]


def _entry_condition(scope, literals):
    """Fingerprint only the logical read and integer DAG of the first exit."""
    entry = scope.top[0]
    oid, _, _ = scope.jumps[entry]
    stop = scope.nodes[oid]
    if stop["operation"] != "cf.cond_br":
        raise ValueError("no entry guard")
    items = scope.blocks[entry]["operations"]
    for number in items[:items.index(oid)]:
        op = scope.nodes[number]
        if op["memory_effect"] not in {"none", "read"} or op["operation"].startswith(("scf.", "cf.")):
            raise ValueError("control reads may follow an observable effect")

    @cache
    def expression(value, permutation_invariant=False):
        value_type = _semantic_type(scope.values[value]["type"])
        if value in scope.arguments:
            block, ordinal = scope.arguments[value]
            if block != entry:
                raise ValueError("entry predicate is not dominated by its function arguments")
            return _hash(["argument", ordinal, value_type])
        owner, position = scope.defs[value]
        node = scope.nodes[owner]
        name = node["operation"]
        if (node["block"] != entry or name not in _INTEGER_DATAFLOW or len(node["outputs"]) != 1
                or node["memory_effect"] != ("read" if name in {"tt.load", "hcug.buffer_load"} else "none")):
            raise ValueError("unmodeled entry predicate producer")
        attributes = node["integer_attributes"]
        extra = None
        if name == "arith.constant" and "value" not in attributes:
            extra = literals[str(owner)]
        if name == "tt.reduce":
            if not _INT.fullmatch(value_type):
                raise ValueError("predicate reduction does not consume the whole tensor")
            extra = _interpret_reducer(scope, node)
            return _hash([name, value_type, attributes, extra, expression(node["inputs"][0], True)])
        if name == "tt.trans":
            raise ValueError("entry transpose permutation is unpriced")
        if name in {"ttg.convert_layout", "tt.reshape"}:
            original, = node["inputs"]
            if value_type != _semantic_type(scope.values[original]["type"]):
                raise ValueError("entry conversion changes logical type")
            if name == "tt.reshape" and not permutation_invariant:
                raise ValueError("entry reshape's ordering can affect the predicate")
            return expression(original, permutation_invariant)
        return _hash([name, position, value_type, attributes, extra, [expression(arg) for arg in node["inputs"]]])

    return expression(stop["inputs"][0])


def observe_price_controls(normal, native, binding):
    scope = _inspect(normal, native, binding)
    tree = scope.tree()
    controls = tree["children"]
    if controls and controls[0]["kind"] == "branch" and controls[0]["guard"] is None:
        try:
            # No source-lineage decision depends on this optional receipt.
            literals = json.loads(native.normal_control_integer_constants(normal))
            controls[0]["guard"] = _entry_condition(scope, literals)
        except (AttributeError, KeyError, ValueError, TypeError, RuntimeError, RecursionError):
            pass
    return tree


def correlate_price_controls(left, right, maps):
    """Align existing ordinary phases for cost deltas, independently of lineage."""
    if left is None or right is None:
        return None

    def signature(node):
        controls = []
        for term in node["children"]:
            activity = term["count"] if term["count"] is not None else term["guard"]
            controls.append((term["kind"], activity, tuple(signature(child) for child in term["children"])))
        return tuple(controls), tuple(signature(part) for part in node.get("aliases", ()))

    if signature(left) != signature(right):
        return None
    fixed = dict(maps[0], scope=left, source_tree=_tree(left, "source", root=True))
    revised = tuple(_map(fixed, tree, arm["arm_id"]) | dict(arm_id=arm["arm_id"], proved=True)
                    for tree, arm in zip((left, right), maps, strict=True))
    if any(mapping["private_attachments"] for mapping in revised):
        return None
    return revised, pair_visit_mappings(*revised)


def observe_exact_sync(normal, options, native, closure, *, collective_regions=None):
    """Observe actual pre-LLVM synchronous fences on a separate normal clone."""
    from triton._C.libtriton import ir, passes

    text = normal.str_nodebug()
    with TemporaryDirectory(prefix="layout-normal-sync-") as directory:
        path = Path(directory) / "ordinary.ttgir"
        path.write_text(text)
        clone = ir.parse_mlir_module(str(path), normal.context)
        clone.context = normal.context
        if not clone.verify() or clone.str_nodebug() != text:
            raise ValueError("unbound normal sync clone")
        native.mark_normal_sync_sites(clone)
        pm = ir.pass_manager(clone.context)
        native.passes.ttgpuir.add_update_async_wait_count(pm, options.arch)
        native.passes.ttgpuir.add_optimize_lds_usage(pm, options.arch, 0)
        passes.convert.add_scf_to_cf(pm)
        passes.gluon.add_inliner(pm)
        passes.convert.add_index_to_llvmir(pm)
        native.passes.ttgpuir.add_allocate_shared_memory(pm)
        pm.run(clone, "layout_exact_synchronous_lds")
        facts = json.loads(native.observe_normal_sync_sites(clone))
    if facts.get("available") is not True or normal.str_nodebug() != text or not clone.verify():
        raise ValueError(facts.get("reason") or "incomplete normal sync analysis")
    sites = {
        row["operation"]: row["frequency"]["control_region"]
        for row in closure["operations"] if row["available"]
    }
    # The collective planner and conversion closure share the same normal
    # operation numbering. Only callers with a complete scratch plan opt in.
    if collective_regions:
        if not collective_regions.keys().isdisjoint(sites):
            raise ValueError("collective aliases a different ordinary effect")
        sites.update(collective_regions)
    actual_sites = [row["site"] for row in facts["effects"]]
    if len(sites) != len(actual_sites) or set(sites) != set(actual_sites):
        raise ValueError("ordinary shared packet inventory differs at membar")
    inserted = [row["site"] for row in facts["fences"] if row["inserted"]]
    if any(site not in sites for site in inserted):
        raise ValueError("synchronization has no physical-scope anchor")
    return dict(normal_sha256=sha256(text.encode()).hexdigest(), effects=facts["effects"],
                allocated_shared_bytes=clone.get_int_attr("ttg.shared"), fences=facts["fences"],
                per_region_inserted=dict(Counter(sites[site] for site in inserted)))


def attach_normal_sync_prices(arm, normal, options, native):
    """Make precision witnesses available; keep normal prices on any failure."""
    closure = arm["closure"]
    pending = any(row["transport_kind"] == "explicit-local" and row.get("dependency_group") is None
                  for row in closure["operations"])
    if not pending or not arm["synchronous_local_only"] or not hasattr(native, "observe_normal_sync_sites"):
        return arm
    controls = None
    if hasattr(native, "normal_control_integer_constants"):
        try:
            controls = observe_price_controls(normal, native, options.layout_execution_context)
        except (KeyError, RuntimeError, TypeError, ValueError):
            pass
    proof = None
    failure = None
    try:
        proof = observe_exact_sync(normal, options, native, closure)
        if (proof["normal_sha256"] != arm["normal_sha256"] or
                proof["allocated_shared_bytes"] != arm["normal_shared_bytes"]):
            raise ValueError("synchronization and price bind different shared allocation")
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
        proof = None
        failure = str(error)
    return arm | dict(ordinary_price_controls=controls, exact_normal_sync=proof, normal_sync_failure=failure,
                      segment_geometry_applicable=True)


def refine_normal_segment_prices(arm, normal, options, native):
    """Refine one arm's sector endpoint; its coarse prices remain intact."""
    if not arm.get("segment_geometry_applicable"):
        return arm, "not-applicable"
    try:
        memory, evidence = tighten_segment_upper(normal, native, options.layout_execution_context,
                                                 arm["memory_regions"], arm["normal_memory_accesses"],
                                                 normal.get_int_attr("ttg.threads-per-warp"))
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
        return arm, "unavailable"
    if not evidence:
        return arm, "unchanged"
    cache = {key: value for key, value in arm.get("_regional_price_cache", {}).items()
             if key[1] != "segment-upper"}
    return arm | dict(memory_regions=memory, scalar_segment_bound_evidence=evidence,
                      _regional_price_cache=cache), "tightened"


def matrix_entry_arms(certificate, dot_regions, mappings):
    entry = certificate["region_tree"]
    if len(entry["children"]) != 1 or entry["children"][0]["kind"] != "branch":
        return None
    branch = entry["children"][0]
    tokens = {term["token"] for matrix, mapping in zip(dot_regions, mappings, strict=True)
              for region in matrix for term in mapping["region_map"].get(region, ())}

    def has_dot(tree):
        return tree["region_id"] in tokens or any(has_dot(x) for x in tree["children"])

    if sorted(has_dot(body) for body in branch["children"]) != [False, True]:
        return None
    return {side: "matrix-active-cta" if has_dot(body) else "entry-return-cta"
            for side, body in enumerate(branch["children"]) if branch["taken_arm"] in (None, side)}


def diagnose_entry_paths(certificate, scenarios, dot_regions, mappings):
    from ..control.shared_loop_cost import _tree_bounds

    arms = matrix_entry_arms(certificate, dot_regions, mappings)
    if arms is None:
        return None
    result = {}
    for side, label in arms.items():
        chosen = deepcopy(certificate["region_tree"])
        chosen["children"][0]["taken_arm"] = side
        values = {}
        for name, prices in scenarios.items():
            bound, _ = _tree_bounds(chosen, prices)
            values[name] = dict(minimum_delta_ns=bound.low if isfinite(bound.low) else None,
                                maximum_delta_ns=bound.high if isfinite(bound.high) else None)
        result[label] = values
    return result

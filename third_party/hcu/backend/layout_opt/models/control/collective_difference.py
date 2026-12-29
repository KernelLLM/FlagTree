"""Conditional resource differences for TTGIR reductions and pointwise math.

A full logical trace binds both arms. A separate control projection supplies
multiplicities only. A match does not prove a lowering or a common runtime
path after a floating-point reduction, so it has no admission authority.
"""
from collections import defaultdict
import json

from ...analysis.control_pairing import _region_certificate
from ..memory import visit_service
from . import grid_completion, launch_distribution as launch, reduction_service

_EXTRA = {"arith.maxnumf", "arith.minnumf", "math.floor", "math.fma"}
_COMPONENTS = ("valu", "shuffle", "lds", "barrier", "wave_sync")


def _control_view(graph):
    """Keep all effects and control edges. Omit only checked pure dataflow.

    The native control walker refuses operations outside its normal subset.
    The separate ledger and logical access signature still see the full IR,
    including the combiner. Never expose this projection as a normal module.
    """
    nodes = {n["id"]: n for n in graph["nodes"]}
    children = defaultdict(list)
    for b in graph["blocks"]:
        children[b["parent_operation"]].append(b)
    omit, bodies = set(), set()
    for oid, node in nodes.items():
        name = node["operation"]
        if name == "tt.reduce":
            body, = children[oid]
            combine, finish = (nodes[i] for i in body["operations"])
            if (node["region_count"] != 1 or body["region_index"] != 0
                    or len(node["inputs"]) != 1 or len(node["outputs"]) != 1
                    or combine["operation"] not in reduction_service._REDUCE
                    or finish["operation"] != "tt.reduce.return"
                    or any(v["region_count"] or children[v["id"]] for v in (combine, finish))
                    or any(v["memory_effect"] != "none" for v in (node, combine, finish))):
                raise ValueError("unsupported-combiner")
            bodies.add(oid)
            omit.update([oid, *body["operations"]])
        elif name in _EXTRA:
            if node["memory_effect"] != "none" or node["region_count"] or children[oid]:
                raise ValueError("unproved-pointwise-operation")
            omit.add(oid)
    return dict(nodes=[n for i, n in nodes.items() if i not in omit],
                blocks=[dict(b, operations=[i for i in b["operations"] if i not in omit])
                        for b in graph["blocks"] if b["parent_operation"] not in bodies])


def observe(native, module, graph, context, arm, profile, grid, origin, closure=None):
    physical = reduction_service.observe(graph, arm["work"], profile, arm["width"])
    if not physical or not origin:
        raise ValueError("missing-collective-work")
    for row in physical["regions"].values():
        sites = row["sites"]
        if sites["other_local"] or not all(sites["reductions"]):
            raise ValueError("unsupported-collective-site")
    if closure is None:
        closure = json.loads(native.analyze_current_layout_transport_closure(module, context))
    scope = closure["scoped_work"]
    tree, ids, ops, _ = _region_certificate(_control_view(graph), scope["structured_control"],
                                             module.get_entry_func_name(), scope["cfg"])
    if (set(physical["required"]) - arm["work"].keys()
            or (arm["work"].keys() | arm["regions"].keys()) - set(ids)):
        raise ValueError("unbound-collective-demand")
    try:
        groups = launch.observe(graph, dict(operations=ops), context, grid)
    except (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError):
        groups = []
    return dict(tree=tree, physical=physical, launch_groups=groups, ids=ids,
                origin=origin, context_sha256=graph["execution_context_sha256"])


def _total(classes, prices):
    """A missing endpoint stays open unless its region is unreachable."""
    if all(None not in v for v in prices.values()):
        return launch.total(classes, prices)
    # Compute each endpoint independently. Skip only a proven dead arm.
    out = []
    for index in (0, 1):
        bound = {r: [v[index]] * 2 for r, v in prices.items() if v[index] is not None}
        missing = {r: [1., 1.] for r in prices.keys() - bound.keys()}
        if missing and launch.total(classes, missing)[1] != 0:
            out.append(None)
        else:
            out.append(launch.total(classes, bound)[index])
    return out


def compare(before, after, pair, memory, model):
    """Aggregate separate service resources over common executions only."""
    if not pair or not pair.get("proved") or not pair.get("logical_sha256"):
        raise ValueError("missing-logical-trace")
    a, b = (arm["collective"] for arm in (before, after))
    if any(a[k] != b[k] for k in ("origin", "context_sha256", "tree", "ids")):
        raise ValueError("different-collective-control")
    for arm in (before, after):
        if (len(arm["bounds"]) != pair["sites"]
                or {v["region"] for v in arm["bounds"]} != memory.keys()
                or memory.keys() - arm["work"].keys()
                or any("fallback" in q for q in memory.values())):
            raise ValueError("unbound-collective-memory")
    classes, groups = launch.paired(a["tree"], a, b, model["grid_ctas"])
    physical = reduction_service.pair(a["physical"], b["physical"])
    if not physical or not physical["same_width"]:
        raise ValueError("unpaired-collective-profile")
    service, work = defaultdict(dict), defaultdict(dict)
    for r, row in physical["regions"].items():
        for key, v in row["work_delta"].items():
            work[key][r] = [v, v]
        for key in _COMPONENTS:
            service[key][r] = row["service_delta_ns"][key]
        x, y = (visit_service._number(arm["work"][r]["unclassified_scalar_wave_groups"])
                for arm in (before, after))
        service["scalar"][r] = [(x - y) * model["scalar_group_ns"]] * 2
    for r, quote in memory.items():
        service["issue"][r] = quote["issue_ns"]["delta"]
        service["link"][r] = quote["device_link_ns"]["delta"]
    # An inserted converter facing only a terminator cannot add a
    # reduction, ordinary arithmetic or a global memory transaction.
    # Retain the matched demands, keeping conversion work explicitly open.
    excluded = []
    unmatched = False
    for side, arm, own, other in (("reference", before, a, b), ("candidate", after, b, a)):
        for r in physical["unmatched_regions"][side]:
            row = own["physical"]["regions"][r]
            w = arm["work"][r]
            if (r in other["physical"]["required"] or not row["sites"]["conversion_only"]
                    or any(row["work"].values()) or any(w[k] != 0 for k in (
                        "valu_ns_cu", "unclassified_scalar_wave_groups", "global_wave_packets", "global_payload_bytes"))):
                unmatched = True
            else:
                excluded.append(r)
    physical["conversion_only_regions"] = sorted(excluded)
    physical["unpriced_conversion_regions"] = sorted(set(physical["unpriced_conversion_regions"]) | set(excluded))
    totals = {k: _total(classes, v) for k, v in service.items()
              if not unmatched or k in ("issue", "link")}
    quantities = {} if unmatched else {k: launch.total(classes, v) for k, v in work.items()}
    if not totals:
        raise ValueError("no-common-collective-resources")
    return dict(scope="memory-only" if unmatched else "paired-resource-work",
                conversion_service_delta_ns=[None, None] if physical["unpriced_conversion_regions"] else None,
                logical_sha256=pair["logical_sha256"], visit_tree=a["tree"], launch_groups=groups,
                physical=physical, resource_delta_ns=totals, work_delta=quantities,
                direction=grid_completion.direction(totals.values()), whole_kernel_time=False,
                requires_common_visits=True, decision_authority=False)

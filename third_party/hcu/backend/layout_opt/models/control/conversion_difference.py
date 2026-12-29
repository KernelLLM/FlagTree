"""Pair TTGIR layout exchanges on common visits, independently of final allocation.

Only the conversion component of normal projection is modelled here. The
projection already charges the reduction and explicit local traffic. Issue
and dependency are alternative service views, never two additive charges.
"""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import fsum, isfinite
from types import SimpleNamespace

from . import collective_difference, grid_completion, launch_distribution as launch

_ERRORS = (ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError)
_ZERO = (0., 0.)
_FIELDS = ("issue_ns", "dependency_ns")


@lru_cache(maxsize=4)
def _tariffs(payload):
    from ..exchange.transport_estimate import physical_profile
    return physical_profile(SimpleNamespace(layout_analytic_resource_fallback_profile=payload))


def _price(route, packets, profile, width, scratch):
    from ..exchange.transport_estimate import scoped_transport

    kind = route["route"]
    if route["available"] is not True or route["requires_lds"] is not (kind == "lds"):
        raise ValueError("unavailable-conversion-route")
    if kind == "register-only-or-identity":
        if packets:
            raise ValueError("unexpected-register-packets")
        # No lane communication. This says nothing about the cost of
        # register allocation, materializing copies or backend spills.
        return {key: list(_ZERO) for key in _FIELDS}
    if kind == "warp-shuffle":
        if packets or route["wave_geometry"]["physical_waves"] != width:
            raise ValueError("unbound-shuffle-geometry")
    elif kind == "lds":
        if len(packets) != 2 or any(
                p["physical_waves"] != width or p["operation_name"] != "ttg.convert_layout"
                or p["frequency"] != route["frequency"] or p["strategy"] != route["strategy"]
                or p.get("physical_dependency_group", p.get("dependency_group")) != route["operation"]
                for p in packets):
            raise ValueError("unbound-conversion-packets")
        if not 0 < route["scratch_bytes"] <= profile["caps"]["shared_bytes_per_cu"]:
            raise ValueError("invalid-conversion-scratch")
    else:
        raise ValueError("unknown-conversion-route")
    local = dict(conversion_routes=[route], operations=packets)
    bounds = []
    for endpoint in (0, 1):
        params = dict(profile, normal_width=width, normal_lds_endpoint=endpoint)
        rows = scoped_transport(local, params, min(profile["partitions"], width), scratch)
        stage, = rows[route["frequency"]["control_region"]]
        if len(rows) != 1 or stage["operation"] != route["operation"]:
            raise ValueError("unbound-conversion-price")
        term = stage["bounds"][endpoint]
        # The implicit LDS barrier release is inside dependency_ns.
        if (not 0 <= term["issue_ns"] <= term["dependency_ns"] or not isfinite(term["dependency_ns"])
                or term["cta_barriers"] != route.get("cta_barriers", 0)):
            raise ValueError("invalid-conversion-endpoint")
        bounds.append(term)
    return {key: sorted(row[key] for row in bounds) for key in _FIELDS}


def _contract(route, packets, placement):
    # Local operation ordinals can shift between arms. Keep all physical
    # fields, region, types, dependency mode and scratch placement.
    def facts(row):
        return {k: v for k, v in row.items()
                if k not in ("operation", "dependency_group", "physical_dependency_group")}
    value = (facts(route), [facts(p) for p in packets], placement)
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def observe(graph, closure, regions, payload, width):
    """Bind a conversion to its native route. Local gaps keep open endpoints."""
    if not regions:
        return []
    if (closure["schema"] != "bounded-shared-transport-closure" or closure["analysis_clone_only"] is not True
            or graph["num_warps"] != width or type(width) is not int or width <= 0):
        raise ValueError("unbound-conversion-closure")
    profile = _tariffs(payload)
    if graph["wave_size"] != profile["caps"]["wave_size"]:
        raise ValueError("unbound-conversion-wave")
    nodes = {n["id"]: n for n in graph["nodes"] if n["operation"] == "ttg.convert_layout"}
    types = {v["id"]: v["type"] for v in graph["values"]}
    routes, packets = defaultdict(list), defaultdict(list)
    for r in closure["conversion_routes"]:
        routes[r["operation"]].append(r)
    for p in closure["operations"]:
        if p["transport_kind"] == "implicit-layout-conversion":
            packets[p["operation"]].append(p)
    if nodes.keys() != regions.keys() or (routes.keys() | packets.keys()) - regions.keys():
        raise ValueError("unexpected-conversion-site")
    plan = graph["resources"].get("shared_plan", {})
    current = [s for s in plan.get("scenarios", ()) if s["name"] == "current_attributes"
               and plan.get("available") is True and plan.get("passes_executed") == 0]
    allocation = current[0] if len(current) == 1 else None
    rows = []
    for oid, region in sorted(regions.items()):
        row = dict(operation=oid, region=region, route="unknown")
        rows.append(row)
        try:
            route, = routes[oid]
            src, = nodes[oid]["inputs"]
            dst, = nodes[oid]["outputs"]
            if (route["source_type"] != types[src] or route["destination_type"] != types[dst]
                    or route["frequency"]["control_region"] != region):
                raise ValueError("unbound-conversion-type-or-region")
            row["route"] = route["route"]
            size, placement = 0, None
            if row["route"] == "lds":
                size = row["scratch_bytes"] = route["scratch_bytes"]
                row["allocation_bound"] = allocation is not None
                if allocation is not None:
                    req, = [q for q in allocation["scratch_requests"] if q["operation"] == oid]
                    size = allocation["allocated_bytes"]
                    if (req["bytes"] != route["scratch_bytes"] or not req["exclusive_while_operation_executes"]
                            or not 0 <= req["offset"] <= size - req["bytes"]):
                        raise ValueError("mismatched-conversion-scratch")
                    placement = req["offset"]
                # Without an allocator plan the route's own transfer is
                # conditional. It supplies no CTA capacity or reuse proof.
            prices = _price(route, packets[oid], profile, width, size)
            row.update(prices, contract=_contract(route, packets[oid], placement),
                       cta_barriers=route.get("cta_barriers", 0))
        except _ERRORS as exc:
            row.update(issue_ns=[0., None], dependency_ns=[0., None], unavailable=str(exc) or "unbound-route")
    return rows


def _add(values):
    return [None if None in end else fsum(end) for end in zip(*values, strict=True)]


def _region(left, right):
    """Cancel equal physically bound services as a multiset, including duplicates."""
    remaining = defaultdict(list)
    for row in right:
        if row.get("contract") and row.get("allocation_bound", True):
            remaining[row["contract"]].append(row)
    used, matches = set(), []
    for row in left:
        group = remaining.get(row.get("contract"))
        if group and row.get("allocation_bound", True):
            other = group.pop()
            matches.append([row["operation"], other["operation"]])
            used.add(other["operation"])
    common = {x for x, _ in matches}
    delta = {}
    for key in _FIELDS:
        terms = [_ZERO]
        terms.extend(r[key] for r in left if r["operation"] not in common)
        terms.extend([None if x is None else -x for x in reversed(r[key])]
                     for r in right if r["operation"] not in used)
        delta[key] = _add(terms)
    return dict(reference=left, candidate=right, common=matches, delta=delta)


def compare(before, after, result, model):
    """Price only on a previously established, fully paired logical trace."""
    paired = result.get("collective_difference", {})
    completion = result.get("grid_completion", {})
    base = paired if paired.get("scope") else completion.get("relative")
    if not base:
        raise ValueError("no-common-conversion-visits")
    tree = base.get("visit_tree") or completion["visit_tree"]
    groups = base.get("launch_groups") or completion.get("launch_groups", [])
    side = dict(launch_groups=groups)
    classes, _ = launch.paired(tree, side, side, model["grid_ctas"])
    sites = []
    for arm in (before, after):
        if arm.get("conversion_error"):
            raise ValueError(arm["conversion_error"])
        inventory = defaultdict(list)
        for row in arm["conversion_sites"]:
            inventory[row["region"]].append(row)
        sites.append(inventory)
    left, right = sites
    regions = {r: _region(left[r], right[r]) for r in sorted(left.keys() | right.keys())}
    if not regions:
        raise ValueError("empty-conversion-inventory")
    totals = {key: collective_difference._total(classes, {r: v["delta"][key] for r, v in regions.items()})
              for key in _FIELDS}
    gaps = sorted({s["region"] for arm in (before, after) for s in arm["conversion_sites"] if "unavailable" in s})
    quote = dict(scope="per-visit-layout-exchange", regions=regions, unpriced_regions=gaps,
                 exchange_delta_ns=totals, direction=grid_completion.direction(totals.values()),
                 decision_authority=False, whole_kernel_time=False)
    if base["scope"] == "paired-resource-work":
        # Both scenarios retain the entire common tree. The issue view
        # assumes local overlap; the serial view charges the release chain.
        # Do not add issue to dependency or sum issue/link for global traffic.
        joint = {}
        for scenario, key in (("concurrent", "issue_ns"), ("serial", "dependency_ns")):
            demand = {}
            ledger = paired["physical"]["regions"]
            for r in set(ledger) | set(regions) | set(result["memory_service"]):
                costs = [regions[r]["delta"][key] if r in regions else _ZERO]
                if r in ledger:
                    costs.append(ledger[r]["service_delta_ns"][scenario])
                    x, y = (a["work"][r]["unclassified_scalar_wave_groups"] for a in (before, after))
                    costs.append([(x - y) * model["scalar_group_ns"]] * 2)
                if r in result["memory_service"]:
                    costs.append(result["memory_service"][r]["memory_ns"]["delta"])
                demand[r] = _add(costs)
            joint[scenario] = collective_difference._total(classes, demand)
        quote.update(service_delta_ns=joint, service_direction=grid_completion.direction(joint.values()))
    return quote

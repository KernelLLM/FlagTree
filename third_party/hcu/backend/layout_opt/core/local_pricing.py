"""Bind prices to one inspected CTA template at a time. No candidate scoring."""

from collections import Counter
from dataclasses import asdict, dataclass, replace

from .pricing import ServicePrice


@dataclass(frozen=True)
class RegionQuote:
    """Disjoint interval of execution indices, inclusive, within a single CTA.

    A provider can replace an unresolved region only in its entirety. The
    caller derives external inputs and outputs from the original execution DAG.
    """

    first: int
    last: int
    price: ServicePrice


def _validate(nodes, lookups, proofs):
    for i, node in enumerate(nodes):
        if node["index"] != i or node["cta"] != nodes[0]["cta"]:
            raise ValueError("non-contiguous execution instance")
        for field, limit in (("lookups", len(lookups)), ("proofs", len(proofs)), ("dependencies", i)):
            if any(type(k) is not int or not 0 <= k < limit for k in node[field]):
                raise ValueError("invalid instance " + field)
        if "joint_with" in node:
            if (i == 0 or node["joint_with"] != i - 1 or node["lookups"] or node["proofs"]
                    or "joint_with" in nodes[i - 1] or node.get("view")):
                raise ValueError("invalid joint service")
        if node.get("view") and (node["lookups"] or node["proofs"]):
            raise ValueError("view owns a service")


def _bind_template(nodes, raw, refs, catalog, supplement, regions):
    lookups = raw["lookups"]
    _validate(nodes, lookups, raw["proof_failures"])
    # Contract only contiguous instances. Arbitrary non-convex regions can
    # create a cycle when their interior dependency is moved outside.
    quotes = {}
    occupied = set()
    for quote in regions:
        a, z = quote.first, quote.last
        if not (0 <= a <= z < len(nodes)) or any(i in occupied for i in range(a, z + 1)):
            raise ValueError("overlapping or invalid region")
        if "joint_with" in nodes[a] or (z + 1 < len(nodes) and "joint_with" in nodes[z + 1]):
            raise ValueError("region splits joint service")
        if quote.price.evidence in ("unknown", "native") or quote.price.covered_operations or quote.price.dependencies:
            raise ValueError("expected unbound region terms")
        for node in nodes[a:z + 1]:
            if (node["proofs"] or node.get("view") or not node["lookups"]
                    or any(not lookups[k]["missing"] for k in node["lookups"])):
                raise ValueError("region would overwrite known work or bypass a proof")
        occupied.update(range(a, z + 1))
        quotes[a] = quote

    # First allocate one owner per instance. Rewire consumers of both
    # outputs of a fused service to that owner, preserving all incoming edges.
    owners, events = [], []
    while len(owners) < len(nodes):
        i = len(owners)
        quote = quotes.get(i)
        stop = quote.last + 1 if quote else i + 1
        if stop < len(nodes) and nodes[stop].get("joint_with") == i:
            stop += 1
        if "joint_with" in nodes[i]:
            raise ValueError("orphan joint service")
        deps = sorted({owners[d] for node in nodes[i:stop] for d in node["dependencies"] if d < i})
        owners.extend([i] * (stop - i))
        covered = tuple(range(i, stop))
        event = dict(covered_operations=list(covered), dependencies=deps, services=[], unresolved=[], proofs=[])

        def bind(price):
            return asdict(replace(price, covered_operations=covered, dependencies=tuple(deps)))

        if quote:
            event.update(region=bind(quote.price), state="region")
        else:
            for node in nodes[i:stop]:
                event["proofs"].extend(node["proofs"])
                for k in node["lookups"]:
                    term = dict(lookup=k, service=refs[k])
                    if lookups[k]["missing"]:
                        # No guessed prices for unknown geometry or execution.
                        proxy = supplement(catalog, lookups[k]) if supplement and not node["proofs"] else None
                        if proxy is None:
                            event["unresolved"].append(k)
                        else:
                            if (proxy.evidence in ("unknown", "native") or proxy.covered_operations
                                    or proxy.dependencies):
                                raise ValueError("expected unbound local terms")
                            term["fallback"] = bind(proxy)
                    event["services"].append(term)
            if event["proofs"] or event["unresolved"]:
                state = "unresolved"
            elif any("fallback" in term for term in event["services"]):
                state = "supplemented"
            elif event["services"]:
                state = "referenced"
            elif nodes[i].get("view"):
                state = "view"
            else:
                # Native barriers, exchanges, etc. have no scalar price in this
                # inventory. An empty service list is not a zero-cost operation.
                state = "opaque"
            event["state"] = state
        events.append(event)
    return dict(cta=nodes[0]["cta"], events=events)


def bind_instances(raw, refs, catalog, *, supplement=None, region_provider=None):
    """Return template-scoped ownership, never a full-launch count or ns sum."""
    if len(refs) != len(raw["lookups"]):
        raise ValueError("lookup roster mismatch")
    templates = {}
    for node in raw["instances"]:
        templates.setdefault(node["cta"], []).append(node)
    results = []
    for nodes in templates.values():
        regions = region_provider(nodes, raw, catalog) if region_provider else ()
        results.append(_bind_template(nodes, raw, refs, catalog, supplement, regions))
    states = Counter(e["state"] for template in results for e in template["events"])
    used = {k for node in raw["instances"] for k in node["lookups"]}
    unbound = sorted(set(range(len(refs))) - used)
    status = ("walk_incomplete" if not raw["complete"] else
              "proof_blocked" if raw["proof_failures"] else
              "trace_truncated" if raw.get("instances_truncated") else
              "unresolved" if states["unresolved"] or unbound else
              "opaque" if states["opaque"] or not results else "bound")
    return dict(schema="layout-opt-local-bindings-v1", scope="inspected_cta_templates",
                status=status, instances_truncated=raw.get("instances_truncated", False),
                unbound_lookups=unbound, states=dict(states), templates=results)

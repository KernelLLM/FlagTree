"""Opt-in diagnostics for verified projections. Never consumed by admission."""

from collections import Counter
from dataclasses import asdict
import json

from ..core.failures import classify_failure
from ..core.identity import digest
from ..core.pricing import ServiceCatalog


def _lookup_kind(lookup):
    if lookup["table"] != "semantic_services":
        return "service"
    key, = lookup["keys"]
    if key.startswith(("tt.reduce", "ttg.", "tt.atomic", "tt.scan")):
        return "service"
    return "operation"


def describe_pool(inventory, profiles):
    """Reference native lookups by index, including alternative-key groups.

    Complete means that the inventory walk reached its end, not that it found
    every price. A proof failure can also leave part of a completed walk opaque.
    """
    catalogs = {}
    for payload, sha, _ in profiles:
        if digest(payload) != sha:
            raise ValueError("price catalog profile identity mismatch")
        catalogs[sha] = ServiceCatalog(json.loads(payload))
    services, candidates = {}, []
    for row in inventory:
        if [s["profile_sha256"] for s in row["scenarios"]] != list(catalogs):
            raise ValueError("price inventory scenario roster mismatch")
        scenarios = []
        for scenario in row["scenarios"]:
            sha = scenario["profile_sha256"]
            gaps, refs = [], []
            for index, lookup in enumerate(scenario["lookups"]):
                # Native keys are alternatives, not independently missing prices.
                identity = [sha, lookup["table"], lookup["keys"]]
                if lookup["table"] == "semantic_local_pricing":
                    # A local implementation can depend on the exact CTA width
                    # or lowering. Never alias different proofs by signature.
                    identity.append(lookup["witness"]["local_price"])
                sig = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
                ref = digest(sig)
                if ref not in services or lookup["table"] == "launch_argument_pricing":
                    price = catalogs[sha].quote(lookup)
                    services[ref] = dict(profile_sha256=sha, table=lookup["table"], keys=lookup["keys"],
                                         price=asdict(price))
                if (services[ref]["price"]["evidence"] == "unknown") != lookup["missing"]:
                    raise ValueError("inconsistent price lookup")
                refs.append(ref)
                if lookup["missing"]:
                    gaps.append(dict(kind=_lookup_kind(lookup), lookup=index))
            for index, block in enumerate(scenario["proof_failures"]):
                gaps.append(dict(kind=classify_failure(block["reason"]), proof=index))
            incomplete = not scenario["complete"] or bool(scenario["proof_failures"])
            if incomplete and not scenario["proof_failures"]:
                gaps.append(dict(kind="incomplete"))
            status = "partial" if incomplete else "missing" if gaps else "covered"
            record = dict(profile_sha256=sha, status=status, services=refs, gaps=gaps)
            if "instances" in scenario:
                from ..core.local_pricing import bind_instances
                from .semantic_probes import semantic_probe

                record["bindings"] = bind_instances(scenario, refs, catalogs[sha], supplement=semantic_probe)
            scenarios.append(record)
        candidates.append(dict(num_warps=row["num_warps"], trial=row["trial"],
                               input_sha256=row["input_sha256"], scenarios=scenarios))
    counts = Counter(s["status"] for c in candidates for s in c["scenarios"])
    return dict(schema="layout-opt-pricing-v1", services=services, candidates=candidates,
                scenario_counts=dict(counts))


def attach_inventory(report, name, inventory, profiles):
    """Preserve the v1 raw receipt for existing offline planners."""
    report[name + "_price_keys"] = inventory
    report[name + "_pricing"] = describe_pool(inventory, profiles)

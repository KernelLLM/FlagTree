"""Bind a feasible source path to complete signed per-visit prices."""

from fractions import Fraction
from hashlib import sha256
from math import inf, isfinite, nextafter

from ...analysis.active_path import candidate_samples, replay
from ...analysis.source_visits import _hash


SCHEMA = "hcu-active-source-path-v1"
_UNSUPPORTED = (ArithmeticError, IndexError, KeyError, TypeError, ValueError, RecursionError)


def _bounds(visits, scenarios, priced):
    if not scenarios or set(visits) - priced:
        raise ValueError("unbound-active-path-priced-visits")
    lower_bounds = {}
    for name, costs in sorted(scenarios.items()):
        if set(costs) != priced:
            raise ValueError("incomplete-active-path-prices")
        for lo, hi in costs.values():
            if not isfinite(lo) or not isfinite(hi) or lo > hi:
                raise ValueError("invalid-active-path-price")
        exact = sum(Fraction(costs[token][0]) * count for token, count in visits.items())
        bound = float(exact)
        lower_bounds[name] = nextafter(bound, -inf) if bound > exact else bound
    return lower_bounds


def _cta_prices(path, scenarios, priced):
    # The aggregate path counts work across the grid. The source
    # difference intervals bound one logical visit tree. Compare in that
    # domain. Skipped CTAs may tie. Require a common active CTA that
    # improves in every scenario, and reject any adverse CTA, even if
    # its cost would disappear in a grid sum.
    rows = [_bounds(v, scenarios, priced) for v in path["cta_visits"]]
    if any(not isfinite(x) or x < 0 for row in rows for x in row.values()):
        raise ValueError("unproved-cta-nonregression")
    active = [row for row in rows if all(x > 0 for x in row.values())]
    return {k: min((row[k] for row in active), default=0.) for k in scenarios}


def _basis(plan, source, control, binding):
    return _hash([SCHEMA, plan, source, control, {key: binding[key] for key in (
        "program", "context", "reference", "candidate", "scenarios")}])


def _priced(tree):
    rows = [{tree["region_id"]} if tree["kind"] in {"root", "sequence"} else set()]
    rows.extend(_priced(child) for child in tree["children"])
    return set.union(*rows)


def make_active_path_proof(source_contract, certificate, result, scenarios, binding):
    """Price one common feasible path in every already-safe service scenario."""
    plan = source_contract.get("active_path_plan")
    if not plan or not result.get("admitted") or certificate.get("proved") is not True:
        return None
    try:
        comparable = result["scenarios"]
        tree, control = certificate["region_tree"], certificate["control_sha256"]
        source, context = source_contract["source_sha256"], source_contract["context_sha256"]
        if (sorted(scenarios) != binding["scenarios"] or scenarios.keys() != comparable.keys()
                or any(item["negative_unbounded"] or not isfinite(item["minimum_delta_ns"])
                       or item["minimum_delta_ns"] < 0 for item in comparable.values())
                or control != result["control_sha256"] or control != binding["control"]
                or source_contract["source_tree"] != tree or control != _hash([source, context, tree])
                or context != binding["context"] or context != sha256(plan["context"].encode()).hexdigest()):
            return None
        priced = _priced(tree)
        if priced != set(certificate["priced_region_ids"]):
            return None
        for sample in candidate_samples(plan):
            try:
                path = replay(plan, tree, sample)
                bounds = _bounds(path["visits"], scenarios, priced)
            except _UNSUPPORTED:
                continue
            if all(isfinite(delta) and delta > 0 for delta in bounds.values()):
                local = _cta_prices(path, scenarios, priced)
                if any(not isfinite(x) or x <= 0 for x in local.values()):
                    continue
                basis = _basis(plan, source, control, binding)
                return dict(schema=SCHEMA, control_sha256=control, source_sha256=source,
                            scenarios=bounds, per_cta=local, condition=path, scalar_input=sample,
                            control_plan=plan, region_tree=tree, basis_sha256=basis,
                            scenario_prices_sha256=_hash(scenarios))
    except _UNSUPPORTED:
        return None
    return None


def verify_active_path_proof(proof, visit_binding, region_deltas_ns):
    """Replay the independently bound source plan and reprice the same path."""
    try:
        if (proof["schema"] != SCHEMA or proof["control_sha256"] != visit_binding["control"]
                or proof["basis_sha256"] != visit_binding["active_path_basis_sha256"]
                or sorted(region_deltas_ns) != visit_binding["scenarios"]
                or proof["scenario_prices_sha256"] != _hash(region_deltas_ns)):
            return False
        plan, tree, source = proof["control_plan"], proof["region_tree"], proof["source_sha256"]
        control, context = visit_binding["control"], visit_binding["context"]
        if (control != _hash([source, context, tree])
                or context != sha256(plan["context"].encode()).hexdigest()
                or proof["basis_sha256"] != _basis(plan, source, control, visit_binding)
                or type(proof["scalar_input"]) is not int or proof["scalar_input"] not in candidate_samples(plan)):
            return False
        path = replay(plan, tree, proof["scalar_input"])
        prices = _bounds(path["visits"], region_deltas_ns, _priced(tree))
        local = _cta_prices(path, region_deltas_ns, _priced(tree))
        if local != proof["per_cta"] or any(not isfinite(x) or x <= 0 for x in local.values()):
            return False
        return path == proof["condition"] and prices == proof["scenarios"] and all(
            isfinite(delta) and delta > 0 for delta in prices.values())
    except _UNSUPPORTED:
        return False

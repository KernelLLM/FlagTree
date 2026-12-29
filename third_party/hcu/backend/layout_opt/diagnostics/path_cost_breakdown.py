"""Decompose already priced, paired ordinary TTGIR visits for inspection."""

from copy import deepcopy
from math import isfinite

from ..models.control.shared_loop_cost import _tree_bounds


POLICY = "paired-normal-path-cost-v1"
PHASES = ("fixed", "loop_body", "tail", "early_return")


def _region_phases(tree, entry_arms):
    regions = []
    covered = set()

    def visit(node, phase, loops):
        kind, region, children = node["kind"], node["region_id"], node["children"]
        if region in covered:
            raise ValueError("repeated-path-region-id")
        covered.add(region)
        if kind in {"root", "sequence"}:
            last_loop = max((i for i, child in enumerate(children) if child["kind"] == "loop"), default=-1)
            regions.append(dict(region=region, phase=phase, loops=loops,
                                fixed_region_spans_control=(phase == "fixed" and last_loop >= 0)))
            for i, child in enumerate(children):
                # A priced sibling after the last loop can be assigned to
                # the tail. A price from the enclosing block is indivisible.
                trailing = phase == "fixed" and 0 <= last_loop < i
                visit(child, "tail" if trailing else phase, loops)
        elif kind == "loop":
            body, = children
            visit(body, "loop_body", (*loops, region))
        elif kind == "branch":
            for arm, child in enumerate(children):
                early = entry_arms.get(arm) == "entry-return-cta" and node is tree["children"][0]
                visit(child, "early_return" if early else phase, loops)
        else:
            raise ValueError("unknown-path-control-node")

    visit(tree, "fixed", ())
    return regions


def path_cost_breakdown(certificate, scenarios, absolute, *, entry_arms=None):
    """Encode shared control and native costs without recharging any operation."""
    if certificate.get("proved") is not True or not certificate.get("control_sha256") or not scenarios:
        raise ValueError("unbound-path-price")
    tree = certificate["region_tree"]
    entry_arms = entry_arms or {}
    if entry_arms:
        branch, = tree["children"]
        if branch["kind"] != "branch":
            raise ValueError("unbound-entry-branch")
        # A nonmatrix subprogram can still loop or branch. Keep its costs in
        # the common tree unless the direct-entry bypass is structurally clear.
        if any(branch["children"][side]["children"]
               for side, name in entry_arms.items() if name == "entry-return-cta"):
            entry_arms = {}
    regions = _region_phases(tree, entry_arms)
    tokens = tuple(row["region"] for row in regions)
    if set(tokens) != set(certificate["priced_region_ids"]):
        raise ValueError("path-region-inventory-mismatch")
    views = {"whole": tree}
    for side, label in entry_arms.items():
        selected = deepcopy(tree)
        selected["children"][0]["taken_arm"] = side
        views[label] = selected

    def interval(view, prices):
        bounds, _ = _tree_bounds(view, prices)
        return [bounds.low if isfinite(bounds.low) else None, bounds.high if isfinite(bounds.high) else None]

    by_phase = {phase: {row["region"] for row in regions if row["phase"] == phase}
                for phase in PHASES}
    groups = {}
    for label, signed in scenarios.items():
        reference, candidate = absolute[label]
        if (reference.keys() | candidate.keys()) - signed.keys() or signed.keys() != set(tokens):
            raise ValueError("path-price-unbound-region")
        # An absent projected token has no priced operations in this arm.
        # The caller verifies that every nonempty ordinary region has a price.
        rows = tuple((*reference.get(token, (0., 0.)), *candidate.get(token, (0., 0.))) for token in tokens)
        rebuilt = {token: (lo - right_hi, hi - right_lo)
                   for token, (lo, hi, right_lo, right_hi) in zip(tokens, rows, strict=True)}
        if rebuilt != signed:
            raise ValueError("path-decomposition-differs-from-authoritative-price")
        if rows not in groups:
            by_path = {}
            for name, view in views.items():
                totals = dict(reference=interval(view, reference), candidate=interval(view, candidate),
                              reference_minus_candidate=interval(view, rebuilt))
                phases = {}
                for phase, selected in by_phase.items():
                    selected_reference = {key: value for key, value in reference.items() if key in selected}
                    selected_candidate = {key: value for key, value in candidate.items() if key in selected}
                    selected_delta = {key: value for key, value in rebuilt.items() if key in selected}
                    phases[phase] = dict(reference=interval(view, selected_reference),
                                         candidate=interval(view, selected_candidate),
                                         reference_minus_candidate=interval(view, selected_delta))
                by_path[name] = dict(total_ns=totals, phases_ns=phases)
            groups[rows] = dict(scenarios=[], per_invocation_ns=rows, paths=by_path)
        groups[rows]["scenarios"].append(label)
    return dict(available=True, policy=POLICY, control_sha256=certificate["control_sha256"],
                control=tree, regions=regions, column_order=("reference_low", "reference_high",
                                                            "candidate_low", "candidate_high"),
                entry_arms=entry_arms, quote_groups=list(groups.values()))


def shadow_summary(source_report):
    receipts = [entry["path_cost_breakdown"] for entry in source_report["candidates"]
                if "path_cost_breakdown" in entry]
    if not receipts:
        return None
    available = [record for record in receipts if record.get("available")]
    return dict(policy=POLICY, considered=len(source_report["candidates"]), priced=len(available),
                missing=len(source_report["candidates"]) - len(available),
                with_entry_split=sum(bool(record["entry_arms"]) for record in available))

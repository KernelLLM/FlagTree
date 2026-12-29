"""Enumerate and price one matrix operand's shared swizzle at fixed W.

Only an uncovered ordinary reference can be refined. All candidate work
is priced using the actual normal TTGIR and the hardware LDS table.
"""
from dataclasses import dataclass
import json
import math
import re

from ...scheduling.shared_windows import SHARED_WINDOW_VERSION, shared_rates
from ..control.default_source_cost import _normal_service
from ...core.identity import candidate_key, ordinary_event_identity
from ...core.cost import DEFAULT_ADMISSION, valid_cost
from ...policy.dispatch import WaveProposal, secondary_event_keys
from ...policy.width_cost import inventory, physical_profile

POLICY = "enumerated-shared-operand-layout-v1"
_MISSING = (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError, RuntimeError)


def _require(value, reason):
    if not value:
        raise ValueError(reason)


@dataclass(frozen=True)
class SharedOperand:
    module: object
    parent: dict
    binding: dict
    shared: int

    def bind(self, original, metadata):
        actual = ordinary_event_identity(original, metadata.get("tensordesc_meta"))
        _require(original.verify() and actual == self.parent, "changed ordinary parent or descriptor")
        return self.module, self.binding

    def check_backend(self, stages, metadata):
        _require(metadata.get("shared") == self.shared, "shared allocation changed during lowering")
        asm = stages["amdgcn"][1]
        for name in ("sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size"):
            values = re.findall(r"(?m)^\s*\." + name + r":\s*(\d+)\s*$", asm)
            _require(values == ["0"], "unproved spill-free lowering")


def _tag(layout):
    v, p, m, order = (layout[k] for k in ("vec", "per_phase", "max_phase", "order"))
    _require(all(type(x) is int and x > 0 and not x & (x - 1) for x in (v, p, m))
             and order in ([0, 1], [1, 0]), "unsupported shared encoding")
    return f"#ttg.swizzled_shared<{{vec = {v}, perPhase = {p}, maxPhase = {m}, order = {order}}}>"


def _replace(text, old, new):
    # Use the printer's complete named attribute, not a rewrite of any operation.
    # Reject aliasing, transforms, asynchronous copies and unknown descriptor uses.
    _require(text.count(old) == 1 and new not in text and "ttg.async_" not in text,
             "ambiguous or asynchronous shared layout")
    match = re.search(r"(?m)^(#\w+) = " + re.escape(old) + "$", text)
    _require(match, "expected one named encoding")
    alias = re.compile(re.escape(match.group(1)) + r"\b")
    allowed = {"ttg.local_alloc", "ttg.local_load", "ttg.local_store", "ttg.local_dealloc",
               "ttg.memdesc_index", "scf.for", "scf.yield"}
    operations = []
    for line in text.splitlines():
        if not alias.search(line) or line == match.group():
            continue
        op = re.match(r"\s*(?:%[\w$.:]+ = )?([\w.]+)\b", line)
        _require(op and op[1] in allowed and "!ttg.memdesc<" in line, "opaque shared descriptor use")
        if op[1] == "ttg.local_load":
            _require("#ttg.dot_op<" in line, "non-matrix shared read")
        operations.append(op[1])
    _require(operations.count("ttg.local_alloc") == 1 and "ttg.local_load" in operations,
             "unbound shared allocation")
    return text.replace(old, new)


def _facts(native, module, identity):
    facts = json.loads(native.projected_mmac_replica_facts(module, True, True))
    _require(facts["available"] and facts["complete"] and facts["input_unchanged"]
             and facts["input_sha256"] == identity["normal_sha256"]
             and all(d["available"] for d in facts["dots"]), "incomplete matrix supply")
    return facts


# A shared encoding uses two minor axes. Only the active XOR bits affect
# addressing. Keep one representative when high phase bits are unused.
_POWERS = (1, 2, 4, 8, 16)


def _signature(shape, encoding):
    """Swizzle offsets on the row basis, matching swizzledSharedToLinearLayout."""
    col, row = encoding["order"]
    v, p, m = (encoding[k] for k in ("vec", "per_phase", "max_phase"))
    return col, tuple(v * (((1 << bit) // p) % m) % shape[col]
                      for bit in range(shape[row].bit_length() - 1))


def _domain(shape, original):
    if len(shape) != 2 or not all(type(n) is int and 1 < n < 2**31 and not n & (n - 1) for n in shape):
        return
    _tag(original)
    seen = {_signature(shape, original)}
    for col, row in ((0, 1), (1, 0)):
        for v in _POWERS:
            for p in _POWERS:
                for m in _POWERS:
                    if v * m > shape[col] or p * m > shape[row]:
                        continue
                    enc = dict(vec=v, per_phase=p, max_phase=m, order=[col, row])
                    signature = _signature(shape, enc)
                    if signature not in seen:
                        seen.add(signature)
                        yield enc


def _sources(facts):
    # A named layout can occur in multiple loop iterations. Do not
    # independently relabel disagreeing shapes or asynchronous operands.
    sources, blocked = {}, set()
    for dot in facts["dots"]:
        for side, supply in dot["observed_operand_supply"].items():
            enc = supply.get("shared_layout")
            if not enc or enc.get("order") not in ([0, 1], [1, 0]):
                continue
            tag = _tag(enc)
            shape = tuple(dot[side + "_shape"])
            if (supply.get("async_token") or not (supply.get("read") or {}).get("available")
                    or sources.setdefault(tag, (shape, enc))[0] != shape):
                blocked.add(tag)
    return [(tag, *sources[tag]) for tag in sorted(sources.keys() - blocked)]


def _prices(region, rates):
    packets, rounds, issue, ready, prior = 0, 0, [], [], []
    for direction in ("read", "write"):
        ledger = region["lds_" + direction]
        _require(not ledger["unknown_bank_wave_packets"], "missing bank mapping")
        count = banks = 0
        costs, sustained, tails, previous = [], [], [], []
        for entry in ledger["packet_classes"]:
            lane, bank, n = (entry[k] for k in ("lane_bytes", "bank_rounds", "wave_packets"))
            _require(all(type(v) is int and v > 0 for v in (lane, bank, n)), "invalid LDS packet")
            key = direction, lane, bank
            _require(key in rates, f"unpriced shared LDS class {key}")
            row = rates[key]
            rate = row["issue_ns"]
            if "marginal_ns" in row:
                first, marginal = row["completion_ns"], row["marginal_ns"]
                if "prior_issue_ns" in row:
                    _require(valid_cost(row["prior_issue_ns"]), "invalid prior LDS price")
                    previous.append(n * row["prior_issue_ns"])
            else:
                first = marginal = rate
            _require(all(valid_cost(v) for v in (rate, first, marginal)), "invalid LDS price")
            sustained.append(n * marginal)
            tails.append(max(0., first - marginal))
            count += n
            banks += n * bank
            costs.append(n * rate)
        _require(count == ledger["wave_packets"] and banks == ledger["known_bank_rounds"],
                 "incomplete LDS service")
        packets += count
        rounds += banks
        issue.append(math.fsum(costs))
        # One startup per direction and region. Do not charge issue again on
        # top of the measured completion window, which already includes it.
        ready.append(max(issue[-1], math.fsum(sustained) + max(tails, default=0.)))
        prior.append(math.fsum(previous) if len(previous) == len(costs) else None)
    return dict(packets=packets, rounds=rounds, issue_ns=issue, ready_ns=ready, prior_issue_ns=prior)


def _compare(left, right, rates):
    _require(left.keys() == right.keys(), "different control regions")
    # Compare the LDS service alone. Unresolved control multiplicities and all
    # services outside the changed encoding are common to both inputs.
    proof = {}
    for key, lhs in left.items():
        rhs = right[key]
        if lhs == rhs:
            continue
        for field in ("lds_read", "lds_write"):
            _require(lhs[field]["issued_lane_bytes"] == rhs[field]["issued_lane_bytes"],
                     "changed shared payload")
        _require({**lhs, "lds_read": rhs["lds_read"], "lds_write": rhs["lds_write"]} == rhs,
                 "changed non-LDS services")
        old, new = _prices(lhs, rates), _prices(rhs, rates)
        # Preserve the old issue protection even if only the write side
        # was covered. Never combine tariffs from different measurements.
        x, y = old["prior_issue_ns"], new["prior_issue_ns"]
        if None not in (x[1], y[1]):
            _require(y[1] <= x[1], "increased prior shared write issue cost")
        if None not in x + y:
            _require(0 < y[0] < x[0] and max(y) <= max(x)
                     and DEFAULT_ADMISSION.qualifies_speedup(sum(x) / sum(y)), "insufficient prior issue benefit")
        a, b = old["issue_ns"], new["issue_ns"]
        _require(0 < new["packets"] < old["packets"] and 0 < new["rounds"] < old["rounds"]
                 and 0 < b[0] < a[0] and max(b) <= max(a)
                 and DEFAULT_ADMISSION.qualifies_speedup(sum(a) / sum(b)),
                 "insufficient serial benefit or overlapping service regression")
        # Read savings do not establish that extra writes are hidden before
        # the next consumer. Bound each region before ranking and on replay.
        _require(b[1] <= a[1], "increased shared write issue cost")
        u, v = old["ready_ns"], new["ready_ns"]
        _require(v[1] <= u[1], "increased shared write completion cost")
        _require(v[0] < u[0] and max(v) <= max(u) and DEFAULT_ADMISSION.qualifies_speedup(sum(u) / sum(v)),
                 "insufficient shared completion benefit")
        proof[key] = dict(before=old, after=new, serial=sum(a) / sum(b), overlapped=max(a) / max(b),
                          completion_serial=sum(u) / sum(v), completion_overlapped=max(u) / max(v))
    _require(proof, "no change in mapped LDS work")
    return proof


def _profile(module, native, options, grid, caps, shared):
    context = options.layout_execution_context
    service = _normal_service(native, module, context, options.layout_analytic_resource_fallback_profile, grid)
    closure = json.loads(native.analyze_current_layout_transport_closure(module, context))
    inv = inventory(options.num_warps, shared, service, closure, grid, caps)
    requests = service["projected_memory_request_bounds"]["operations"]
    return inv, requests, service["physical_wave_work"]["per_control_region_invocation"]


def _prove(base, new, old_facts, new_facts, options, grid, native, measure, reference):
    pressure = old_facts["encoded_register_pressure"]
    _require(pressure["available"] and not pressure["unknown_values"]
             and pressure == new_facts["encoded_register_pressure"], "different allocation or live ranges")
    for left, right in zip(old_facts["dots"], new_facts["dots"], strict=True):
        _require({**left, "observed_operand_supply": right["observed_operand_supply"]} == right,
                 "different matrix program")
    caps = physical_profile(options)
    size = measure(new)
    _require(size == reference["shared"] and size > 0 and caps["target"] == "gfx936",
             "unmatched allocation or device")
    a, x, before = _profile(base, native, options, grid, caps, size)
    b, y, after = _profile(new, native, options, grid, caps, size)
    _require(all(reference[k] == v for k, v in a.items()) and x == y
             and {**a, "regions": b["regions"], "totals": b["totals"]} == b,
             "changed inventory, global request or occupancy")
    return _compare(before, after, shared_rates(caps))


def _regions(module, native, options, grid):
    service = _normal_service(native, module, options.layout_execution_context,
                              options.layout_analytic_resource_fallback_profile, grid)
    return service["physical_wave_work"]["per_control_region_invocation"]


def _price_key(prices, old, new):
    # Compare the mean of the two bounds within a region. A cold path
    # cannot hide a regression on a hot path of unknown multiplicity.
    def cost(work, field):
        r, w = work.get(field, work["issue_ns"])
        return (r + w + max(r, w)) / 2

    relative = max(cost(p["after"], field) / cost(p["before"], field)
                   for p in prices.values() for field in ("issue_ns", "ready_ns"))
    return relative, old, new


def _shortlist(base, facts, options, grid, native, path, parse, limit, audit):
    """Rank one-attribute deltas without lowering or consulting device timings."""
    _require(type(limit) is int and limit > 0, "missing shared search budget")
    original, clean = str(base), base.str_nodebug()
    rates = shared_rates(physical_profile(options))
    before = _regions(base, native, options, grid)
    ranked = []
    rejected = {}
    audit.update(budget=limit, generated=0, rejected=rejected)
    for old, shape, encoding in _sources(facts):
        try:
            # Check binding once even when all alternative tags would fail.
            _replace(clean, old, "#checked_shared_reference")
        except _MISSING as error:
            rejected[str(error)] = rejected.get(str(error), 0) + 1
            continue
        for enc in _domain(shape, encoding):
            audit["generated"] += 1
            new = _tag(enc)
            try:
                path.write_text(_replace(original, old, new))
                target = parse(path)
                _require(target.verify() and target.str_nodebug() == _replace(clean, old, new),
                         "ordinary suffix differs beyond one attribute")
                prices = _compare(before, _regions(target, native, options, grid), rates)
                ranked.append((_price_key(prices, old, new), prices))
            except _MISSING as error:
                reason = str(error) if isinstance(error, ValueError) else type(error).__name__
                rejected[reason] = rejected.get(reason, 0) + 1
    ranked.sort(key=lambda pair: pair[0])
    entries = [dict(old=old, new=new, relative_price=ratio, regions=proof, status="pending")
               for (ratio, old, new), proof in ranked[:limit]]
    audit.update(qualified=len(ranked), shortlist=entries)
    return entries


def proposals(report, options, grid, native, load, describe, measure, path, parse, review):
    """Yield the frozen top X in price order until the caller accepts one."""
    ref = (report.get("width_cost") or {}).get("reference") or {}
    risk = report.get("wave_risk") or {}
    if (not ref.get("program") or options.arch != "gfx936" or options.num_ctas != 1 or options.warp_size != 64
            or options.layout_analytic_mmac_operand_placement or options.layout_analytic_replicated_reads
            or risk.get("policy") != "reserve-service" or risk.get("errors") or risk.get("removed")
            or report.get("backend_attempts") or report.get("wave_secondary")
            or report["unified_cost"]["admitted"] or secondary_event_keys(report)):
        return
    audit = report["shared_operand"] = dict(policy=POLICY, admitted=False, price_model=SHARED_WINDOW_VERSION)
    try:
        seed = report["unified_baseline"]
        key = candidate_key(seed)
        _require(key == (options.num_warps, 0) and tuple(report["unified_cost"]["reference"]) == key,
                 "wrong ordinary reference")

        def checked(row):
            module, abi = load(row)
            binding = ordinary_event_identity(module, abi)
            _require(binding == describe(row), "unbound ordinary suffix")
            return module, abi, binding

        base, abi, parent = checked(seed)
        _require(all(ref[k] == v for k, v in parent.items()), "width inventory differs from ordinary parent")
        facts = _facts(native, base, parent)

        from ...generator.settings import TTGIR_PASS, effective_wave_budget
        _, limit = effective_wave_budget(TTGIR_PASS, wave_budget=options.layout_wave_budget)
        audit.update(parent=parent, shared_bytes=ref["shared"])
        entries = _shortlist(base, facts, options, grid, native, path, parse, limit, audit)
        _require(entries, "no qualifying shared encoding")
        for rank, entry in enumerate(entries, 1):
            try:
                old, new = entry["old"], entry["new"]
                path.write_text(_replace(str(base), old, new))
                target = parse(path)
                _require(target.verify() and target.str_nodebug() == _replace(base.str_nodebug(), old, new),
                         "changed shared proposal")
                binding = ordinary_event_identity(target, abi)
                other = _facts(native, target, binding)
                prices = _prove(base, target, facts, other, options, grid, native, measure, ref)
                _require(prices == entry["regions"], "inconsistent shared prices")
                _require(ordinary_event_identity(target, abi) == binding
                         and ordinary_event_identity(base, abi) == parent, "pricing mutated frozen inputs")
                choice = dict(num_warps=key[0], trial=key[1], source=POLICY, admitted=True, comparable=True,
                              materialized_input_sha256=seed["materialized_input_sha256"],
                              baseline_normal_sha256=parent["normal_sha256"])
                kept, entry["risk"] = review(choice)
                _require(kept == [choice] and not entry["risk"]["errors"], "risk review declined")
            except _MISSING as error:
                entry.update(status="rejected", reason=str(error))
                continue
            entry["status"] = "admitted"
            audit.update(admitted=True, rank=rank, old=old, new=new, binding=binding,
                         regions=prices, risk=entry["risk"])
            post = SharedOperand(target, parent, binding, ref["shared"])
            yield WaveProposal(key, POLICY, cost=choice, normal_sha=parent["normal_sha256"], post_layout=post)
            # The caller only resumes this generator on backend rejection.
            entry["status"] = "backend-rejected"
            for field in ("binding", "old", "new", "rank", "regions", "risk"):
                audit.pop(field)
            audit["admitted"] = False
        audit["reason"] = "shared candidates exhausted"
    except _MISSING as error:
        audit["reason"] = str(error)

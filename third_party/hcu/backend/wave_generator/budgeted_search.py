"""Freeze per-W price-ranked DP finalists without consulting device timings."""

from collections import defaultdict, deque
from contextlib import nullcontext
from decimal import Decimal
from functools import partial
from hashlib import sha256
import json
import os
import subprocess
from time import monotonic
from unittest.mock import patch


def read(path):
    return json.loads(path.read_bytes(), parse_float=Decimal)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".next")
    temp.write_text(json.dumps(data, default=str, indent=2) + "\n")
    temp.replace(path)


def probe_graph(probe, source, env):
    from wave_policy import generation_timeout

    result = subprocess.run([probe, source, "--port-domains"], env=env,
                            capture_output=True, timeout=generation_timeout(180))
    if result.returncode:
        raise ValueError(f"Native probe failed for {source}: {result.stderr.decode(errors='replace')}")
    return decode_port_graph(result.stdout)


def decode_port_graph(data):
    return json.loads(data, parse_float=Decimal), sha256(data).hexdigest()


def choose_domains(mixed, native, frozen, k, diverse=False, reserve_order=False):
    domains, ordinary, costs, _ = mixed.layout_domains(native, frozen, True, True)
    if diverse:
        from price_diversity import spread_labels

    from wave_policy import register_reduction_pool_enabled
    axes = {}
    if diverse and k == 4 and register_reduction_pool_enabled():
        from register_reduction import preserve_seed, reduction_axes
        axes = reduction_axes(native)
    audit = {}
    for node, labels in domains.items():
        baseline = ordinary[node]
        ranked = sorted(costs[node], key=lambda label: (costs[node][label], label != baseline, label))
        seeds = spread_labels(ranked, baseline, k, reserve_order) if diverse else ranked[:k]
        if node in axes:
            seeds = preserve_seed(native["ops"][node], axes[node], ranked, seeds, costs[node])
        audit[node] = dict(t0=baseline, top=seeds, prices={label: costs[node][label] for label in ranked},
                           physical_labels=len(labels))

    # A layout can reach a requesting use or its producer if their typed ports
    # then agree. This has no target-specific hints and never invents a label.
    neighbors = defaultdict(set)
    for group in native["groups"]:
        producer = group["producer"]
        if len(domains.get(producer, ())) < 2:
            continue
        supplied = defaultdict(list)
        for src in domains[producer]:
            supplied[group["result"][src]].append(src)
        for use in group["uses"]:
            consumer = use["op"]
            if consumer == producer or len(domains[consumer]) < 2:
                continue
            for dst in domains[consumer]:
                for src in supplied.get(use["port"][dst], ()):
                    neighbors[producer, src].add((consumer, dst))
                    neighbors[consumer, dst].add((producer, src))
    reached = {node: {row["t0"], *row["top"]} for node, row in audit.items()}
    pending = deque((node, label) for node, labels in reached.items() for label in sorted(labels))
    while pending:
        pair = pending.popleft()
        for node, label in sorted(neighbors[pair]):
            if label not in reached[node]:
                reached[node].add(label)
                pending.append((node, label))

    keep = {}
    for node, row in audit.items():
        row["kept"] = list(dict.fromkeys([row["t0"], *row["top"], *sorted(reached[node])]))
        if native["ops"][node]["legal"]:
            keep[node] = row["kept"]
    return keep, audit


def ranked_solutions(model, memo, wanted, seconds, *, seeds=None, audit=None, additional=None,
                     eliminate_leaves=False, max_states=None):
    nodes = tuple(node for node, labels in model.domains.items() if len(labels) > 1)
    signature_labels = None
    coherent = []
    folded = None
    if seeds is not None:
        from producer_coherent import FoldOnlyVariations, coordinated_assignments

        equivalence = FoldOnlyVariations(model)
        signature_labels = equivalence.profiles
        if eliminate_leaves:
            from folded_search import eliminate

            folded = eliminate(model, memo.TableFactor, equivalence.foldable)
            if audit is not None:
                audit["exactly_eliminated_structural_leaves"] = len(folded.elimination)
        coherent = list(coordinated_assignments(model, seeds, variations=equivalence))
        if additional is not None:
            for assignment in coherent:
                additional.append(dict(assignment=assignment, score=model.score(assignment), exact=False,
                                       lower_bound=None, stats={}, producer_coherent_seed=True,
                                       family="producer-propagated"))
        if audit is not None:
            signatures = {equivalence.signature(item) for item in coherent}
            signatures.discard(equivalence.signature(model.ordinary))
            audit["producer_coherent_assignments"] = len(coherent)
            audit["producer_coherent_nonbaseline_classes"] = len(signatures)
    # Single-node moves give feasible incumbents at cold start when conversions
    # allow them. The exact solver still decides their rank.
    warm = [*coherent, *(model.ordinary | {node: label} for node in nodes for label in model.domains[node]
                         if label != model.ordinary[node])]
    domains, factors, ordinary = model.domains, model.factors, model.ordinary
    if folded is not None and folded.elimination:
        domains, factors = folded.domains, folded.factors
        ordinary = folded.restrict(ordinary)
        warm = [folded.restrict(assignment) for assignment in warm]
    for result in memo.solve_ranked(domains, factors, ordinary, wanted, constraints=model.constraints,
                                    warm_starts=warm, signature_labels=signature_labels,
                                    max_states=max_states, time_limit=seconds):
        assignment = result["assignment"]
        if assignment is not None and folded is not None and folded.elimination:
            assignment = result["assignment"] = folded.restore(assignment)
            if model.score(assignment) != result["score"]:
                raise ArithmeticError("Eliminated structural layout does not reproduce the DP score")
        if seeds is not None:
            result["producer_coherent_seed"] = assignment in coherent if assignment is not None else False
        yield result
        if assignment is None:
            break


def target_audit(target, probe, env, catalogue, audit, model, verify):
    after, target_graph_sha = probe_graph(probe, target, env)
    changes, assignment = [], model.ordinary.copy()
    for left, right in zip(verify.operations(catalogue), verify.operations(after), strict=True):
        old, new = catalogue["ops"][left], after["ops"][right]
        if any(old[k] != new[k] for k in ("op", "location", "block")):
            raise ValueError(f"Target operation identity differs at {left}/{right}")
        before, actual = old["original"], new["original"]
        if before == actual:
            continue
        choices = audit[left]
        rank = next((i for i, label in enumerate(choices["prices"], 1) if label == actual), None)
        in_domain = actual in model.domains[left]
        assignment[left] = actual
        changes.append(dict(node=left, op=old["op"], before=before, target=actual,
                            price=choices["prices"].get(actual), price_rank=rank,
                            top_k=actual in choices["top"], in_domain=in_domain))
    result = dict(graph_sha256=target_graph_sha, sha256=digest(target), changed=changes,
                  in_domain=all(row["in_domain"] for row in changes), normalized_assignment_matches=False)
    if result["in_domain"]:
        expected = verify.original(model.native) | model.plan(assignment)
        result["normalized_assignment_matches"] = (
            verify.port_rows(model.native, expected) == verify.port_rows(after, verify.original(after)))
        if result["normalized_assignment_matches"]:
            try:
                result["score"] = model.describe(assignment)["score"]
            except ValueError as error:
                result["score_problem"] = str(error)
    return result, assignment


def verify_order_port(original_checker, node, item, ports, *, result):
    ordinary = item["original"]
    old_type = ports[ordinary]
    if not item["op"].startswith(("arith.", "math.")) or "#ttg.slice<" not in old_type:
        return original_checker(node, item, ports, result=result)
    if (old_type.count(ordinary) != 1 or old_type.count("#ttg.slice<") != 1 or not any(
            f"#ttg.slice<{{dim = {axis}, parent = {ordinary}" in old_type for axis in (0, 1))):
        raise ValueError(f"Expected one native slice of the editable rank-two parent at {node}")
    if any(observed != old_type.replace(ordinary, label, 1) for label, observed in ports.items()):
        raise ValueError(f"Rank-two elementwise slice changes its shape, type or axis at {node}")


def freeze_width(args, width, seed, mixed, memo, prior, verify, *, tag="live", target=None,
                 extra_constraints=None):
    w = width["warps"]
    directory = args.output / "static" / tag / f"w{w}"
    directory.mkdir(parents=True)
    source = args.data / width["early_path"]
    if digest(source) != width["early_sha256"] or seed["early_sha256"] != width["early_sha256"]:
        raise ValueError(f"Frozen t0 changed for W{w}")
    normal_env = os.environ | {"LAYOUT_MIXED_RANK_TWO_CAP": "7"}
    session_context = nullcontext()
    if getattr(args, "reuse_native_port_inventory", False):
        from persistent_port_probe import port_session

        session_context = port_session(args.probe, source, directory, args.complete_prices)
    with session_context as session:
        data = session.catalogue() if session is not None else None
        if data is None:
            session = None
            full_env = os.environ | {"LAYOUT_MIXED_RANK_TWO_CAP": "0", "LAYOUT_BUDGET_CATALOGUE": "1"}
            catalogue, full_sha = probe_graph(args.probe, source, full_env)
        else:
            catalogue, full_sha = decode_port_graph(data)
        pricing = None
        reserve_order = getattr(args, "component_order", False)
        effective = {}
        if args.complete_prices:
            from pricing_completion import (apply_effective_unary, complete_conversions, complete_execution,
                                            complete_unary, newly_editable_rank_two_prices, normalize_native,
                                            wave_equivalent_memory_prices)

            archive = read(args.data / width["prices"]) if width.get("prices") else None
            catalogue = normalize_native(catalogue)
            scales = {}
            packet_bindings = {}
            if reserve_order:
                effective, scales = newly_editable_rank_two_prices(catalogue, archive)
            if args.wave_equivalent_memory:
                effective, packet_bindings = wave_equivalent_memory_prices(catalogue, archive, effective)
            if effective:
                catalogue = apply_effective_unary(catalogue, effective)
            frozen, unary = complete_unary(catalogue, archive, rank_two_order=reserve_order)
            pricing = {"unary": unary}
            if reserve_order:
                pricing["rank_two_ordinary_price_bindings"] = scales
            if args.wave_equivalent_memory:
                pricing["wave_equivalent_memory_price_bindings"] = packet_bindings
        else:
            frozen = read(args.data / width["prices"])
        diverse = getattr(args, "diverse", False)
        keep, audit = choose_domains(mixed, catalogue, frozen, args.k, diverse, reserve_order)
        domains_path = directory / "domains.json"
        write(domains_path, keep)
        write(directory / "prices.json", audit)
        env = os.environ | {"LAYOUT_MIXED_RANK_TWO_CAP": "0", "LAYOUT_BUDGET_DOMAINS": str(domains_path)}
        if pricing is not None:
            env["LAYOUT_BUDGET_DOT_FACTS"] = "1"
        if session is None:
            graph, graph_sha = probe_graph(args.probe, source, env)
        else:
            graph, graph_sha = decode_port_graph(session.graph())
    if pricing is not None:
        graph = apply_effective_unary(normalize_native(graph), effective)
    for node, labels in keep.items():
        if set(graph["ops"][node]["legal"]) != set(labels):
            raise ValueError(f"Narrowed native domain differs at {node}")
    if mixed.normalize_ports(graph) != mixed.normalize_ports(frozen):
        raise ValueError("Baseline layout changed while narrowing the search")
    # Rank-one prices remain frozen; only their list of admitted choices changes.
    for node, entry in graph["ops"].items():
        if entry["legal"] and entry["status"] != mixed.RANK_TWO:
            frozen["ops"][node]["legal"] = entry["legal"]
    if pricing is not None:
        execution, pricing["execution"] = complete_execution(graph, source, width.get("execution"))
        graph, pricing["conversions"] = complete_conversions(graph, archive, prior.conversion_price)
    else:
        execution = width["execution"]
    checker = (patch.object(mixed, "verify_rank_two_port",
                            partial(verify_order_port, mixed.verify_rank_two_port))
               if reserve_order else nullcontext())
    with checker:
        model = mixed.build(graph, frozen, execution, prior.conversion_price)
    if extra_constraints is not None:
        model.constraints = (*model.constraints, *extra_constraints(model))
    if pricing is not None:
        pricing["blocking"] = model.blocking
        write(directory / "PRICE-RECEIPT.json", pricing)
    if model.blocking:
        raise ValueError(f"W{w} has {len(model.blocking)} blocking score terms")
    summary = dict(warps=w, catalogue_sha256=full_sha, graph_sha256=graph_sha,
                   raw_choices=sum(r["physical_labels"] for r in audit.values()),
                   seed_choices=sum(len({r["t0"], *r["top"]}) for r in audit.values()),
                   dp_choices=sum(map(len, model.domains.values())),
                   ordinary_score=model.score(model.ordinary), finalists=[], ranks_exact=True)
    if pricing is not None:
        summary["pricing_receipt"] = str((directory / "PRICE-RECEIPT.json").relative_to(args.output))
    assignment = None
    if target:
        summary["target"], assignment = target_audit(target, args.probe, normal_env, catalogue, audit, model, verify)
    write(directory / "PROGRESS.json", summary)
    finalists = [seed | dict(depth=1)]
    ranked = []
    seeds = {node: row["top"] for node, row in audit.items()} if args.producer_coherent else None
    expansion = getattr(args, "rank2_expansion", 1)
    expanded = False
    if diverse and expansion > 1:
        from price_diversity import blocked

        expanded = any(len(layout[0]) > 1 for labels in model.domains.values() if len(labels) > 1
                       for label in labels if (layout := blocked(label)) is not None)
    raw_budget = args.x * expansion if expanded else args.x
    additional = [] if expanded else None
    rank_budget = min(args.x, 5) if diverse else args.x
    state_budget = getattr(args, "rank_state_budget", None)
    for rank, result in enumerate(ranked_solutions(model, memo, rank_budget, args.solve_seconds,
                                                  seeds=seeds, audit=summary, additional=additional,
                                                  eliminate_leaves=args.eliminate_leaves, max_states=state_budget), 1):
        if rank == 1:
            summary["rank_search"] = result["stats"] | {
                "time_budget_seconds": args.solve_seconds, "state_budget": state_budget}
        summary["ranks_exact"] &= result["exact"]
        print("W", w, "rank", rank, "score", result["score"], "exact", result["exact"], flush=True)
        stats = result["stats"] if rank == 1 else {"shared_with_rank": 1, "elapsed_seconds": 0.}
        item = dict(rank=rank, score=result["score"], lower_bound=result["lower_bound"],
                    exact=result["exact"], stats=stats, assignment=result["assignment"],
                    producer_coherent_seed=result.get("producer_coherent_seed", False))
        ranked.append(item)
        if result["assignment"] is None:
            break
    write(directory / "ranks.json", ranked)
    valid = sorted((item for item in ranked if item["assignment"] is not None), key=lambda r: (r["score"], r["rank"]))
    if assignment is not None:
        summary["target"]["ranks"] = [i for i, row in enumerate(valid, 1) if row["assignment"] == assignment]
    if diverse:
        from price_diversity import candidate_portfolio

        valid = candidate_portfolio(model, valid, raw_budget * 2, additional or (), reserve_order,
                                    paired_memory_tiles=args.k == 4 and args.x == 4)
        summary["raw_budget"] = raw_budget
        summary["additional_propagated_proposals"] = len(additional or ())
        summary["diversity_shortlist"] = len(valid)
    def readback(probe, path, **_):
        return probe_graph(probe, path, normal_env)[0]

    for position, solution in enumerate(valid, 1):
        if len(finalists) > raw_budget:
            break
        try:
            with patch.dict(os.environ, env), patch.object(mixed, "native_readback", readback):
                written = mixed.materialize(args.output, f"static/{tag}/w{w}/p{position}", source, model,
                                            solution, args.probe, model.native, verify)
        except (ValueError, RuntimeError, KeyError, OSError, subprocess.SubprocessError, ArithmeticError) as error:
            if not args.keep_going:
                raise
            summary.setdefault("writeback_failures", []).append({"rank": position, "reason": str(error)})
            continue
        if written["early_sha256"] in {row["early_sha256"] for row in finalists}:
            continue
        family = solution.get("family", "price-ranked")
        candidate = seed | {"early_path": written["early_path"], "early_sha256": written["early_sha256"],
                               "plan_path": written["plan_path"], "proposal_role": "price-topk",
                               "candidate_id": f"{tag}-w{w}-p{position}",
                               "depth": len(finalists) + 1, "early_dp_rank": position,
                               "early_dp_score": str(solution["score"]), "early_dp_exact": solution["exact"]}
        if diverse:
            candidate["proposal_family"] = family
        finalists.append(candidate)
        summary["finalists"].append(dict(rank=position, sha256=written["early_sha256"], score=solution["score"],
                                         producer_coherent_seed=solution.get("producer_coherent_seed", False)))
        if diverse:
            summary["finalists"][-1]["family"] = family
        if getattr(args, "online_checkpoint", False):
            # Only publish candidates whose writeback and readback completed.
            write(directory / "CHECKPOINT.json", dict(finalists=finalists, summary=summary))
    summary["seconds"] = monotonic() - args.started
    write(directory / "FINAL.json", summary)
    return finalists, summary

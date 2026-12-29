"""Freeze per-W price-ranked DP finalists without consulting device timings."""

from collections import defaultdict, deque
from contextlib import nullcontext
from decimal import Decimal, Inexact, localcontext
from functools import partial
from hashlib import sha256
from itertools import chain
from math import prod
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
    from .settings import generation_timeout

    result = subprocess.run([probe, source, "--port-domains"], env=env,
                            capture_output=True, timeout=generation_timeout(180))
    if result.returncode:
        raise ValueError(f"Native probe failed for {source}: {result.stderr.decode(errors='replace')}")
    return decode_port_graph(result.stdout)


def decode_port_graph(data):
    return json.loads(data, parse_float=Decimal), sha256(data).hexdigest()


def propagate_structural_demands(native, audit, reached):
    """Project priced T0/Top-K requests along certified two-axis edges.

    Only structural operations relay demands. A second priced endpoint
    supplies its own seeds, so a remote request cannot bypass its K budget.
    Keep competing demands as alternatives, never as equality constraints.
    """
    ops = native["ops"]
    links = defaultdict(set)
    for group in native["groups"]:
        src = group["producer"]
        for use in group["uses"]:
            if not use.get("demand_edge"):
                continue
            dst = use["op"]
            if ops[dst]["status"] == "structural":
                links[src].add(dst)
            if ops[src]["status"] == "structural":
                links[dst].add(src)

    # Track demand separately from legacy reachability. An unpriced T0 is
    # still legal locally but cannot authorize new labels on other nodes.
    pending = deque()
    visited = set()
    for node in sorted(links):
        item, row = ops[node], audit[node]
        if item["status"] != "priced-rank-two":
            continue
        for label in dict.fromkeys([row["t0"], *row["top"]]):
            facts = item.get("unary_facts", {}).get(label, {})
            if label in row["prices"] and not facts.get("layout_delta_only"):
                pending.append((node, label, node, 0))

    neighbors = {node: sorted(peers) for node, peers in links.items()}
    while pending:
        node, label, root, depth = pending.popleft()
        for peer in neighbors.get(node, ()):
            if (peer, label) in visited:
                continue
            if label not in ops[peer]["legal"]:
                audit[peer].setdefault("structural_demands", {})[label] = dict(
                    origin=root, via=node, hops=depth + 1)
            visited.add((peer, label))
            reached[peer].add(label)
            pending.append((peer, label, root, depth + 1))


def choose_domains(mixed, native, frozen, k, diverse=False, reserve_order=False):
    domains, ordinary, costs, _ = mixed.layout_domains(native, frozen, True, True)
    if diverse:
        from .price_diversity import spread_labels

    from .settings import register_reduction_pool_enabled
    axes = {}
    if diverse and k >= 2 and register_reduction_pool_enabled():
        from .register_reduction import preserve_seed, reduction_axes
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
    links = defaultdict(list)
    for group in native["groups"]:
        producer = group["producer"]
        if len(domains.get(producer, ())) < 2:
            continue
        result = group["result"]
        supplied = defaultdict(list)
        for src in domains[producer]:
            supplied[result[src]].append(src)
        for use in group["uses"]:
            consumer = use["op"]
            if consumer == producer or len(domains[consumer]) < 2:
                continue
            operand = use["port"]
            requested = defaultdict(list)
            for dst in domains[consumer]:
                port = operand[dst]
                if port in supplied:
                    requested[port].append(dst)
            if requested:
                links[producer].append((result, consumer, requested))
                links[consumer].append((operand, producer, supplied))

    reached = {node: {row["t0"], *row["top"]} for node, row in audit.items()}
    pending = deque((node, label) for node, labels in reached.items() for label in sorted(labels))
    expanded = set()
    while pending:
        node, label = pending.popleft()
        for projection, peer, buckets in links[node]:
            port = projection[label]
            choices = buckets.get(port)
            if not choices:
                continue
            # All labels on this side with the same port reach the same bucket.
            key = id(buckets), port
            if key in expanded:
                continue
            expanded.add(key)
            for choice in choices:
                if choice not in reached[peer]:
                    reached[peer].add(choice)
                    pending.append((peer, choice))

    propagate_structural_demands(native, audit, reached)
    keep = {}
    for node, row in audit.items():
        row["kept"] = list(dict.fromkeys([row["t0"], *row["top"], *sorted(reached[node])]))
        if native["ops"][node]["legal"]:
            keep[node] = row["kept"]
    return keep, audit


# Small models are cheaper to score directly than to set up and apply deltas.
SPARSE_WARM_MIN_TERMS = 512
# Candidate multiplicity predicts difficult searches better than node count.
# The exact solver's table budget separately checks whether elimination fits.
LOCAL_RANK_MIN_COMBINATIONS = 1 << 48


def _solve_component(domains, factors, ordinary, wanted, *, constraints, signature_labels, audit):
    from .local_rank_search import try_solve_ranked
    from .memo_search import _sum, solve_ranked
    from .ranked_conversion_factorization import factorize_shared_conversions

    options = dict(constraints=constraints, signature_labels=signature_labels, include_ordinary=True)
    rows = try_solve_ranked(domains, factors, ordinary, wanted, audit=audit, **options)
    if rows is not None:
        return rows

    split = factorize_shared_conversions(domains, factors, max_added_variables=512)
    if split.split_factors:
        split_audit = {}
        rows = try_solve_ranked(split.domains, split.factors, split.extend(ordinary), wanted,
                                audit=split_audit, total_rows=524_288, rank_entries_limit=1_048_576, **options)
        audit["factorized_conversions"] = dict(split_factors=split.split_factors,
                                               auxiliary_variables=len(split.auxiliary_variables),
                                               added_rows=split.added_rows, **split_audit)
        if rows is not None:
            for row in rows:
                if row["assignment"] is not None:
                    point = split.project(row["assignment"])
                    if _sum(term.lower(point) for term in factors) != row["score"]:
                        raise ArithmeticError("Factored conversion does not reproduce the original rank")
                    row["assignment"] = point
            return rows

    from .ranked_conversion_bounds import tighten_shared_conversions

    bounded_factors = tighten_shared_conversions(domains, factors, stats=audit)
    edits = ((node, label) for node, labels in domains.items() for label in labels if label != ordinary[node])
    rows = solve_ranked(domains, bounded_factors, ordinary, wanted,
                        warm_starts=(ordinary,), single_node_warm=edits, **options)
    audit["component_dfs"] = rows[0]["stats"]
    return rows


def ranked_solutions(model, memo, wanted, seconds, *, seeds=None, audit=None, additional=None,
                     eliminate_leaves=False, max_states=None):
    from .producer_coherent import FoldOnlyVariations, coordinated_assignments

    unlimited = seconds is None and max_states is None
    sparse_warm = seeds is not None and seconds is None and len(model.terms) >= SPARSE_WARM_MIN_TERMS
    signature_labels = None
    coherent = []
    folded = None
    domains, factors, ordinary = model.domains, model.factors, model.ordinary
    if seeds is not None:
        equivalence = FoldOnlyVariations(model)
        signature_labels = equivalence.profiles
        if eliminate_leaves:
            from .folded_search import eliminate

            folded = eliminate(model, memo.TableFactor, equivalence.foldable)
            domains, factors = folded.domains, folded.factors
            ordinary = folded.restrict(ordinary)
            if audit is not None:
                audit["exactly_eliminated_structural_leaves"] = len(folded.elimination)

    ranked = None
    if (unlimited and folded is not None and additional is None
            and prod(map(len, domains.values())) >= LOCAL_RANK_MIN_COMBINATIONS):
        from .local_rank_search import try_solve_ranked

        ranked = try_solve_ranked(domains, factors, ordinary, wanted, constraints=model.constraints,
                                  signature_labels=signature_labels, audit=audit)
        if ranked is None:
            from .component_rank_search import try_solve_ranked as try_component_ranks

            ranked = try_component_ranks(domains, factors, ordinary, wanted, solve_component=_solve_component,
                                         constraints=model.constraints, signature_labels=signature_labels,
                                         audit=audit, min_other_variables=32)
    if ranked is None:
        if seeds is not None:
            warm_start = monotonic()
            coherent = coordinated_assignments(model, seeds, variations=equivalence, sparse=sparse_warm,
                                               joint_priority=sparse_warm and unlimited)
            if audit is not None:
                audit["coherent_warm_seconds"] = monotonic() - warm_start
                audit["coherent_sparse_scoring"] = sparse_warm
                audit["coherent_joint_priority"] = sparse_warm and unlimited
                signatures = {equivalence.signature(item) for item in coherent}
                signatures.discard(equivalence.signature(model.ordinary))
                audit["producer_coherent_assignments"] = len(coherent)
                audit["producer_coherent_nonbaseline_classes"] = len(signatures)
            if additional is not None:
                for assignment in coherent:
                    additional.append(dict(assignment=assignment, score=model.score(assignment), exact=False,
                                           lower_bound=None, stats={}, producer_coherent_seed=True,
                                           family="producer-propagated"))

        # Preserve the incumbent order. A folded node's edits restrict to the
        # ordinary assignment, which the ranked solver discards.
        warm_options = {}
        if sparse_warm and unlimited:
            warm = map(folded.restrict, coherent) if folded is not None else coherent
            warm_options["single_node_warm"] = ((node, label) for node, labels in domains.items()
                                                for label in labels if label != ordinary[node])
        else:
            changes = (model.ordinary | {node: label} for node, labels in model.domains.items()
                       for label in labels if label != model.ordinary[node])
            warm = chain(coherent, changes) if sparse_warm else [*coherent, *changes]
            if folded is not None and folded.elimination:
                warm = map(folded.restrict, warm) if sparse_warm else [folded.restrict(a) for a in warm]
        ranked = memo.solve_ranked(domains, factors, ordinary, wanted, constraints=model.constraints,
                                   warm_starts=warm, signature_labels=signature_labels,
                                   max_states=max_states, time_limit=seconds, **warm_options)
    for result in ranked:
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


def freeze_width(*args, **kwargs):
    with localcontext() as numeric_context:
        return _freeze_width(*args, numeric_context=numeric_context, **kwargs)


def _freeze_width(args, width, seed, mixed, memo, prior, verify, *, numeric_context, tag="live", target=None,
                  extra_constraints=None):
    from .pricing_completion import complete_execution

    w = width["warps"]
    directory = args.output / "static" / tag / f"w{w}"
    directory.mkdir(parents=True)
    source = args.data / width["early_path"]
    if digest(source) != width["early_sha256"] or seed["early_sha256"] != width["early_sha256"]:
        raise ValueError(f"Frozen t0 changed for W{w}")
    normal_env = os.environ | {"LAYOUT_MIXED_RANK_TWO_CAP": "7"}
    session_context = nullcontext()
    if getattr(args, "reuse_native_port_inventory", False):
        from .persistent_port_probe import port_session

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
            from .pricing_completion import (apply_effective_unary, complete_conversions,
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
    execution, visit_receipt, visit_coefficients = complete_execution(graph, source, width.get("execution"), width.get("structured_visits"))
    if pricing is not None:
        pricing["execution"] = visit_receipt
        graph, pricing["conversions"] = complete_conversions(graph, archive, prior.conversion_price)
    elif visit_coefficients is not None:
        write(directory / "VISIT-RECEIPT.json", visit_receipt)
    checker = (patch.object(mixed, "verify_rank_two_port",
                            partial(verify_order_port, mixed.verify_rank_two_port))
               if reserve_order else nullcontext())
    with checker:
        model = mixed.build(graph, frozen, execution, prior.conversion_price, visit_coefficients=visit_coefficients)
    if model.rank_precision:
        numeric_context.prec = max(numeric_context.prec, model.rank_precision)
        numeric_context.traps[Inexact] = True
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
    summary["structural_demand"] = dict(
        nodes=sum("structural_demands" in row for row in audit.values()),
        labels=sum(len(row.get("structural_demands", {})) for row in audit.values()),
        max_hops=max((d["hops"] for row in audit.values()
                      for d in row.get("structural_demands", {}).values()), default=0))
    summary["generator_visit_proof"] = visit_receipt["native_bound_controls"]
    if visit_coefficients is not None:
        summary["ordinary_rank_code"] = str(summary.pop("ordinary_score"))
        summary["ranking_objective"] = "lexicographic-visit-coefficients"
        summary["ordinary_visit_cost_vector"] = model.visit_cost_vector(model.ordinary)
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
        from .price_diversity import blocked

        expanded = any(len(layout[0]) > 1 for labels in model.domains.values() if len(labels) > 1
                       for label in labels if (layout := blocked(label)) is not None)
    raw_budget = args.x * expansion if expanded else args.x
    additional = [] if expanded else None
    rank_budget = args.x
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
        from .price_diversity import candidate_portfolio

        valid = candidate_portfolio(model, valid, raw_budget * 2, additional or (), reserve_order,
                                    paired_memory_tiles=args.x >= 4, visible_limit=args.x)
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
        if visit_coefficients is not None:
            candidate.pop("early_dp_score")
            candidate["early_dp_rank_code"] = str(solution["score"])
            candidate["visit_cost_vector"] = model.visit_cost_vector(solution["assignment"])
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
    if getattr(args, "local_reduction", False):
        from .local_reduction import append_candidate
        append_candidate(finalists, args, seed, directory, source, catalogue, keep, model, mixed, verify,
                         write, env, readback)
    summary["seconds"] = monotonic() - args.started
    write(directory / "FINAL.json", summary)
    return finalists, summary

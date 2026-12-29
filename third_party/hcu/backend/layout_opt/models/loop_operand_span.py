"""Opt-in normal-TTGIR comparison of loop-carried matrix operand supply."""

from argparse import Namespace
from collections import Counter
from hashlib import sha256
import json
import math

from ..config.presets import policy_setting
from ..registry import MODELS
from .execution_facts import execution_fact_mode, frozen_members, verified_normal_identity
from .exchange.lds_versions import DEFINITION, NAME_FIND, structural, version_graph
from .exchange.transport_estimate import physical_profile
from ..core.cost import DEFAULT_ADMISSION, MINIMUM_SPEEDUP


POLICY = "normal-ttgir-loop-operand-span-v2"
ENVIRONMENT_KEY = MODELS["loop_operand_span"].setting
LOCAL_CASTS = {"tt.fp_to_fp", "arith.extf", "arith.truncf", "arith.extsi", "arith.extui"}


def enabled():
    return policy_setting(ENVIRONMENT_KEY) == "1"


def _bound_packet(value, definitions, reads, *, cast_trace=None):
    visited = set()
    while value in definitions and value not in visited:
        visited.add(value)
        line, expression = definitions[value]
        if line in reads:
            return reads[line]
        op, _, arguments = expression.partition(" ")
        refs = NAME_FIND.findall(arguments.split(" : ", 1)[0])
        if op not in LOCAL_CASTS or len(refs) != 1:
            break
        if cast_trace is not None:
            cast_trace.append(dict(normal_line=line, result=value, operation=op, operand=refs[0]))
        value = refs[0]
    raise ValueError("matrix operand is not an explicit LDS read or a local cast from one")


def _read_span(packet, profile):
    bits = packet["vector_bits"]
    rounds = packet.get("physical_logical_bank_rounds", packet.get("logical_bank_rounds", 0))
    groups = packet["vector_groups"]
    if bits <= 0 or bits % 8 or rounds <= 0 or groups <= 0:
        raise ValueError("invalid explicit LDS read packet geometry")
    lane_bytes = bits // 8
    bank_class = 1 << (rounds - 1).bit_length()
    price = profile["lds"].get(("read", lane_bytes, bank_class))
    if price is None:
        raise ValueError("explicit LDS read packet class is unpriced")
    span = float(price["completion_ns"]) + (groups - 1) * float(price["issue_ns"])
    if not math.isfinite(span) or span <= 0:
        raise ValueError("nonpositive explicit LDS read span")
    return dict(lane_bytes=lane_bytes, bank_rounds=rounds,
                packets_per_wave=groups, completion_ns=span)


def _score(normal, execution_context, profile, native, candidate, *, collect_facts=False):
    text = normal.str_nodebug()
    abi = json.dumps(normal.get_tensordesc_metadata(), sort_keys=True, separators=(",", ":"))
    identity = sha256((abi + "\n" + text).encode()).hexdigest()
    if identity != candidate["normal_ttgir_sha256"] or not normal.verify():
        raise ValueError("normal TTGIR and descriptor ABI differ from the frozen pool")
    if normal.get_int_attr("ttg.num-warps") != candidate["num_warps"]:
        raise ValueError("normal TTGIR width differs from the frozen pool")

    parsed = structural(text)
    closure = json.loads(native.analyze_current_layout_transport_closure(normal, execution_context))
    if not closure["available"] or normal.str_nodebug() != text:
        raise ValueError("normal TTGIR LDS analysis is incomplete")
    scope = closure["scoped_work"]
    loops = [ctrl.get("exact_trips") for ctrl in scope["structured_control"]
             if ctrl["kind"] == "scf.for"]
    if len(loops) != 1 or loops[0] is None or not 1 <= loops[0] <= 1024:
        raise ValueError("matrix operand scoring requires one bounded exact loop")
    trips = loops[0]
    version_nodes, edges = version_graph(parsed, trips, closure)
    if not any(edge["reader_stage"] == "loop" and edge["iteration_gap"] > 0 for edge in edges):
        raise ValueError("no loop-carried explicit LDS version")

    reads = {site["line"]: site["packet"] for site in parsed["local"]
             if site["direction"] == "read"}
    # The printer can reuse SSA names in sibling regions. Preserve every dot
    # in lexical order and restrict each operand search to preceding definitions
    # at the same nesting depth as that dot.
    definitions = []
    for line, raw in enumerate(text.splitlines()):
        if match := DEFINITION.match(raw.lstrip()):
            depth = len(raw) - len(raw.lstrip())
            definitions.append((line, depth, match["lhs"], match["rhs"]))
    dot_arguments = [row for row in definitions if row[3].startswith("tt.dot ")]
    dots = scope["matrix"]["dots"]
    if not scope["matrix"]["complete"] or len(dots) != len(dot_arguments):
        raise ValueError("native matrix facts do not match the normal TTGIR")

    terms = []
    work_contract = []
    dot_facts = []
    pricing_failures = []
    for (line, depth, _, raw), dot in zip(dot_arguments, dots, strict=True):
        if not dot["available"]:
            raise ValueError("native matrix dot service is unavailable")
        frequency = dot["frequency"]
        work_contract.append((dot["service"], dot["lhs_shape"], dot["rhs_shape"],
                              dot["result_shape"], frequency["known_loop_trips"]))
        if not frequency["known_loop_trips"]:
            continue
        if frequency["known_loop_trips"] != [trips] or frequency["unknown_branch_depth"]:
            raise ValueError("matrix dot is outside the one exact loop scope")
        args = NAME_FIND.findall(raw.split(" : ", 1)[0])[:2]
        if len(args) != 2:
            raise ValueError("matrix dot is missing a bound input")
        reaching = {name: (earlier, expr) for earlier, indent, name, expr in definitions
                    if earlier < line and indent == depth}
        lhs_casts, rhs_casts = ([] if collect_facts else None), ([] if collect_facts else None)
        packets = [_bound_packet(value, reaching, reads, cast_trace=trace)
                   for value, trace in zip(args, (lhs_casts, rhs_casts), strict=True)]
        if any(packet["frequency"]["control_region"] != dot["control_region"] for packet in packets):
            raise ValueError("matrix operand and consumer do not share a verified control region")
        fact = None
        if collect_facts:
            operands = []
            for number, (packet, casts) in enumerate(zip(packets, (lhs_casts, rhs_casts), strict=True)):
                operands.append(dict(operand=number, read_operation=packet["operation"],
                    descriptor_type=packet["descriptor_type"], physical_waves=packet.get("physical_waves"),
                    vector_bits=packet["vector_bits"], vector_groups=packet["vector_groups"],
                    bank_rounds=packet.get("physical_logical_bank_rounds", packet.get("logical_bank_rounds")),
                    local_cast_chain=casts, control_region=packet["frequency"]["control_region"]))
            fact = dict(loop_dot_ordinal=len(dot_facts), dot_operation=dot["operation"],
                        normal_line=line, matrix_service=dot["service"], native_frequency=frequency,
                        lhs_shape=dot["lhs_shape"], rhs_shape=dot["rhs_shape"], result_shape=dot["result_shape"],
                        control_region=dot["control_region"], visits_per_cta=trips, operands=operands)
            dot_facts.append(fact)
        try:
            if profile is None:
                raise ValueError("constituent service profile unavailable")
            supply = [_read_span(packet, profile) for packet in packets]
            matrix_ns = dot["services_per_wave"] * profile["matrix_ns"]
            if not math.isfinite(matrix_ns) or matrix_ns <= 0:
                raise ValueError("nonpositive matrix service span")
            span = max(matrix_ns, *(op["completion_ns"] for op in supply))
        except (KeyError, TypeError, ValueError) as error:
            if not collect_facts:
                raise
            pricing_failures.append(str(error))
            continue
        if fact is not None:
            fact.update(profile_component_span_ns=span, matrix_ns_per_wave=matrix_ns,
                        isolated_read_spans=supply)
        terms.append(dict(trips=trips, logical_tile=dot["result_shape"], matrix_ns=matrix_ns,
                          operand_reads=supply, span_ns=span))
    if not terms and not dot_facts:
        raise ValueError("no exact loop matrix dot with bound explicit operands")
    if not collect_facts:
        return dict(score_ns=sum(term["span_ns"] * term["trips"] for term in terms),
                    normal_and_abi_sha256=identity, work_contract=work_contract,
                    version_edges=edges, terms=terms)
    record = dict(normal_and_abi_sha256=identity, work_contract=work_contract,
                  version_edges=edges, terms=terms)
    if terms and not pricing_failures:
        record["score_ns"] = sum(term["span_ns"] * term["trips"] for term in terms)
    if collect_facts:
        read_ids = {operand["read_operation"] for fact in dot_facts for operand in fact["operands"]}
        links = Counter()
        read_visits = Counter()
        for node in version_nodes:
            if node["kind"] != "read" or node["op_id"] not in read_ids:
                continue
            writer, = (version_nodes[index] for index in node["predecessor"])
            gap = node["iteration"] - writer["iteration"]
            if (writer["kind"] != "write" or writer["bindings"] != node["bindings"]
                    or gap < 0 or node["segment"] != "loop"):
                raise ValueError("operand reaching LDS version is inconsistent")
            links[(writer["op_id"], node["op_id"], gap, *node["bindings"])] += 1
            read_visits[node["op_id"]] += 1
        if any(read_visits[read] != trips for read in read_ids):
            raise ValueError("operand LDS version counts differ from exact loop trips")
        reaching_versions = [dict(writer_operation=w, reader_operation=r, iteration_gap=gap,
                                  allocation_normal_line=allocation, subview_index=subview, visits=count)
                             for (w, r, gap, allocation, subview), count in sorted(links.items())]
        record["execution_facts"] = dict(normal_sha256=identity,
            context_sha256=sha256(execution_context.encode()).hexdigest(), exact_loop_trips=trips,
            dots=dot_facts, reaching_versions=reaching_versions, region_complete=True,
            runtime_contents_used=False)
        if pricing_failures:
            record["pricing_unavailable"] = pricing_failures
    return record


def collect_execution_facts(baseline, rows, options, native, load_normal):
    """Collect local-value versions and optionally an isolated profile span, without choosing a layout."""
    evidence = dict(policy=POLICY, decision="facts-only", scores=[])
    if options.arch != "gfx936" or not options.layout_execution_context:
        return evidence | dict(not_matched="validated gfx936 launch context required")
    try:
        profile = physical_profile(Namespace(layout_analytic_resource_fallback_profile=
                                             options.layout_analytic_resource_fallback_profile))
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
        profile = None
        evidence["profile_unavailable"] = str(error)
    reference = (baseline["num_warps"], baseline["trial"])
    for row in frozen_members(baseline, rows):
        key = (row["num_warps"], row["trial"])
        record = dict(num_warps=key[0], trial=key[1])
        try:
            module = load_normal(row)
            if isinstance(module, tuple):
                module = module[0]
            normal_sha = verified_normal_identity(module, row)
            text = module.str_nodebug()
            if any(term not in text for term in ("scf.for ", "tt.dot ", "ttg.local_load ")):
                record["not_matched"] = "no loop-carried explicit matrix operand reads"
            else:
                candidate = dict(row, normal_ttgir_sha256=normal_sha)
                proof = _score(module, options.layout_execution_context, profile, native, candidate,
                               collect_facts=True)
                if proof["normal_and_abi_sha256"] != normal_sha:
                    raise ValueError("loop operand facts changed the normal identity")
                record.update(proof)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError, IndexError) as error:
            record["unavailable"] = str(error)
        if key == reference:
            evidence["baseline"] = record
        else:
            evidence["scores"].append(record)
    return evidence


def choose(default_width, normal_pool, options, native, load_normal):
    """Use existing verified normal TTGIR only, keeping the default on missing evidence."""
    evidence = dict(policy=POLICY, minimum_speedup=MINIMUM_SPEEDUP, scores=[],
                    backend_lowering_calls=0)
    collect_facts = execution_fact_mode(options)
    try:
        if options.arch != "gfx936" or not options.layout_execution_context:
            raise ValueError("validated gfx936 launch context is required")
        if not normal_pool or (not collect_facts and not options.layout_analytic_resource_fallback_profile):
            raise ValueError("normal TTGIR pool and frozen resource profile are required")
        try:
            profile = physical_profile(Namespace(layout_analytic_resource_fallback_profile=
                                                 options.layout_analytic_resource_fallback_profile))
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
            if not collect_facts:
                raise
            profile = None
            evidence["profile_unavailable"] = str(error)
        candidates = sorted((candidate for rows in normal_pool.values()
                             for candidate in rows if "trial" in candidate),
                            key=lambda row: (row["num_warps"], row["trial"]))
        default = next(candidate for candidate in candidates
                       if (candidate["num_warps"], candidate["trial"]) == (default_width, 0))
        try:
            module = load_normal(default)
            baseline = (_score(module, options.layout_execution_context, profile, native, default,
                               collect_facts=True) if collect_facts else
                        _score(module, options.layout_execution_context, profile, native, default))
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
            if not collect_facts:
                raise
            evidence["baseline_unavailable"] = str(error)
            baseline = None
    except (AttributeError, KeyError, RuntimeError, StopIteration, TypeError, ValueError) as error:
        return None, dict(evidence, decision="unavailable-default", reason=str(error))

    if baseline is not None:
        evidence["baseline"] = baseline
    fastest = (baseline["score_ns"], 0, default["normal_ttgir_sha256"]) if baseline and "score_ns" in baseline else None
    selected = None
    selected_module = None
    for candidate in candidates:
        if candidate is default:
            continue
        width, trial = candidate["num_warps"], candidate["trial"]
        record = dict(num_warps=width, trial=trial, early_sha256=candidate["early_sha256"],
                      normal_and_abi_sha256=candidate["normal_ttgir_sha256"])
        evidence["scores"].append(record)
        try:
            module = load_normal(candidate)
            score = (_score(module, options.layout_execution_context, profile, native, candidate,
                            collect_facts=True) if collect_facts else
                     _score(module, options.layout_execution_context, profile, native, candidate))
            if collect_facts and "execution_facts" in score:
                record["execution_facts"] = score["execution_facts"]
            if baseline is None or score["work_contract"] != baseline["work_contract"]:
                raise ValueError("candidate changes the exact-loop matrix work contract")
            if fastest is None or "score_ns" not in score:
                record.update(score)
                record["unavailable"] = "default or candidate loop service price unavailable"
                continue
            gain = baseline["score_ns"] / score["score_ns"]
            record.update(score, predicted_speedup=gain)
            key = (score["score_ns"], trial, candidate["normal_ttgir_sha256"])
            if DEFAULT_ADMISSION.qualifies_speedup(gain) and key < fastest:
                fastest, selected, selected_module = key, candidate, module
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
            record["unavailable"] = str(error)
    if selected is None:
        evidence["decision"] = "compiler-default"
    else:
        evidence.update(decision="selected-normal-ttgir", selected=selected,
                        predicted_speedup=baseline["score_ns"] / fastest[0])
    return selected_module, evidence

"""Prove common structured visits in two verified ordinary TTGIR modules."""

from collections import defaultdict
from hashlib import sha256
import json
import re


SCHEMA = "hcu-normal-control-pair-v1"
STAGE = "after-f32-dot-tc-remove-layout-conversions-before-optimize-thread-locality-v1"
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_ALIAS = re.compile(r"^(#[\w.$-]+)\s*=\s*(#ttg\..+)$")
_TYPE = re.compile(r'"(?:[^"\\]|\\.)*"|(?<![\w.])(?:tensor|!ttg\.memdesc)<')
_ATTR = re.compile(r"#[\w.$-]+")
_ENCODING = re.compile(r"#ttg\.([A-Za-z_][\w]*)\b")
_DISTRIBUTED = {"blocked", "slice", "linear", "distributed_linear"}
_SHARED = {"swizzled_shared", "shared_linear"}
_LOCAL = {"ttg.local_alloc", "ttg.local_load", "ttg.local_store", "ttg.local_dealloc",
          "ttg.memdesc_index", "ttg.local_barrier"}
_READ = {"tt.load", "hcug.buffer_load"}
_WRITE = {"tt.store", "hcug.buffer_store"}
_CONTROL = {"scf.for", "scf.if"}
_CFG = {"cf.br", "cf.cond_br"}
_PURE = {"tt.make_range", "tt.get_program_id", "tt.get_num_programs", "tt.splat", "tt.addptr",
         "tt.broadcast", "tt.expand_dims", "tt.trans", "tt.reshape", "tt.join", "tt.split", "tt.cat",
         "tt.bitcast", "tt.fp_to_fp", "tt.dot", "ttg.convert_layout", "ttg.memdesc_index",
         "arith.constant", "arith.addi", "arith.subi", "arith.muli", "arith.divsi", "arith.divui",
         "arith.remsi", "arith.remui", "arith.shli", "arith.shrui", "arith.shrsi", "arith.andi",
         "arith.ori", "arith.xori", "arith.minsi", "arith.minui", "arith.maxsi", "arith.maxui",
         "arith.extsi", "arith.extui", "arith.trunci", "arith.index_cast", "arith.index_castui",
         "arith.cmpi", "arith.cmpf", "arith.select", "arith.addf", "arith.subf", "arith.mulf",
         "arith.divf", "arith.negf", "arith.extf", "arith.truncf", "arith.sitofp", "arith.uitofp",
         "arith.fptosi", "arith.fptoui", "arith.bitcast", "math.exp", "math.exp2", "math.log", "math.log2",
         "math.sqrt", "math.rsqrt", "math.absf"}


def _digest(value):
    return sha256(value.encode()).hexdigest()


def _json(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _type_parts(text, start):
    """Find only top-level fields of an actual printed ranked type."""
    stack, parts = [">"], []
    pos = start
    while pos < len(text):
        ch = text[pos]
        if ch == '"':
            string = _TYPE.match(text, pos)
            if not string:
                break
            pos = string.end()
            continue
        if ch == "," and len(stack) == 1:
            parts.append(text[start:pos].strip())
            start = pos + 1
        elif ch == stack[-1] and not (ch == ">" and text[pos - 1] == "-"):
            stack.pop()
            if not stack:
                return parts + [text[start:pos].strip()], pos + 1
        elif ch in "<[{(":
            stack.append({"<": ">", "[": "]", "{": "}", "(": ")"}[ch])
        pos += 1
    raise ValueError("unclosed-ranked-type")


def _alias_value(attribute, aliases, trail=()):
    def replace(match):
        key = match[0]
        if key not in aliases:
            return key
        if key in trail or len(trail) >= 16:
            raise ValueError("recursive-layout-alias")
        return _alias_value(aliases[key], aliases, (*trail, key))
    return _ATTR.sub(replace, attribute)


def _plain_distribution(attribute):
    encodings = [match[1] for match in _ENCODING.finditer(attribute)]
    return bool(encodings) and all(name in _DISTRIBUTED for name in encodings)


def _normal_logical_text(text, *, shared_views):
    """Preserve operations, values, attributes and effects. Erase physical type fields."""
    aliases, program = {}, []
    for line in text.splitlines():
        decl = _ALIAS.fullmatch(line)
        if decl and not program:
            key, attr = decl.groups()
            if key in aliases:
                raise ValueError("duplicate-layout-alias")
            aliases[key] = attr
        else:
            program.append(line)
    source = "\n".join(program)
    out, cursor = [], 0
    while token := _TYPE.search(source, cursor):
        out.append(source[cursor:token.start()])
        tag = token[0]
        if tag.startswith('"'):
            out.append(tag)
            cursor = token.end()
            continue
        fields, cursor = _type_parts(source, token.end())
        if len(fields) > 1:
            attribute = _alias_value(fields[1], aliases)
            name = _ENCODING.match(attribute)
            may_erase = tag == "tensor<" and _plain_distribution(attribute)
            may_erase = may_erase or bool(tag == "!ttg.memdesc<" and not shared_views and name and name[1] in _SHARED)
            fields[1] = "#physical" if may_erase else attribute
            fields[2:] = [_alias_value(field, aliases) for field in fields[2:]]
        out.append(tag + ", ".join(fields) + ">")
    out.append(source[cursor:])
    normalized = "".join(out)
    # A recognized alias outside a proven ranked-type field would otherwise
    # lose its defining semantics. Fail closed on such uses.
    if any(token[0] in aliases for token in _ATTR.finditer(normalized)):
        raise ValueError("layout-alias-outside-ranked-type")
    return normalized


def _effect(node):
    name, effect = node["operation"], node["memory_effect"]
    if name in _READ and effect == "read":
        return "global-read"
    if name in _WRITE and effect == "write":
        return "global-write"
    if name in _LOCAL:
        if name == "ttg.local_load" and len(node["inputs"]) != 1:
            raise ValueError("runtime-effect-or-asynchronous-local-access")
        return "local-memory" if name != "ttg.local_barrier" else "barrier"
    if (name in _PURE or name in _CONTROL or name in _CFG or name in {"scf.yield", "tt.return"}) and effect == "none":
        return "none"
    raise ValueError(f"unsupported-normal-operation:{name}")


def _region_certificate(graph, controls, function, cfg=()):
    nodes = {item["id"]: item for item in graph["nodes"]}
    by_parent = defaultdict(list)
    for block in graph["blocks"]:
        by_parent[block["parent_operation"]].append(block)
    functions = [n for n in nodes.values() if n["operation"] == "tt.func"]
    if len(functions) != 1 or not by_parent[functions[0]["id"]]:
        raise ValueError("outside-closed-single-function-scf")
    entry_blocks = by_parent[functions[0]["id"]]
    facts, jumps, visited = defaultdict(list), {}, set()
    for item in controls:
        facts[item["region"]].append(item)
    for item in cfg:
        if item["region"] in jumps:
            raise ValueError("multiple-cfg-terminators-in-one-block")
        jumps[item["region"]] = item
    effects, ops, regions = [], [], []

    def visit_count(native):
        condition = native.get("exact_condition")
        if condition is not None and type(condition) is not bool:
            raise ValueError("invalid-branch-condition-proof")
        return None if condition is None else int(not condition)

    def region(block, region_id, kind="sequence", entry_index=None):
        if block:
            if block["id"] in visited:
                raise ValueError("normal-cfg-reconvergence-or-cycle")
            visited.add(block["id"])
        regions.append(region_id)
        tree = dict(kind=kind, region_id=region_id, children=[])
        block_controls = facts.pop(region_id, ())
        ordinal = 0
        for operation in block["operations"] if block else ():
            node = nodes[operation]
            name = node["operation"]
            effect = _effect(node)
            ops.append(dict(operation=operation, name=name, region_id=region_id, effect=effect,
                            inputs=node["inputs"], outputs=node["outputs"]))
            if effect != "none":
                effects.append(dict(operation=operation, region_id=region_id, effect=effect))
            bodies = by_parent[operation]
            if name in _CFG:
                native = jumps.pop(region_id, None)
                if (entry_index is None or operation != block["operations"][-1] or not native or
                        name != native["kind"] or bodies or node["region_count"]):
                    raise ValueError("unproved-normal-cfg-terminator")
                targets = native["successors"]
                if (len(targets) != (2 if name == "cf.cond_br" else 1) or
                        any(type(i) is not int or not entry_index < i < len(entry_blocks) for i in targets)):
                    raise ValueError("non-forward-normal-cfg-successor")
                children = [region(entry_blocks[i], f"{function}/0.{i}", entry_index=i) for i in targets]
                if name == "cf.cond_br":
                    tree["children"].append(dict(kind="branch", region_id=f"{region_id}/cf.cond_br.0",
                                                taken_arm=visit_count(native), children=children))
                else:
                    tree["children"].extend(children)
                continue
            if name not in _CONTROL:
                if bodies or node["region_count"]:
                    raise ValueError("unsupported-nested-region")
                continue
            stem = f"{region_id}/{name}.{ordinal}"
            if ordinal >= len(block_controls) or name != block_controls[ordinal]["kind"]:
                raise ValueError("normal-and-native-control-regions-differ")
            native = block_controls[ordinal]
            ordinal += 1
            arm = {b["region_index"]: b for b in bodies}
            if len(arm) != len(bodies) or set(arm) not in ({0}, {0, 1}):
                raise ValueError("outside-closed-single-block-scf")
            if name == "scf.for":
                trips = native.get("exact_trips")
                if set(arm) != {0} or trips is not None and (type(trips) is not int or trips < 0):
                    raise ValueError("invalid-loop-region-or-trip-proof")
                tree["children"].append(dict(kind="loop", region_id=stem, trip_count=trips,
                    children=[region(arm[0], f"{stem}/0.0")]))
            else:
                tree["children"].append(dict(kind="branch", region_id=stem,
                    taken_arm=visit_count(native),
                    children=[region(arm.get(i), f"{stem}/{i}.0") for i in range(2)]))
        if ordinal != len(block_controls):
            raise ValueError("missing-native-control-region")
        return tree

    tree = region(entry_blocks[0], f"{function}/0.0", "root", entry_index=0)
    if facts or jumps or len(ops) != len(nodes) - 2:
        raise ValueError("incomplete-normal-operation-coverage")
    ops.sort(key=lambda op: op["operation"])
    effects.sort(key=lambda op: op["operation"])
    return tree, regions, ops, effects


def _local_lineage(operations):
    producers = {value: op for op in operations for value in op["outputs"]}
    uses = defaultdict(list)
    for op in operations:
        for value in op["inputs"]:
            uses[value].append(op)
    direct = {value for value, op in producers.items() if op["name"] == "ttg.local_alloc" and op["inputs"]}
    aliases = any(op["name"] in {"ttg.memdesc_index", "ttg.local_store"} or
                  op["name"] in {"ttg.local_load", "ttg.local_dealloc"} and op["inputs"][0] not in direct
                  for op in operations)
    aliases = aliases or any(op["name"] not in {"ttg.local_load", "ttg.local_dealloc"}
                             for value in direct for op in uses[value])
    paths = []
    for dot in operations:
        if dot["name"] != "tt.dot":
            continue
        for operand, value in enumerate(dot["inputs"][:2]):
            load = producers.get(value)
            if not load or load["name"] != "ttg.local_load" or uses[value] != [dot]:
                continue
            descriptor, = load["inputs"]
            if descriptor not in direct or any(op["name"] != "ttg.local_dealloc" and op != load
                                               for op in uses[descriptor]):
                continue
            alloc = producers[descriptor]
            source, = alloc["inputs"]
            producer = producers.get(source)
            if producer is None or producer["effect"] != "global-read" or uses[source] != [alloc]:
                continue
            if len({op["region_id"] for op in (dot, load, alloc, producer)}) != 1:
                continue
            paths.append(dict(dot=dot["operation"], operand=operand, global_read=producer["operation"],
                              local_alloc=alloc["operation"], local_load=load["operation"],
                              region_id=dot["region_id"]))
    return aliases, paths


def observe_normal_control(module, native, execution_context, *, origin):
    """Observe one arm. The frozen origin is a caller-provided program binding."""
    if not isinstance(origin, str) or not _SHA.fullmatch(origin) or not execution_context:
        raise ValueError("missing-frozen-program-or-launch-context")
    if not module.verify() or module.get_int_attr("ttg.num-ctas") != 1:
        raise ValueError("requires-one-cta-and-verified-ordinary-ttgir")
    normal = module.str_nodebug()
    if len(normal) > (1 << 21):
        raise ValueError("normal-control-proof-size-limit")
    identity, context_sha = _digest(normal), _digest(execution_context)
    graph = json.loads(native.analyze_early_layout(module, execution_context, STAGE, 1))
    if (not graph.get("available") or graph.get("passes_executed") != 0 or
            graph.get("input_sha256") != identity or graph.get("execution_context_sha256") != context_sha):
        raise ValueError("unbound-native-normal-ssa-graph")
    closure = json.loads(native.analyze_current_layout_transport_closure(module, execution_context))
    scope = closure["scoped_work"]
    function = module.get_entry_func_name()
    tree, regions, ops, effects = _region_certificate(graph, scope["structured_control"], function, scope["cfg"])
    # Shared views can depend on storage encoding. Require the printed shared
    # layouts to match whenever a view or mutable write can create an alias.
    views, operand_paths = _local_lineage(ops)
    logical = _normal_logical_text(normal, shared_views=views)
    if module.str_nodebug() != normal:
        raise ValueError("native-normal-observer-changed-input")
    tree_sha = _digest(_json(tree))
    return dict(schema=SCHEMA, origin=origin, context_sha256=context_sha, normal_sha256=identity,
                logical_sha256=_digest(logical), region_tree_sha256=tree_sha, region_tree=tree,
                priced_region_ids=regions, operations=ops, memory_effects=effects,
                direct_dot_operand_paths=operand_paths)


def compare_observations(reference, candidate):
    """Pair all source memory effects under defined execution of the same program."""
    base = dict(schema=SCHEMA, proved=False, reason=None)
    if (reference.get("schema") != SCHEMA or candidate.get("schema") != SCHEMA or
            any(reference.get(field) != candidate.get(field) for field in ("origin", "context_sha256"))):
        return dict(base, reason="different-frozen-program-or-launch-context")
    if reference["logical_sha256"] != candidate["logical_sha256"]:
        return dict(base, reason="different-layout-erased-normal-ssa-or-effects")
    if (reference["region_tree"] != candidate["region_tree"] or reference["operations"] != candidate["operations"]
            or reference["memory_effects"] != candidate["memory_effects"]):
        return dict(base, reason="different-native-control-or-effect-order")
    proof = _digest(_json([reference["origin"], reference["context_sha256"], reference["logical_sha256"],
                           reference["region_tree"], reference["operations"], reference["memory_effects"]]))
    return dict(base, proved=True, control_sha256=proof, region_tree=reference["region_tree"],
                region_tree_sha256=reference["region_tree_sha256"],
                priced_region_ids=reference["priced_region_ids"], operations=reference["operations"],
                memory_effects=reference["memory_effects"], direct_dot_operand_paths=reference["direct_dot_operand_paths"],
                reference_normal_sha256=reference["normal_sha256"],
                candidate_normal_sha256=candidate["normal_sha256"], same_defined_source_memory_trace=True,
                distinct_pointer_roots_required=False)


def compare_normal_control(reference, candidate, native, execution_context, *, reference_origin, candidate_origin):
    """Prove path and visit correspondence without knowing dynamic trip counts."""
    if reference_origin != candidate_origin:
        return dict(schema=SCHEMA, proved=False, reason="different-frozen-program-or-launch-context")
    try:
        before = observe_normal_control(reference, native, execution_context, origin=reference_origin)
        after = observe_normal_control(candidate, native, execution_context, origin=candidate_origin)
        return compare_observations(before, after)
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, RecursionError) as error:
        return dict(schema=SCHEMA, proved=False, reason=str(error))

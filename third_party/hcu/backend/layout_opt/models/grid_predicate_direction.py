"""Opt-in agreement of ordinary and grid-proved TTGIR score copies."""

from hashlib import sha256
import json
import math
from pathlib import Path
import re

from ..config.presets import policy_setting
from ..registry import MODELS
from .execution_facts import execution_fact_mode, frozen_members, verified_normal_identity


ENVIRONMENT = MODELS["grid_predicate_direction"].setting
POLICY = "projected-grid-predicate-direction-v2"
RESEARCH_GATE = 1.02
SAME_WIDTH_NEAR_TIE = 1.01


def selected_policy():
    return POLICY if policy_setting(ENVIRONMENT) == "1" else None


V=r"%[A-Za-z_0-9]+(?:#[0-9]+)?"
RESULT=re.compile(r"^(\s*)("+V+r") = ([\w.]+)(?:\s+)(.*)$")
FOR=re.compile(r"scf\.for ("+V+r") = ("+V+r") to ("+V+r") step ("+V+r")")
WIDTH=re.compile(r"^(?:tensor<(?:\d+x)+)?(?:i(\d+)|(index))(?=[,> ]|$)")
def digest(text):
    return sha256(text.encode()).hexdigest()


def bounds(value, width):
    if value is None or width is None:
        return None
    lo,hi=value
    minimum=0 if width==1 else -(1<<(width-1))
    maximum=1 if width==1 else (1<<(width-1))-1
    return value if minimum<=lo<=hi<=maximum else None


def width(ty):
    found=WIDTH.match(ty.strip())
    return (64 if found[2] else int(found[1])) if found else None


def compare(pred, lhs, rhs):
    u,v=lhs; x,y=rhs
    if pred.startswith("u"):
        if u<0 or x<0:
            return None
        pred="s"+pred[1:]
    if pred in ("eq","ne"):
        if v<x or y<u:
            return int(pred=="ne")
        if u==v==x==y:
            return int(pred=="eq")
        return None
    if pred in ("sgt","sge"):
        return compare({"sgt":"slt","sge":"sle"}[pred],rhs,lhs)
    if pred=="slt":
        return 1 if v<x else 0 if u>=y else None
    if pred=="sle":
        return 1 if v<=x else 0 if u>y else None
    return None


def evaluate(name, text, values, binding):
    raw,ty=text.rsplit(" : ",1) if " : " in text else (text,"")
    final=ty.rsplit(" to ",1)[-1].rsplit(" -> ",1)[-1]
    bits=width(final)
    terms=[values.get(v) for v in re.findall(V,raw)]
    if name=="arith.constant":
        d=re.fullmatch(r"(?:dense<)?(-?\d+|true|false)>?",raw)
        if d:
            number={"true":1,"false":0}.get(d[1],int(d[1]) if d[1].lstrip("-").isdigit() else None)
            return bounds((number,number),bits)
    if name in ("tt.get_program_id","tt.get_num_programs") and raw in ("x","y","z"):
        extent=binding["grid"]["xyz".index(raw)]
        return bounds((0,extent-1) if name.endswith("_id") else (extent,extent),bits)
    if name=="tt.make_range":
        start=re.search(r"start = (-?\d+) : i\d+",raw)
        end=re.search(r"end = (-?\d+) : i\d+",raw)
        if start and end:
            return bounds((int(start[1]),int(end[1])-1),bits)
    if not terms or any(term is None for term in terms):
        return None
    if name in ("tt.splat","tt.broadcast","tt.expand_dims","tt.trans","ttg.convert_layout",
                "arith.extsi","arith.index_cast","arith.trunci") and len(terms)==1:
        if name=="arith.extsi" and width(ty.split(" to ",1)[0])==1:
            return None
        return bounds(terms[0],bits)
    if len(terms)!=2:
        return None
    (a,b),(c,d)=terms
    if name=="arith.addi":
        return bounds((a+c,b+d),bits)
    if name=="arith.subi":
        return bounds((a-d,b-c),bits)
    if name=="arith.muli":
        corners=(a*c,b*c,a*d,b*d)
        return bounds((min(corners),max(corners)),bits)
    if name in ("arith.divsi","arith.remsi") and a>=0 and c==d and c>0:
        if name.endswith("divsi"):
            return bounds((a//c,b//c),bits)
        return bounds((a%c,b%c) if a//c==b//c else (0,c-1),bits)
    if name=="arith.cmpi":
        predicate = raw.split(",", 1)[0]
        if bits == 1 and predicate.startswith("s"):
            return None
        result=compare(predicate,*terms)
        return None if result is None else (result,result)
    return None


def specialize(program,binding, *, collect_sites=False):
    original=program.splitlines()
    if sum(line.strip().startswith("tt.func ") for line in original) != 1:
        return program, []
    values={}
    stack=[]
    rewritten=[]
    evidence=[]
    for line_index, line in enumerate(original):
        stripped=line.strip()
        while stripped.startswith("}") and stack:
            values=stack.pop()
            stripped=stripped[1:].strip()
        if "tt.func " in line:
            for arg in binding["arguments"]:
                if arg["kind"]=="integer" and not arg.get("unsigned",False):
                    val=arg["value"]
                    values[f"%arg{arg['index']}"]=bounds((val,val),arg["bits"])
        match=RESULT.match(line)
        if match:
            indent,target,op,remainder=match.groups()
            current=evaluate(op,remainder,values,binding)
            values[target]=current
            if op=="arith.cmpi" and current is not None:
                source_ty=remainder.rsplit(" : ",1)[-1]
                ty=re.sub(r"^(tensor<(?:\d+x)+)i\d+([,>])",r"\1i1\2",source_ty,count=1)
                if width(source_ty) is not None and (source_ty.startswith("i") or ty!=source_ty):
                    value="true" if current[0] else "false"
                    rhs=f"dense<{value}> : {ty}" if source_ty.startswith("tensor<") else value
                    line=f"{indent}{target} = arith.constant {rhs}"
                    evidence.append(dict(result=target, before=remainder, value=bool(current[0])))
                    if collect_sites:
                        evidence[-1].update(normal_line=line_index, operation="arith.cmpi",
                                            result_type=ty, source_type=source_ty)
        opens=stripped.endswith(("{","({"))
        if opens:
            stack.append(values)
            values=values.copy()
            loop=FOR.search(line)
            if loop:
                iv,start,end,step=loop.groups()
                vals=[values.get(a) for a in (start,end,step)]
                if all(r and r[0]==r[1] for r in vals):
                    lo,hi,incr=(v[0] for v in vals)
                    if incr>0 and hi>lo:
                        n=(hi-lo+incr-1)//incr
                        values[iv]=(lo,lo+(n-1)*incr)
                    else:
                        values[iv]=None
                else:
                    values[iv]=None
                for arg in re.findall(r"("+V+r")\s*=",line.split("iter_args(",1)[-1]) if "iter_args(" in line else []:
                    values[arg]=None
        if stripped.startswith("^bb"):
            for arg in re.findall(r"("+V+r")\s*:",stripped):
                values[arg]=None
        rewritten.append(line)
    return "\n".join(rewritten)+"\n",evidence


def _predicate_facts(normal_sha, context, grid, proof):
    return dict(normal_sha256=normal_sha, context_sha256=digest(context), grid=list(grid),
                predicate_domain="bound launch and supported tensor/loop integer intervals",
                predicates=proof, runtime_contents_used=False, backend_removal_proved=False)


def collect_execution_facts(baseline, rows, options, grid, load_normal):
    """Extract the original interval proof without constructing price-only IR copies."""
    evidence = dict(policy=POLICY, decision="facts-only", scores=[])
    try:
        binding = json.loads(options.layout_execution_context)
        from ..core.profiles import evaluator_fields
        limits = evaluator_fields(options.layout_analytic_profile)["hardware_profile"]["resources"]
        if (options.arch != "gfx936" or tuple(binding["grid"]) != tuple(grid) or len(grid) != 3
                or not all(extent > 0 for extent in grid) or math.prod(grid) > limits["compute_units"]["value"]):
            return evidence | dict(not_matched="bound grid is outside the one-CTA-per-CU predicate domain")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return evidence | dict(unavailable=str(error))
    for row in frozen_members(baseline, rows):
        record = dict(w=row["num_warps"], t=row["trial"])
        try:
            module = load_normal(row)
            if isinstance(module, tuple):
                module = module[0]
            normal_sha = verified_normal_identity(module, row)
            raw = module.str_nodebug()
            _, proof = specialize(raw, binding, collect_sites=True)
            if not proof:
                record["not_matched"] = "no grid-proved predicate"
            else:
                if verified_normal_identity(module, row) != normal_sha:
                    raise ValueError("grid predicate extraction changed the normal module")
                record.update(normal=normal_sha, proof=proof, execution_facts=_predicate_facts(
                    normal_sha, options.layout_execution_context, grid, proof))
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError, IndexError) as error:
            record["unavailable"] = str(error)
        evidence["scores"].append(record)
    return evidence


def _key(row):
    return row["w"], row["t"]


def _time(row, copy):
    value = row["models"].get(copy, {}).get("predicted_kernel_time_ns")
    return value if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def _restrictions(row, copy):
    result = row["models"].get(copy, {})
    return result.get("deployment_ineligible_reason"), tuple(result.get("deployment_ineligible_reasons") or ())


def _rank(rows, baseline, copy):
    initial = _time(baseline, copy)
    if initial is None or not baseline["proof"]:
        return None, None
    baseline_restrictions = _restrictions(baseline, copy)
    available = [(cost, row) for row in rows if row["proof"] and (cost := _time(row, copy)) is not None
                 and _restrictions(row, copy) == baseline_restrictions]
    if not available:
        return None, None
    best, leader = min(available, key=lambda item: (item[0], item[1] is not baseline,
                                                    item[1]["t"], item[1]["normal"]))
    cost, chosen = min(
        (item for item in available
         if item[1]["w"] == leader["w"] and item[0] <= SAME_WIDTH_NEAR_TIE * best),
        key=lambda item: (item[1]["t"], item[0]),
    )
    return chosen, initial / cost


def choose_scores(rows, default):
    """Apply the frozen decision to TTGIR evidence without any compiler actions."""
    evidence = dict(policy=POLICY, decision="compiler-default")
    baseline = next((row for row in rows if _key(row) == default), None)
    if baseline is None or not baseline["proof"]:
        return None, evidence | {"reason": "missing default grid predicate proof"}
    original, original_ratio = _rank(rows, baseline, "original")
    proved, proved_ratio = _rank(rows, baseline, "proved")
    evidence["original_choice"] = list(_key(original)) if original is not None and original_ratio >= RESEARCH_GATE else list(default)
    evidence["proved_choice"] = list(_key(proved)) if proved is not None and proved_ratio >= RESEARCH_GATE else list(default)
    if tuple(evidence["proved_choice"]) == default or evidence["original_choice"] == evidence["proved_choice"]:
        return None, evidence | {"reason": "predicate proof did not change an admitted choice"}
    initial, proposed = _time(baseline, "original"), _time(proved, "original")
    if initial is None or proposed is None:
        return None, evidence | {"reason": "original direction unavailable"}
    evidence["direction"] = dict(original=initial / proposed, proved=proved_ratio)
    if initial <= proposed:
        return None, evidence | {"reason": "original and proved layouts disagree on direction"}
    return proved, evidence | {"decision": POLICY,
                               "selected": {key: proved[key] for key in ("w", "t", "early", "normal")}}


def _score_copies(raw, modified, context, path, native, binding, stage, profile, grid, options, budget):
    from triton._C.libtriton import ir, passes

    models = {}
    for kind, text in (("original", raw), ("proved", modified)):
        path.write_text(text)
        module = ir.parse_mlir_module(str(path), context)
        module.context = context
        if not module.verify():
            raise ValueError("grid predicate scoring copy failed verification")
        if kind == "proved":
            cleanup = ir.pass_manager(context)
            passes.common.add_sccp(cleanup)
            passes.common.add_canonicalizer(cleanup)
            passes.common.add_cse(cleanup)
            passes.common.add_licm(cleanup)
            passes.common.add_cse(cleanup)
            cleanup.run(module, "wave-grid-predicate-score-only")
            if not module.verify():
                raise ValueError("cleaned grid predicate scoring copy failed verification")
        report = json.loads(native.score_early_layout(
            module, binding, stage, profile, grid,
            options.layout_analytic_allow_assumptions, task_budget=budget,
        ))
        models[kind] = {key: report.get(key) for key in (
            "failure", "predicted_kernel_time_ns", "critical_path_lower_bound_ns",
            "resource_demand_lower_bound_ns", "deployment_ineligible_reason", "deployment_ineligible_reasons",
        )}
        models[kind]["score_ir"] = digest(module.str_nodebug())
    return models


def choose(initial_warps, frozen_pool, options, grid, native, load_normal, temporary):
    """Score copies of retained ordinary TTGIR and return the untouched winner."""
    fallback = dict(policy=POLICY, decision="compiler-default")
    if options.arch != "gfx936" or not frozen_pool or not options.layout_execution_context:
        return None, fallback | {"reason": "grid predicate requires a bound gfx936 Wave pool"}

    from ..core.profiles import STAGE, unified_profile_set
    from ..core.budget import unified_task_budget

    profile = unified_profile_set(options.layout_analytic_profile, options.layout_analytic_comparison_profiles)[0]
    grid_points = math.prod(grid)
    limits = json.loads(profile)["hardware_profile"]["resources"]
    if len(grid) != 3 or not all(extent > 0 for extent in grid) or grid_points > limits["compute_units"]["value"]:
        return None, fallback | {"reason": "grid exceeds one CTA per available CU"}
    binding = json.loads(options.layout_execution_context)
    if tuple(binding["grid"]) != tuple(grid):
        return None, fallback | {"reason": "grid predicate binding differs from the launch"}
    default = initial_warps, 0
    candidates = [dict(w=int(width), t=row["trial"], early=row["early_sha256"], normal=row["normal_ttgir_sha256"])
                  for width, rows in frozen_pool.items() for row in rows if "trial" in row]
    candidates.sort(key=lambda row: (_key(row) != default, row["w"], row["t"]))
    if not candidates or _key(candidates[0]) != default:
        return None, fallback | {"reason": "missing retained default normal TTGIR"}
    path = Path(temporary) / "grid-predicate-score-copy.ttgir"
    budget = unified_task_budget(options.layout_analytic_unified_task_budget)
    scores = []
    collect_facts = execution_fact_mode(options)

    def normal(row):
        module, metadata = load_normal(row["w"], row["t"])
        if module is None or module.get_int_attr("ttg.num-warps") != row["w"]:
            raise ValueError("unavailable retained normal TTGIR for grid predicate")
        text = module.str_nodebug()
        abi = json.dumps(metadata.get("tensordesc_meta"), sort_keys=True, separators=(",", ":"))
        if digest(abi + "\n" + text) != row["normal"]:
            raise ValueError("retained normal TTGIR changed before grid predicate")
        return module, metadata, text

    for row in candidates:
        try:
            module, _, raw = normal(row)
        except (ValueError, RuntimeError, KeyError, IndexError) as error:
            if not collect_facts:
                raise
            scores.append(row | dict(proof=[], models={}, unavailable=str(error)))
            continue
        modified, proof = (specialize(raw, binding, collect_sites=True) if collect_facts
                           else specialize(raw, binding))
        if not proof:
            if _key(row) == default and not collect_facts:
                return None, fallback | {"reason": "no grid-proved predicate in default normal TTGIR"}
            continue
        record = row | dict(proof=proof)
        if collect_facts:
            record["execution_facts"] = _predicate_facts(
                row["normal"], options.layout_execution_context, grid, proof)
        try:
            models = _score_copies(raw, modified, module.context, path, native,
                                   options.layout_execution_context, STAGE, profile, grid, options, budget)
        except (ValueError, RuntimeError, KeyError, IndexError) as error:
            if not collect_facts:
                raise
            models = {}
            record["unavailable"] = str(error)
        scores.append(record | dict(models=models))
        if (_key(row) == default and not collect_facts
                and any(_time(scores[-1], kind) is None for kind in ("original", "proved"))):
            return None, fallback | {"reason": "default score unavailable in a predicate copy", "scores": scores}
    selected, evidence = choose_scores(scores, default)
    evidence.update(scores=scores, profile_sha256=digest(profile), binding_sha256=digest(options.layout_execution_context))
    if selected is None:
        return None, evidence
    module, metadata, _ = normal(selected)
    return (module, metadata), evidence

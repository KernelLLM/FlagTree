#!/usr/bin/env python3
"""CPU compiler-only cold/warm equivalence against a frozen complete TLE case.

The old selection is a validation fixture only, never a production prediction
or a timing label supplied to the model. All generated candidates are checked.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import time


def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def structural(row):
    return digest([row['plan']['specialization'],row['specification'],row['options'],
                   row.get('original_pipeline',False),row.get('late_pipeline',False)])


def records(directory):
    result={}
    for p in (directory/'plans').glob('*.json'):
        row=json.loads(p.read_text());result[p.stem]=structural(row)
    return result


def normalized(plans,keys):return [[(call,keys[value]) for call,value in p['assignments']] for p in plans]


def metadata(value):
    value=dict(value)
    for key in ('hash','layout_plan_id','layout_search_source_sha256'):value.pop(key,None)
    return value


def aliases(directory,keys):
    raw=json.loads((directory/'recipe-aliases.json').read_text())
    return {keys[k]:sorted(v) for k,v in raw.items()}


def prepare_round(graph,sources,directory,reference,cache,*,warm=False):
    from triton.backends.hcu.layout_search.candidates import CandidateCollection
    from triton.backends.hcu.layout_search.runtime import read_verified_variant,finalize_selected_binary
    from triton.backends.hcu.layout_search.prepared_cache import deployment_identity
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    start=time.monotonic();os.environ['HCU_LAYOUT_CACHE_DIR']=str(cache)
    directory.mkdir(parents=True,exist_ok=False)
    ref_report=json.loads((reference/'search/report.json').read_text())
    ref_keys=records(reference/'search/candidates');old_plans=ref_report['candidate_pool']['plans']
    old_order=normalized(old_plans,ref_keys);results={};artifacts={};compared=0
    with CandidateCollection(graph,sources,directory/'search/candidates') as collection:
        plans=list(collection.iter_operator_plans());generation=time.monotonic()-start
        keys=records(collection.directory)
        order=normalized([asdict(p) for p in plans],keys)
        if order!=old_order:raise AssertionError('Complete ordered operator candidate pool changed')
        if aliases(collection.directory,keys)!=aliases(reference/'search/candidates',ref_keys):raise AssertionError('Recipe aliases changed')
        old_by_structure={v:k for k,v in ref_keys.items()};new_by_structure={v:k for k,v in keys.items()}
        referenced=tuple(dict.fromkeys(v for p in plans for _,v in p.assignments));mandatory=set(dict(plans[0].assignments).values())
        lower_start=time.monotonic()
        def run(key,method):
            result=getattr(collection,method)(collection.variants[key].plan)
            return key,result
        def accept(pair):
            key,result=pair;results[key]=result
            if result['status']=='accepted':artifacts[key]=read_verified_variant(result['artifact_directory'],stage='ttgir' if warm else 'isa')
        for key in referenced:
            if key in mandatory:accept(run(key,'lower_executable'))
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures=[executor.submit(run,k,'lower_ttgir_for_model' if warm else 'lower_executable') for k in referenced if k not in mandatory]
            for future in as_completed(futures):accept(future.result())
        if warm:
            # A candidate without an actual ISA equivalence certificate has to
            # be resolved eagerly, just like the production exact-pool policy.
            unknown=[k for k in referenced if k in artifacts and artifacts[k].stage!='isa' and results[k].get('executable_certificate') is None]
            with ThreadPoolExecutor(max_workers=2) as executor:
                for future in as_completed([executor.submit(run,k,'lower_executable') for k in unknown]):
                    key,result=future.result();results[key]=result
                    if result['status']=='accepted':artifacts[key]=read_verified_variant(result['artifact_directory'])
                    else:artifacts.pop(key,None)
        lowering=time.monotonic()-lower_start
        ref_compiled=ref_report.get('lowering',{}).get('compiled_variants',{})
        if ref_compiled:
            accepted={keys[k] for k in artifacts};expected={ref_keys[k] for k in ref_compiled}
            if ref_report.get('comparison_scope','full')=='full' and accepted!=expected:raise AssertionError('Accepted/rejected kernel set changed: missing=%s extra=%s'%(len(expected-accepted),len(accepted-expected)))
            if not expected<=accepted:raise AssertionError('A reference executable was rejected')
            if not warm:
                for key,artifact in artifacts.items():
                    if old_by_structure[keys[key]] not in ref_compiled:continue
                    old=read_verified_variant(ref_compiled[old_by_structure[keys[key]]]['directory'])
                    for name in ('final.ttgir','kernel.llir','kernel.amdgcn'):
                        if hashlib.sha256((artifact.directory/name).read_bytes()).digest()!=hashlib.sha256((old.directory/name).read_bytes()).digest():
                            raise AssertionError('Compiler bytes changed: '+name+' structural='+keys[key])
                    if metadata(artifact.metadata)!=metadata(old.metadata):raise AssertionError('Compiler metadata changed')
                    compared+=1
        selected_id=ref_report.get('selection',{}).get('plan_id',old_plans[0]['id'])
        old_selected=next(p for p in old_plans if p['id']==selected_id)
        selected_structure=[(call,ref_keys[value]) for call,value in old_selected['assignments']]
        selected_plan=next(p for p in plans if [(call,keys[value]) for call,value in p.assignments]==selected_structure)
        ready_before_selection=sum(a.stage=='isa' for a in artifacts.values())
        selected={}
        for call,key in selected_plan.assignments:
            if key not in artifacts or artifacts[key].stage!='isa':
                result=collection.lower_executable(collection.variants[key].plan)
                if result['status']!='accepted':raise AssertionError('Fixture selection unavailable')
                artifacts[key]=read_verified_variant(result['artifact_directory'])
            selected[call]=artifacts[key]
        binaries={a.id:str(finalize_selected_binary(a.directory)) for a in selected.values()}
        case_selection={'graph_id':graph.id,'deployment_identity':deployment_identity(),
            'validation_kind':'frozen-fixture-compiler-byte-parity-not-a-new-model-prediction',
            'selection':{'plan_id':selected_plan.id,'status':'validation_fixture','reason':'Exact compiler byte parity fixture','unjudged_layouts':[]},
            'artifacts':{call:str(a.directory) for call,a in selected.items()}}
        (directory/'selected.json').write_text(json.dumps(case_selection,indent=2))
        (directory/'actual-operator-graph.json').write_text(json.dumps(asdict(graph),indent=2))
        for name in ('captured-sources.json','cold-ledger.json'):
            if (reference/name).is_file():shutil.copy2(reference/name,directory/name)
        (directory/'result.json').write_text(json.dumps({'status':'prepared','validation_kind':case_selection['validation_kind']}))
        stats={'constructor_count':sum(len(v.get('compiler_constructors',[])) for v in results.values()),
            'planning_hits':sum(bool(v.get('planning_cache_hit')) for v in results.values()),'cache_events':[]}
        for value in results.values():stats['cache_events'].extend(value.get('lowering_cache_events',[]))
        output={'passed':True,'warm':warm,'generation_seconds':generation,'candidate_lowering_seconds':lowering,
            'elapsed_seconds':time.monotonic()-start,'kernel_candidates':len(keys),'operator_candidates':len(plans),
            'accepted_kernels':len(artifacts),'rejected_kernels':len(referenced)-len(artifacts),'exact_compared_kernels':compared,'comparison_scope':ref_report.get('comparison_scope','full'),
            'ordered_structural_plan_sha256':digest(order),'recipe_aliases_sha256':digest(aliases(collection.directory,keys)),
            'selected_artifacts':case_selection['artifacts'],'binaries':binaries,'worker_stats':stats,
            'isa_ready_before_fixture_selection':ready_before_selection}
        (directory/'verification.json').write_text(json.dumps(output,indent=2))
        return output


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--shared-cache',type=Path);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    from triton.backends.hcu.layout_search.sources import KernelSource
    raw=json.loads((a.reference/'search/input.json').read_text());graph=operator_graph_from_dict(raw['graph']);sources={k:KernelSource(Path(v['ttir']),v['options']) for k,v in raw['sources'].items()}
    cache=a.shared_cache or a.output/'compiler-cache'
    cold=prepare_round(graph,sources,a.output/'cold',a.reference,cache,warm=False)
    warm=prepare_round(graph,sources,a.output/'warm',a.reference,cache,warm=True)
    result={'passed':True,'reference':str(a.reference),'cold':cold,'warm':warm}
    (a.output/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({'passed':True,'kernel_candidates':cold['kernel_candidates'],'operator_candidates':cold['operator_candidates'],
        'cold_seconds':cold['elapsed_seconds'],'warm_seconds':warm['elapsed_seconds'],'exact_compared_kernels':cold['exact_compared_kernels']}))


if __name__=='__main__':main()

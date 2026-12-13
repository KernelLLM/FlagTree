#!/usr/bin/env python3
"""Exact-program reuse for formal candidate validation; every case stays required.

Only TTIR bytes + parsed compiler options + topology group work. Reference
layouts/measurements never form the grouping key or enter candidate generation.
Different caller grids remain separate numerical/operator obligations.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from probe_inputs import source_record_options


def write(path, value):
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)


def group(request, output):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    backend=HIPBackend(GPUTarget('hip','gfx936',64));groups={};members={}
    for index,record in enumerate(request['cases']):
        raw=source_record_options(record)
        for wave in record['topologies']:
            options=dict(backend.parse_options(dict(raw,num_warps=wave)).__dict__)
            digest=hashlib.sha256(Path(record['ttir']).read_bytes()).hexdigest()
            key=(digest,json.dumps(options,sort_keys=True))
            if key not in groups:
                name='program-%04d'%len(groups)
                groups[key]={'id':name,'ttir':record['ttir'],'metadata':record['metadata'],
                    'options':options,'topologies':[wave],'references':{},'reference_ir':{}}
                members[name]=[]
            program=groups[key];labels={name:'case-%03d::%s'%(index,name)for name in record['references']}
            program['references'].update({labels[name]:path for name,path in record['references'].items()})
            program['reference_ir'].update({labels[name]:path for name,path in record.get('reference_ir',{}).items()})
            members[program['id']].append({'index':index,'record':record,'wave':wave,'labels':labels})
    write(output/'program-members.json',members)
    write(output/'grouped-request.json',{'cases':list(groups.values())})
    write(output/'request.json',request)
    return list(groups.values()),members


def project(program_row, members, output):
    directory=Path(program_row['output']);written=[]
    for member in members:
        record=member['record'];wave=member['wave'];work=output/('%03d-w%d'%(member['index'],wave))
        work.mkdir(exist_ok=True);entry=dict(program_row,id=record['id'],output=str(work))
        labels=member['labels'];reverse={value:key for key,value in labels.items()}
        if program_row['exit_code']==0:
            raw=json.loads((directory/'coverage.json').read_text());result=dict(raw)
            result.update(id=record['id'],reused_exact_program=str(directory),
                reference_anchor_matches={name:raw['reference_anchor_matches'][label]for name,label in labels.items()},
                references_lowered_and_preserved=sorted(reverse[name]for name in raw['references_lowered_and_preserved']if name in reverse))
            result['plans']=[]
            for source in raw['plans']:
                row=dict(source)
                row['reference_ownership_signatures_present_pre_lowering']=[reverse[name]for name in source.get('reference_ownership_signatures_present_pre_lowering',())if name in reverse]
                if 'lowering'in row:
                    row['lowering']=dict(row['lowering'])
                    row['lowering']['final_reference_anchor_matches']=[reverse[name]for name in source['lowering'].get('final_reference_anchor_matches',())if name in reverse]
                result['plans'].append(row)
            if raw.get('original_artifact'):
                result['original_artifact']=dict(raw['original_artifact'])
                result['original_artifact']['final_reference_anchor_matches']=[reverse[name]for name in raw['original_artifact'].get('final_reference_anchor_matches',())if name in reverse]
            write(work/'coverage.json',result)
            for name in ('domain.json','domain-index.json','catalog.json'):
                target=work/name
                if not target.exists():target.symlink_to((directory/name).resolve())
            entry.update({key:result[key]for key in ('unique_complete_plans','reference_anchor_matches','references_lowered_and_preserved','elapsed_seconds')})
        written.append(entry)
    return written


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-plans',type=int,default=1024);parser.add_argument('--timeout',type=int,default=3600)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    request=json.loads(args.request.read_text());programs,members=group(request,args.output)
    print(json.dumps({'logical_kernels':len(request['cases']),'topology_obligations':sum(len(row['topologies'])for row in request['cases']),
                      'exact_program_jobs':len(programs),'references_used_for_grouping':False}),flush=True)
    command=[sys.executable,'-B',str(Path(__file__).with_name('probe_domain_coverage.py')),
        '--request',str(args.output/'grouped-request.json'),'--output',str(args.output/'programs'),
        '--max-plans',str(args.max_plans),'--timeout',str(args.timeout),'--candidate-mode','--lower-matches','--require-reference-coverage']
    summaries=[];published=set()
    with (args.output/'programs.log').open('wb')as log:
        process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while True:
            path=args.output/'programs/summary.json'
            if path.exists():
                try:rows=json.loads(path.read_text())
                except json.JSONDecodeError:rows=[]
                for row in rows:
                    if row['id']in published:continue
                    summaries.extend(project(row,members[row['id']],args.output));published.add(row['id'])
                    write(args.output/'summary.json',summaries)
                    print(json.dumps({'completed_programs':len(published),'completed_topology_obligations':len(summaries),'last':row['id']}),flush=True)
            status=process.poll()
            if status is not None:break
            time.sleep(300)
    # Drain the final summary after process completion (it may have been
    # atomically replaced between the last read and poll).
    path=args.output/'programs/summary.json'
    if path.exists():
        for row in json.loads(path.read_text()):
            if row['id'] in published: continue
            summaries.extend(project(row,members[row['id']],args.output));published.add(row['id'])
        write(args.output/'summary.json',summaries)
    missing={}
    for record in request['cases']:
        reached=set()
        for row in summaries:
            if row['id']==record['id']and row['exit_code']==0:reached.update(row['references_lowered_and_preserved'])
        absent=set(record['references'])-reached
        if absent:missing[record['id']]=sorted(absent)
    write(args.output/'missing-references.json',missing)
    write(args.output/'grouped-final-status.json',{'process_exit_code':status,'program_jobs_completed':len(published),
        'required_program_jobs':len(programs),'missing_references':len(missing),'all_logical_cases_retained':True})
    return 1 if status or missing or len(published)!=len(programs)else 0


if __name__=='__main__':raise SystemExit(main())

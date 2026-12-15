#!/usr/bin/env python3
"""Compare every frozen native inference request with the indexed clone API."""
import argparse,json,time,gc
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from triton.backends.hcu.layout_search.candidate_worker import make_compiler
    from triton.backends.hcu.layout_search.contracts import identity
    from triton.backends.hcu.layout_search.discovery_records import unpack_discovery
    rows=[];count=0;legacy=0;indexed=0
    for q in sorted((a.reference/'search/candidates/workers').glob('task-*/request.json')):
        request=json.loads(q.read_text())
        if request['phase']!='discover':continue
        response=unpack_discovery(json.loads(q.with_name('response.json').read_text()));compiler=make_compiler(request)
        if compiler.inference_session is None:raise AssertionError('No indexed inference native API')
        before=compiler.planning.str()
        frozen=response['closure']['local_configurations'];cases=response['inference_requests']
        for fields,index in cases:
            start=time.monotonic();old=compiler.hcu.layout.infer(compiler.planning,*fields);legacy+=time.monotonic()-start
            start=time.monotonic();new=compiler.inference_session(*fields);indexed+=time.monotonic()-start
            if json.loads(old)!=json.loads(new) or json.loads(new)!=frozen[index]:raise AssertionError('Indexed transfer or SCF linkage changed')
            count+=1
        # A source mutation must not mutate the session's private clone/index.
        if compiler.planning.str()!=before:raise AssertionError('Inference mutated planning snapshot')
        if cases:
            retained=compiler.inference_session;fields,index=cases[0];del compiler;gc.collect()
            if json.loads(retained(*fields))!=frozen[index]:raise AssertionError('Session did not retain its module/context owner')
        rows.append({'task':str(q),'requests':len(cases)})
    result={'passed':True,'requests':count,'legacy_seconds':legacy,'indexed_seconds':indexed,'rows':rows}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='rows'}))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""CPU-only cancellation/reaping check using archived real IR, never GPU execution."""
import argparse,json,os,subprocess,time
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--graph',type=Path,required=True);p.add_argument('--request',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=7.)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    from triton.backends.hcu.layout_search.model_adapter import OperatorModelAdapter
    from triton.backends.hcu.layout_search.runtime import read_verified_variant
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    graph=operator_graph_from_dict(json.loads(a.graph.read_text()))
    old=json.loads(a.request.read_text());calls={c.id:c for c in graph.calls}
    order=[key for key in graph.schedule if key in calls];candidates={}
    for entry in old['candidates'][:2]:
        records=entry['layers']['isa']['kernels']
        candidates[entry['id']]={key:read_verified_variant(Path(record['amdgcn']).parent) for key,record in zip(order,records)}
    adapter=OperatorModelAdapter(model_jobs=2)
    request=adapter.export_request(graph,candidates,a.output/'model',origin='explicit_aot_graph')
    start=time.monotonic();timed_out=False
    try:adapter.predict_bounded(request,deadline=start+a.seconds,progress=a.output/'model/progress.json')
    except subprocess.TimeoutExpired:timed_out=True
    elapsed=time.monotonic()-start
    progress=json.loads((a.output/'model/progress.json').read_text())
    if not progress.get('scorer_pids'):raise AssertionError('Test did not reach actual independent scoring children')
    parent=progress['pid'];alive=[]
    # Only read other process metadata. The adapter itself may signal only its
    # freshly created model session; this verifier never kills an unrelated PID.
    for attempt in range(20):
        alive=[]
        for entry in Path('/proc').iterdir():
            if not entry.name.isdigit():continue
            try:
                fields=(entry/'stat').read_text().split(') ',1)[1].split()
                if int(fields[2])==parent and fields[0]!='Z':alive.append(int(entry.name))
            except (OSError,ValueError,IndexError):pass
        if not alive:break
        time.sleep(.1)
    result={'timed_out_as_expected':timed_out,'elapsed_seconds':elapsed,'deadline_seconds':a.seconds,
        'model_parent':parent,'observed_scorer_pids':progress['scorer_pids'],'remaining_live_group_pids':alive,
        'gpu_execution':False,'passed':timed_out and not alive and elapsed<a.seconds+10}
    (a.output/'result.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result))
    return 0 if result['passed'] else 1

if __name__=='__main__':raise SystemExit(main())

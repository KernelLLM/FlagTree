#!/usr/bin/env python3
"""TLE-only cold preparation, original-oracle validation and paired GPU-event timing.

Run this driver with explicit upstream/modified Python paths. The performance
phase loads the exact previously built binaries of BOTH compilers in one fresh
process; it never recompiles the upstream binary with the modified compiler.

For actual host fixtures use --fixture PATH --case NAME --output DIR. That
entry uses evaluate_operator's storage-safe, selected-only validation and serial
process receipts. The archived --suite phases remain explicit legacy probes.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback
from types import SimpleNamespace
from validate_candidate_witnesses import NumericalHarness,KernelProxy,functions_from_source,load_file

class SourceKernelProxy(KernelProxy):
    """Keep operator-local JIT attribute changes on the actual source function."""
    def __setattr__(self,name,value):
        if name in ('kernel','harness'):object.__setattr__(self,name,value)
        else:setattr(self.kernel,name,value)


OPS=('silu_and_mul_with_clamp','group_mm','conv2d','fused_marlin_moe_w8a16_int8',
     'fused_inv_rope_fp8_quant','rms_norm','mv','fp8_fp4_paged_mqa_logits')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp');temporary.write_text(json.dumps(value,indent=2,sort_keys=True,default=str));temporary.replace(path)


class BenchmarkHarness(NumericalHarness):
    def __init__(self,args,*,external=None):
        import torch,triton
        self.args=args;self.torch=torch;self.triton=triton;self.external=external
        self.output=args.output;self.output.mkdir(parents=True,exist_ok=True)
        self.operator='';self.case='';self.mode='original';self.reference='tle'
        self.calls=[];self.tensors={};self.storage={};self.controls=[];self.specs={};self.sources={}
        self._active={};self._captures={};self.modules={};self.artifacts={};self.results=[];self.selected={}
        self.bound_graph=None;self.bound_storage=None
        self.position=0;self.collect=True;self.compile_seconds=0.;self.export_seconds=0.;self.loaded_seconds=0.
        self.source_files={};self.workload=None;self.locals={}
        sys.path.insert(0,str(args.suite/'validation/tools'))
        from measurement import Workload
        self.namespace=dict(torch=torch,triton=triton,math=math,json=json,hashlib=hashlib,os=os,Path=Path,ROOT=args.suite,
            __checker_receipts=[],Workload=Workload,NEW={},OLD={},PROFILES={},BASE_KEYS={},OPT_KEYS={},
            ART=self.output/'numeric-ir',RESULT=self.output/'numeric-results',
            AUDIT=SimpleNamespace(extract=lambda _: {},compare=lambda *_:{}),profiles=lambda *_:{},
            __capture_numeric=self.capture,save_compiled=self.save_compiled)
        tools=args.suite/'validation/tools'
        self.phase4=functions_from_source(tools/'phase4_driver.py',['group_mm_case','conv2d_case','marlin_case'],dict(self.namespace),method=True,numeric=True)
        self.rms=functions_from_source(tools/'run_rms_norm.py',['execute_case'],dict(self.namespace),numeric=True)['execute_case']
        self.mv=functions_from_source(tools/'run_mv.py',['execute'],dict(self.namespace),numeric=True)['execute']
        self.clamp=functions_from_source(tools/'run_phase1.py',['inputs','reference'],dict(self.namespace))
        self.upper=functions_from_source(tools/'run_fp8_fp4_paged_mqa_logits.py',['inputs','original_preprocess','reference'],dict(self.namespace))
        self.phase2=load_file(tools/'phase2_workloads.py','benchmark_phase2_oracles_'+str(id(self)))
        self.clamp_checks=load_file(Path(__file__).with_name('validate_clamp_operator.py'),'benchmark_clamp_checks_'+str(id(self)))
        self.checker_identity=hashlib.sha256(json.dumps(self.namespace['__checker_receipts'],sort_keys=True).encode()).hexdigest()

    def module(self,operator,*,proxy=True):
        # Phase4's saved measurement closures must also dispatch through our
        # original-source proxy, not accidentally fall back to normal JIT.
        if operator not in self.modules:
            path=self.args.suite/operator/'tle_kernels.py'
            self.source_files[str(path)]=digest(path)
            self.modules[operator]=load_file(path,'benchmark_tle_'+operator.replace('/','_')+'_'+str(id(self)))
        original=self.modules[operator];harness=self
        class Proxy:
            def __getattr__(self,name):
                value=getattr(original,name)
                return SourceKernelProxy(value,harness) if hasattr(value,'signature') else value
        return Proxy()

    def capture(self,values):
        super().capture(values);self.locals=values
        jobs=values.get('calls',[])
        if jobs:
            if len(jobs)!=1:raise ValueError('TLE-only checker produced extra timing versions')
            self.workload=jobs[0]

    def _abi(self,text):
        from triton._C.libtriton import ir,hcu
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        context=ir.context();ir.load_dialects(context)
        backend=HIPBackend(GPUTarget('hip','gfx936',64));backend.load_dialects(context)
        path=self.output/'abi-input.ttir';path.write_text(text)
        module=ir.parse_mlir_module(str(path),context);module.context=context
        return json.loads(hcu.layout.arguments(module))

    def _native(self,abi,values,metadata):
        from triton.backends.hcu.layout_search.runtime import bind_exported_arguments
        from triton.tools.tensor_descriptor import TensorDescriptor
        from triton.backends.hcu.driver import make_tensordesc_arg
        expansions={};index=0;entries=metadata.get('tensordesc_meta') or []
        for name,value in values.items():
            if isinstance(value,TensorDescriptor):
                meta=entries[index] if entries else None;index+=1
                expansions[name]=lambda value,meta=meta:make_tensordesc_arg(value,(metadata['num_warps'],),meta)
        return bind_exported_arguments(abi,values,expansions=expansions)

    def _load_external(self,record):
        from triton.compiler.compiler import IRSource,CompiledKernel
        from triton._C.libtriton import ir
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        directory=Path(record['directory'])
        for name,expected in record['files'].items():
            if digest(directory/name)!=expected:raise ValueError('External compiler artifact changed: '+str(directory/name))
        context=ir.context();backend=HIPBackend(GPUTarget('hip','gfx936',64))
        source=IRSource(str(directory/'kernel.ttgir'),context,backend);source.module.context=context;source.context=context
        group={name:str(directory/name) for name in record['files'] if name!='kernel.ttir'}
        kernel=CompiledKernel(source,group,record['hash']);kernel._init_handles()
        return kernel,self._abi((directory/'kernel.ttir').read_text()),json.loads((directory/'kernel.json').read_text())

    def _loaded(self,index):
        if index not in self.artifacts:
            t=time.perf_counter()
            if self.external is not None:self.artifacts[index]=self._load_external(self.external[index])
            else:
                from triton.backends.hcu.layout_search.runtime import load_selected_variant,exported_variant_abi
                artifact=self.selected['call'+str(index)]
                self.artifacts[index]=(load_selected_variant(artifact.directory),exported_variant_abi(artifact.directory),artifact.metadata)
            self.loaded_seconds+=time.perf_counter()-t
        return self.artifacts[index]

    def launch(self,kernel,args,grid,kwargs,stage=None):
        while isinstance(kernel,KernelProxy):kernel=kernel.kernel
        names=set(kernel.signature.parameters)
        values=dict(kernel.signature.bind(*args,**{k:v for k,v in kwargs.items() if k in names}).arguments)
        for name,p in kernel.signature.parameters.items():
            if name not in values and p.default is not p.empty:values[name]=p.default
        actual_grid=tuple(grid(values) if callable(grid) else grid);actual_grid+=(1,)*(3-len(actual_grid))
        index=len(self.calls) if self.collect else self.position
        if self.external is not None or self.selected or not self.collect:
            compiled,abi,metadata=self._loaded(index)
            native=self._native(abi,values,metadata)
            if self.bound_graph is not None:
                from triton.backends.hcu.layout_search.operator import StorageBindings, validate_metadata
                if self.bound_storage is None:self.bound_storage=StorageBindings()
                call=self.bound_graph.calls[index]
                if actual_grid!=call.grid or len(native)!=len(call.arguments):raise ValueError('Prepared invocation grid/ABI differs')
                tensors={t.name:t for t in self.bound_graph.tensors};controls={c.name:c for c in self.bound_graph.controls}
                for binding in call.arguments:
                    value=native[binding.index]
                    if binding.tensor is not None:validate_metadata(tensors[binding.tensor],value,self.bound_storage,path=call.id+':'+str(binding.index))
                    elif binding.scalar is not None:
                        expected=controls[binding.scalar].value
                        if type(value) is not type(expected) or value!=expected:raise ValueError('Prepared scalar binding differs')
                    elif value is not None:raise ValueError('Prepared null pointer binding differs')
            self.position+=1
            compiled[actual_grid](*native)
            if self.collect:
                self.calls.append({'id':'call'+str(index),'kernel':kernel,'args':args,'grid':actual_grid,'kwargs':kwargs,'values':values})
            return compiled
        t=time.perf_counter();compiled=kernel.run(*args,grid=actual_grid,warmup=True,**kwargs);self.compile_seconds+=time.perf_counter()-t
        t=time.perf_counter();directory=self.output/'cold-artifacts'/('call'+str(index));directory.mkdir(parents=True)
        metadata=dict(compiled.metadata._asdict());metadata['hash']=compiled.hash
        target=metadata['target'];metadata['target']={'backend':target.backend,'arch':target.arch,'warp_size':target.warp_size}
        for name in ('ttir','ttgir','llir','amdgcn','hsaco'):
            value=compiled.asm[name];path=directory/('kernel.'+name)
            path.write_bytes(value) if isinstance(value,bytes) else path.write_text(value)
        write(directory/'kernel.json',metadata)
        row={'id':'call'+str(index),'kernel':kernel,'args':args,'grid':actual_grid,'kwargs':kwargs,'values':values,
            'directory':str(directory),'hash':compiled.hash,
            'files':{p.name:digest(p) for p in directory.iterdir() if p.is_file()}}
        if self.args.phase=='modified-capture':
            from triton.backends.hcu.layout_search.contracts import ArgumentBinding,ControlBinding,ControlOrigin,KernelCall
            from triton.backends.hcu.layout_search.sources import KernelSource
            from triton.backends.hcu.compiler import HIPBackend
            from triton.backends.compiler import GPUTarget
            abi=self._abi(compiled.asm['ttir']);native=self._native(abi,values,metadata);bindings=[];buffers=[]
            for i,value in enumerate(native):
                if isinstance(value,self.torch.Tensor):
                    spec=self.tensor(value);bindings.append(ArgumentBinding(i,tensor=spec.name));buffers.append(spec.name)
                elif value is None:bindings.append(ArgumentBinding(i,null_pointer=True))
                elif type(value) in (int,float,bool):
                    name=row['id']+':argument:'+str(i)
                    self.controls.append(ControlBinding(name,value,ControlOrigin.HOST_SCALAR,'actual-source-binding:'+name));bindings.append(ArgumentBinding(i,scalar=name))
                else:raise TypeError('Unsupported actual native ABI value: '+type(value).__name__)
            options=HIPBackend(GPUTarget('hip','gfx936',64)).parse_options({k:v for k,v in kwargs.items() if k not in names})
            source=KernelSource(directory/'kernel.ttir',dict(options.__dict__))
            row['call']=KernelCall(row['id'],digest(source.ttir),tuple(dict.fromkeys(buffers)),actual_grid,'actual TLE source launch',arguments=tuple(bindings))
            self.sources[row['id']]=source
        self.calls.append(row);self.export_seconds+=time.perf_counter()-t
        # Use the original TLE source launcher/descriptor codec for the oracle.
        return kernel.run(*args,grid=actual_grid,warmup=False,**kwargs)

    def execute_inv(self,case,index):
        invoke,reset,check,_,_=self.phase2.bind_inv(self._inv_data,case,self.module(self.operator)._fused_inv_rope_fp8_quant_per_head,'tle')
        reset();invoke();self.torch.cuda.synchronize();result=check()
        from measurement import Workload
        self.workload=Workload('tle',invoke,reset)
        return result

    def execute_clamp(self,case,index):
        result=super().execute_clamp(case,index)
        from measurement import Workload
        row=self.calls[0]
        self.workload=Workload('tle',lambda:self.launch(row['kernel'],row['args'],row['grid'],row['kwargs']))
        return result

    def execute_upper(self,case,index):
        # Keep the existing checker unchanged; remember its actual source inputs.
        original=self.upper['original_preprocess'];state={}
        def remember(data):state['data']=data;return original(data)
        self.upper['original_preprocess']=remember
        try:result=super().execute_upper(case,index)
        finally:self.upper['original_preprocess']=original
        data=state['data'];row=self.calls[0];out=self._captures['out'];base=list(row['args'])
        from measurement import Workload
        def invoke():
            work=original(data);out.fill_(data['fill'])
            params=list(base);params[:7]=[work['q'],work['kv'],work['scales'],data['weights'],work['table'],out,work['lens']]
            return self.launch(row['kernel'],tuple(params),row['grid'],row['kwargs'])
        self.workload=Workload('tle',invoke)
        return result

    def execute_rms_backward(self,case,index):
        result=super().execute_rms_backward(case,index)
        rows=list(self.calls);partial=self._captures['partial_dw'];dtype=self._captures['final_dw'].dtype
        from measurement import Workload
        def invoke():
            for row in rows:self.launch(row['kernel'],row['args'],row['grid'],row['kwargs'])
            return partial.sum(0,dtype=self.torch.float32).to(dtype)
        self.workload=Workload('tle',invoke)
        return result

    def replay(self,name):
        from measurement import Workload
        if self.workload is None:raise RuntimeError('Missing complete original timing closure')
        original=self.workload
        def invoke():
            self.position=0;self.bound_storage=None
            result=original.invoke()
            if self.position!=len(self.calls):raise ValueError('Incomplete timing callgraph')
            return result
        return Workload(name,invoke,original.reset)

    def snapshot_replay_state(self):
        """Keep semantic output/input evidence for post-timing validation."""
        if self.operator.endswith('fused_marlin_moe_w8a16_int8'):
            from phase4_marlin_workload import correctness
            output=self._captures['buffers']['output'];expected=self.locals['expected']
            originals=[(value,value.clone()) for value in self.locals['inputs']]
            def check():
                result=correctness(output,expected)
                for value,before in originals:
                    if not self.torch.equal(value.contiguous().reshape(-1).view(self.torch.uint8),before.contiguous().reshape(-1).view(self.torch.uint8)):
                        raise ValueError('Marlin modified an original input during timing')
                return result
            return check
        values={}
        def collect(value):
            if isinstance(value,self.torch.Tensor):values[id(value)]=value
            elif isinstance(value,dict):
                for child in value.values():collect(child)
            elif isinstance(value,(tuple,list)):
                for child in value:collect(child)
        for row in self.calls:collect(row['values'])
        collect(self._captures)
        snapshots=[(value,value.clone()) for value in values.values()]
        def check():
            for value,before in snapshots:
                if not self.torch.equal(value.contiguous().reshape(-1).view(self.torch.uint8),before.contiguous().reshape(-1).view(self.torch.uint8)):
                    raise ValueError('Source workload state is not repeatable after timed replay')
            return {'original_oracle_prechecked':True,'post_replay_tensors_bitwise_stable':len(snapshots)}
        return check

    def ledger(self):
        return [{k:row[k] for k in ('id','directory','hash','files')} for row in self.calls]


def case_id(case):
    return case['id'] if isinstance(case,dict) else '_'.join(map(str,case))


def choose(harness,operator,ordinal):
    jobs=[job for job in harness.jobs() if job[0].split('/')[-1]==operator]
    if ordinal<0 or ordinal>=len(jobs):raise ValueError('Case ordinal out of range')
    op,case,index,execute,_=jobs[ordinal];harness.operator=op;harness.case=case_id(case)
    if operator=='fused_inv_rope_fp8_quant':harness._inv_data=harness.phase2.make_inv(case,index)
    harness.torch.manual_seed(240000+index)
    return case,index,execute


def environment():
    import torch,triton
    return {'python':sys.executable,'torch':torch.__version__,'triton':triton.__version__,'triton_path':triton.__file__,
        'flags':{k:os.environ.get(k) for k in ('GLUON_OPTIMIZE','GLUON_PIPELINE','GLUON_BUFFEROPS','GLUON_PRESERVE_LAYOUTS','TRITON_CACHE_DIR')},
        'driver_sha256':digest(__file__),'device':torch.cuda.get_device_name(0),
        'device_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
        'device_compute_units':torch.cuda.get_device_properties(0).multi_processor_count,
        'device_arch':getattr(torch.cuda.get_device_properties(0),'gcnArchName',None)}


def main():
    if any(value == '--fixture' or value.startswith('--fixture=') for value in sys.argv[1:]):
        from evaluate_operator import main as evaluate_main
        return evaluate_main()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--phase',choices=('inventory','upstream','modified-capture','modified-prepare','modified-check','performance'),required=True)
    p.add_argument('--operator',choices=OPS);p.add_argument('--ordinal',type=int,default=0)
    p.add_argument('--case-root',type=Path);p.add_argument('--only',default='')
    p.add_argument('--wall-time',type=int,default=21600)
    group=p.add_mutually_exclusive_group();group.add_argument('--baseline-only',action='store_true');group.add_argument('--modified-only',action='store_true')
    args=p.parse_args();args.suite=args.suite.resolve();args.output=args.output.resolve()
    sys.path.insert(0,str(args.suite/'validation/tools'))
    args.output.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    result_path=args.output/'result.json'
    result=json.loads(result_path.read_text()) if result_path.is_file() else {}
    result.update(phase=args.phase,operator=args.operator,ordinal=args.ordinal,status='running')
    try:
        if args.phase=='inventory':
            h=BenchmarkHarness(args);rows=[];counts={}
            for op,case,index,_,_ in h.jobs():
                name=op.split('/')[-1];ordinal=counts.get(name,0);counts[name]=ordinal+1
                rows.append({'operator':name,'category':op.split('/')[0],'ordinal':ordinal,'case_id':case_id(case)})
            write(args.output/'inventory.json',{'cases':rows,'counts':counts,'total':len(rows)})
            print(json.dumps({'total':len(rows),'counts':counts}),flush=True);return 0
        if args.phase=='modified-prepare':
            from triton.backends.hcu.layout_search.search import OperatorSearch,SearchLimits,KernelSource
            from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
            graph=operator_graph_from_dict(json.loads((args.output/'actual-operator-graph.json').read_text()))
            data=json.loads((args.output/'captured-sources.json').read_text())
            sources={key:KernelSource(Path(value['ttir']),value['options']) for key,value in data.items()}
            t=time.perf_counter();bundle=OperatorSearch(limits=SearchLimits(wall_time_seconds=args.wall_time)).prepare(graph,sources,args.output/'search',origin='explicit_aot_graph')
            result['search_seconds']=time.perf_counter()-t;result['selection']=asdict(bundle.choice)
            result['cold_prepare_seconds']=result['cold_jit_seconds']+result['frontend_export_seconds']+result['graph_export_seconds']+result['search_seconds']
            from triton.backends.hcu.layout_search.prepared_cache import deployment_identity
            write(args.output/'selected.json',{'graph_id':graph.id,'deployment_identity':deployment_identity(),'selection':asdict(bundle.choice),'artifacts':{key:str(a.directory) for key,a in bundle.artifacts.items()}})
            result['status']='prepared'
        elif args.phase in ('upstream','modified-capture'):
            result['environment']=environment();write(result_path,result)
            h=BenchmarkHarness(args);case,index,execute=choose(h,args.operator,args.ordinal)
            result['case_id']=case_id(case);t=time.perf_counter();result['capture_checker']=execute(case,index)
            h.torch.cuda.synchronize();result['cold_original_first_call_seconds']=time.perf_counter()-t
            result['kernel_occurrences']=len(h.calls);result['source_files']=h.source_files
            result['checker_receipts']=h.namespace['__checker_receipts'];result['cold_jit_seconds']=h.compile_seconds
            result['frontend_export_seconds']=h.export_seconds;write(args.output/'cold-ledger.json',h.ledger())
            if args.phase=='modified-capture':
                t=time.perf_counter();graph=h.graph();result['graph_export_seconds']=time.perf_counter()-t
                write(args.output/'actual-operator-graph.json',asdict(graph))
                write(args.output/'captured-sources.json',{k:{'ttir':str(v.ttir),'options':v.options} for k,v in h.sources.items()})
                result['status']='captured'
            else:
                result['cold_prepare_seconds']=h.compile_seconds;result['status']='passed'
        elif args.phase=='modified-check':
            from triton.backends.hcu.layout_search.runtime import read_verified_variant
            selection=json.loads((args.output/'selected.json').read_text());h=BenchmarkHarness(args)
            from triton.backends.hcu.layout_search.prepared_cache import deployment_identity
            from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
            if selection['deployment_identity']!=deployment_identity():raise ValueError('Prepared deployment identity changed')
            h.selected={key:read_verified_variant(path) for key,path in selection['artifacts'].items()}
            h.bound_graph=operator_graph_from_dict(json.loads((args.output/'actual-operator-graph.json').read_text()))
            case,index,execute=choose(h,args.operator,args.ordinal)
            result['selected_checker']=execute(case,index);h.torch.cuda.synchronize()
            if len(h.calls)!=len(h.selected):raise ValueError('Selected checker omitted kernel occurrences')
            result['selected_load_seconds']=h.loaded_seconds;result['status']='passed'
        else:
            from triton.backends.hcu.layout_search.runtime import read_verified_variant
            from measurement import measure
            root=args.case_root;upstream=[] if args.modified_only else json.loads((root/'upstream/cold-ledger.json').read_text())
            artifacts={}
            if not args.baseline_only:
                selected=json.loads((root/'modified/selected.json').read_text())
                from triton.backends.hcu.layout_search.prepared_cache import deployment_identity
                if selected['deployment_identity']!=deployment_identity():raise ValueError('Prepared deployment identity changed')
                artifacts={key:read_verified_variant(path) for key,path in selected['artifacts'].items()}
            workloads=[];holders=[];postchecks={}
            for name in (('upstream',) if args.baseline_only else ('modified',) if args.modified_only else ('upstream','modified')):
                child=SimpleNamespace(**vars(args));child.output=args.output/name
                h=BenchmarkHarness(child,external=upstream if name=='upstream' else None)
                if name=='modified':
                    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
                    h.selected=artifacts
                    h.bound_graph=operator_graph_from_dict(json.loads((root/'modified/actual-operator-graph.json').read_text()))
                case,index,execute=choose(h,args.operator,args.ordinal)
                t=time.perf_counter();checks=execute(case,index);h.torch.cuda.synchronize()
                result[name]={'correctness':checks,'warm_setup_seconds':time.perf_counter()-t,'binary_load_seconds':h.loaded_seconds,'triton_kernel_compilations':0,'model_calls':0,'cpu_launcher_setup_in_warm_setup':True}
                postchecks[name]=h.snapshot_replay_state()
                h.collect=False;h.position=0;workloads.append(h.replay(name));holders.append(h)
            result['performance']=measure(workloads)
            result['post_timing_checks']={name:check() for name,check in postchecks.items()}
            if not args.baseline_only and not args.modified_only:result['speedup']=result['performance']['upstream']['pooled']['median_us']/result['performance']['modified']['pooled']['median_us']
            result['status']='passed';result['exact_upstream_binary_reused']=True
            result['gpu_scope']='complete original GPU workload; CPU scalar decisions and allocation wall time excluded from replay'
        result['elapsed_seconds']=time.perf_counter()-start;write(result_path,result)
        print(json.dumps({k:result[k] for k in ('phase','operator','ordinal','status','cold_prepare_seconds','speedup') if k in result}),flush=True);return 0
    except Exception:
        result.update(status='failed',traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-start)
        write(result_path,result);print(result['traceback'][-4000:],flush=True);return 1

if __name__=='__main__':raise SystemExit(main())

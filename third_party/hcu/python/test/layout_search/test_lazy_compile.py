import copy
import hashlib
import importlib
import itertools
import json
from pathlib import Path
import random
import socket
import tempfile
from types import SimpleNamespace
import unittest
from concurrent.futures import Future
from unittest.mock import patch
from _support import PACKAGE_NAME,load_package,selection_evidence
load_package()
c=importlib.import_module(PACKAGE_NAME+'.contracts')
engine=importlib.import_module(PACKAGE_NAME+'.compiler')
runtime=importlib.import_module(PACKAGE_NAME+'.runtime')
search=importlib.import_module(PACKAGE_NAME+'.search')
adapter=importlib.import_module(PACKAGE_NAME+'.model_adapter')
worker=importlib.import_module(PACKAGE_NAME+'.model_worker')
from test_model_boundary import select,request,good,bad


class ToyCollection:
    def __init__(self,graph,sources,directory,limits,*,deadline=None,fail=None):
        self.graph,self.directory=graph,Path(directory);self.directory.mkdir(parents=True)
        self.fail=fail
        source=next(iter(sources.values()));self.plans=[];self.tags={};self.variants={}
        for tag in range(3):
            plan=c.KernelPlan(graph.calls[0].specialization,'catalog',c.Topology(4),
                (c.PortChoice('op0',('#'+str(tag),),('#'+str(tag),)),),('op0',),compilation_identity='strong')
            self.plans.append(plan);self.tags[plan.id]=tag;self.variants[plan.id]=SimpleNamespace(plan=plan,source=source)
        self.originals={source.id:SimpleNamespace(plan=self.plans[0])}
        self.report = dict(enumeration_exhausted=True, discovery_complete=True, policy_complete=True,
                           native_verification_complete=True, final_layout_verification_complete=True)
        self.full=[];self.ttgir=[];self.closed=False

    def iter_operator_plans(self):
        for values in itertools.product(self.plans,repeat=len(self.graph.calls)):
            yield c.OperatorPlan(self.graph.id,tuple((call.id,plan.id) for call,plan in zip(self.graph.calls,values)))

    def _metadata(self,plan):
        return {'arch':'gfx936','warp_size':64,'num_warps':4,'name':'entry','hash':plan.id,
                'layout_plan_id':plan.id,'layout_search_source_sha256':plan.specialization}

    def _artifact(self,plan,full):
        directory=self.directory/'artifacts'/('isa' if full else 'ttgir')/plan.id
        directory.mkdir(parents=True,exist_ok=True)
        files={'final.ttgir':'module { // variant '+str(self.tags[plan.id])+'\n}','compiler-metadata.json':json.dumps(self._metadata(plan)),
               'lowered-certificate.json':json.dumps({'passed':True}),'kernel-abi.json':'[]'}
        if full:files.update({'kernel.llir':'actual LLVM '+str(self.tags[plan.id]),'kernel.amdgcn':'actual GCN '+str(self.tags[plan.id])})
        if full:
            origin=self.directory/'artifacts'/'ttgir'/plan.id
            if origin.is_dir():files['ttgir-origin.json']=json.dumps({'directory':str(origin)})
        for name,data in files.items():(directory/name).write_text(data)
        (directory/'manifest.json').write_text(json.dumps({'schema':'hcu-variant-artifact.v1',
            'status':'complete' if full else 'ttgir_ready','variant_id':plan.id,'compilation_identity':'strong',
            'files':{name:engine.file_sha256(directory/name) for name in files}}))
        return directory

    def lower_executable(self,plan):
        self.full.append(self.tags[plan.id])
        if self.tags[plan.id]==self.fail:return {'status':'rejected','reason':'native codegen failure'}
        return {'status':'accepted','artifact_directory':str(self._artifact(plan,True))}

    def lower_ttgir_for_model(self,plan):
        self.ttgir.append(self.tags[plan.id])
        return {'status':'accepted','artifact_directory':str(self._artifact(plan,False)),'artifact_stage':'ttgir'}

    def close(self):self.closed=True


class ToyModel:
    def __init__(self):
        self.initial_stages = []

    def export_request(self, graph, candidates, directory, **options):
        Path(directory).mkdir(parents=True)
        self.initial_stages = [a.stage for mapping in candidates.values() for a in mapping.values()]
        return candidates

    def predict_bounded(self, candidates, *, deadline, progress):
        selected = list(candidates)[-1]
        return {'schema':'ttgir-selection.v1', 'selection_strategy':'independent-score',
                'candidate_count':len(candidates), 'selected_candidate':selected,
                'best_candidate_set':[selected], 'unjudged_layouts':{},
                **selection_evidence(selected, [selected], candidates)}


class LazySearchTests(unittest.TestCase):
    def fixture(self,root,**options):
        path=root/'source.ttir';path.write_text('actual TTIR')
        graph=c.OperatorGraph('entry',tuple(c.KernelCall(name,engine.file_sha256(path),(),(1,1,1),'metadata') for name in ('a','b')),(),('a','b'),())
        sources={call.id:search.KernelSource(path,{}) for call in graph.calls};collections=[]
        def factory(*args,**kwargs):
            value=ToyCollection(*args,**kwargs,**options);collections.append(value);return value
        return graph,sources,collections,factory

    def test_ttgir_does_not_materialize_unselected_executables(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);graph,sources,collections,factory=self.fixture(root);model=ToyModel()
            bundle=search.OperatorSearch(collection_factory=factory,model=model).prepare(graph,sources,root/'run',finalize=False)
            collection=collections[0];report=json.loads(bundle.report_path.read_text())
            self.assertEqual(collection.full,[2]);self.assertEqual(sorted(collection.ttgir),[0,1,2])
            self.assertEqual(bundle.choice.status,'selected');self.assertTrue(collection.closed)
            self.assertNotIn('requested_model_cohorts', report['isa_materialization'])
            self.assertEqual(report['lowering']['compiled_variants'][collection.plans[1].id]['stage'],'ttgir')


    def test_unknown_equivalence_keeps_cold_ttgir_candidates_distinct(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);graph,sources,collections,factory=self.fixture(root)
            bundle=search.OperatorSearch(collection_factory=factory,model=ToyModel()).prepare(graph,sources,root/'run',finalize=False)
            report=json.loads(bundle.report_path.read_text())
            self.assertEqual(collections[0].full,[2])
            self.assertEqual(report['lowering']['model_candidate_count'],9)


    def test_codegen_failure_eliminates_all_dependent_plans(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);graph,sources,collections,factory=self.fixture(root,fail=2)
            bundle=search.OperatorSearch(collection_factory=factory,compile_mode='all-candidates').prepare(graph,sources,root/'run',finalize=False)
            report=json.loads(bundle.report_path.read_text())
            self.assertEqual(len(report['lowering']['rejected_complete_plans']),5)
            self.assertEqual(report['lowering']['model_candidate_count'],4)

    def test_late_native_failure_still_commits_complete_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);graph,sources,collections,factory=self.fixture(root,fail=2)
            bundle=search.OperatorSearch(collection_factory=factory,model=ToyModel()).prepare(graph,sources,root/'run',finalize=False)
            report=json.loads(bundle.report_path.read_text())
            self.assertEqual(report['status'],'committed')
            self.assertEqual(report['lowering']['rejected_complete_plans'],[])
            self.assertTrue(report['lowering']['failures'])
            self.assertTrue(any(a['stage']=='ttgir' for a in report['lowering']['compiled_variants'].values()))
            self.assertTrue(all(a.id==collections[0].plans[0].id for a in bundle.artifacts.values()))


class ExportReuseTests(unittest.TestCase):
    def test_search_snapshot_reuses_verified_abi_and_rechecks_mutation(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            graph,sources,_,factory=LazySearchTests().fixture(root)
            collection=factory(graph,sources,root/'collection',None)
            path=collection._artifact(collection.plans[0],True)
            snapshot=importlib.import_module(PACKAGE_NAME+'.export_snapshot')
            value=snapshot.ExportSnapshot()
            with patch.object(snapshot,'acquire_variant',wraps=snapshot.acquire_variant) as verify:
                first=value.acquire(path)
                self.assertIs(first,value.acquire(path))
                self.assertEqual(verify.call_count,1)
            import os
            os.link(path/'final.ttgir',root/'shared.ttgir')
            self.assertIs(first,value.acquire(path))
            (path/'final.ttgir').write_text('another kernel')
            with self.assertRaises(c.ContractError):value.acquire(path)

    def test_shared_artifact_verified_once_and_shared_caller_written_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'source.ttir';path.write_text('source')
            graph=c.OperatorGraph('entry',(c.KernelCall('a',engine.file_sha256(path),(),(1,1,1),'metadata'),),(),('a',),())
            source=search.KernelSource(path,{})
            collection=ToyCollection(graph,{'a':source},root/'collection',None)
            artifacts=[runtime.read_verified_variant(collection._artifact(plan,True)) for plan in collection.plans]
            snapshot=importlib.import_module(PACKAGE_NAME+'.export_snapshot')
            with patch.object(snapshot,'acquire_variant',wraps=snapshot.acquire_variant) as verify:
                result=adapter.OperatorModelAdapter().export_request(graph,{str(i):{'a':a} for i,a in enumerate(artifacts)},root/'model')
            self.assertEqual(verify.call_count,3)
            self.assertEqual(len(list((root/'model').glob('*.caller.json'))),1)
            self.assertEqual(len(result['candidates']),3)
            self.assertEqual(len(result['read_contract']),6)


    def test_contract_normalizes_paths_like_the_source_firewall(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root/'child').mkdir()
            path = root/'kernel.ttgir'
            path.write_text('module {}')
            raw = str(root/'child'/'..'/'kernel.ttgir')
            request = {'candidates':[{'id':'a','ttgir':{'kernels':[{'ttgir':str(path)}]}}],
                       'read_contract':{raw:engine.file_sha256(path)}}
            payload = adapter.prepared_ttgir_payloads(request)['a']
            self.assertEqual(payload['contract'], {str(path.resolve()):engine.file_sha256(path)})

    def test_snapshot_rechecks_content_even_if_stat_tokens_are_spoofed(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);path=root/'source.ttir';path.write_text('source')
            graph=c.OperatorGraph('entry',(c.KernelCall('a',engine.file_sha256(path),(),(1,1,1),'metadata'),),(),('a',),())
            collection=ToyCollection(graph,{'a':search.KernelSource(path,{})},root/'collection',None)
            a=runtime.read_verified_variant(collection._artifact(collection.plans[0],True))
            snapshot=importlib.import_module(PACKAGE_NAME+'.export_snapshot');value=snapshot.ExportSnapshot({'x':{'a':a}})
            original_token=snapshot.token;tokens=dict(value.tokens)
            (a.directory/'kernel.amdgcn').write_text('different actual code')
            with patch.object(snapshot,'token',side_effect=lambda p:tokens.get(Path(p),original_token(p))):
                with self.assertRaises(c.ContractError):value.check(full=True)


if __name__=='__main__':unittest.main()

"""Integration contracts for cold search, official reuse and baseline eligibility."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import test_lazy_compile as lazy
search=lazy.search


class PipelineEfficiencyTests(unittest.TestCase):
    def retained_fixture(self,root):
        import shutil
        graph,sources,collections,factory=lazy.LazySearchTests().fixture(root)
        official=next(iter(sources.values())).ttir.parent/'official'
        def retained_factory(*args,**kwargs):
            collection=factory(*args,**kwargs);baseline=collection.plans[0]
            shutil.copytree(collection._artifact(baseline,True),official)
            binary=official/'kernel.hsaco';binary.write_bytes(b'retained ordinary JIT binary')
            (official/'binary-manifest.json').write_text(json.dumps({
                'variant_id':baseline.id,'sha256':search.file_sha256(binary)}))
            return collection
        return graph,sources,collections,retained_factory,official

    def test_candidate_budget_before_first_plan_retains_official_without_a_catalogue(self):
        for catalogue_ready in (False,True):
            with self.subTest(catalogue_ready=catalogue_ready),tempfile.TemporaryDirectory() as directory:
                root=Path(directory)
                graph,sources,collections,factory,official=self.retained_fixture(root)
                def interrupted_factory(*args,**kwargs):
                    collection=factory(*args,**kwargs)
                    if not catalogue_ready:collection.originals.clear()
                    def interrupted():
                        yield from ()
                        raise search.CandidateBudgetExceeded('discovery stopped before the first complete plan')
                    collection.iter_operator_plans=interrupted
                    return collection
                bundle=search.OperatorSearch(collection_factory=interrupted_factory,model=lazy.ToyModel()).prepare(
                    graph,sources,root/'run',finalize=False)
                self.assertEqual(bundle.choice.status,'fallback_search')
                self.assertEqual({artifact.directory for artifact in bundle.artifacts.values()},{official})
                report=json.loads(bundle.report_path.read_text())
                self.assertEqual(report['optimization_error']['type'],'CandidateBudgetExceeded')
                self.assertGreaterEqual(report['timings_seconds']['candidate_generation'],0)
                self.assertTrue(collections[0].closed)

    def test_native_future_timeout_retains_the_verified_official_binary(self):
        from concurrent.futures import TimeoutError as FutureTimeoutError
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            graph,sources,collections,retained_factory,official=self.retained_fixture(root)
            with patch('concurrent.futures.as_completed',side_effect=FutureTimeoutError('native pool expired')):
                bundle=search.OperatorSearch(collection_factory=retained_factory,model=lazy.ToyModel()).prepare(
                    graph,sources,root/'run',finalize=True)
            self.assertEqual(bundle.choice.status,'fallback_preflight')
            self.assertEqual({artifact.directory for artifact in bundle.artifacts.values()},{official})
            self.assertEqual(set(bundle.binaries.values()),{official/'kernel.hsaco'})
            self.assertTrue(collections[0].closed)

    def test_preflight_expiry_cannot_spend_the_finalization_reserve_on_export(self):
        from unittest.mock import patch
        now=[1000.]
        with tempfile.TemporaryDirectory() as directory,patch.object(search.time,'monotonic',side_effect=lambda:now[0]):
            root=Path(directory)
            graph,sources,collections,factory,official=self.retained_fixture(root)
            factory(graph,sources,root/'seed',search.SearchLimits())
            class Model(lazy.ToyModel):
                exported=False
                def baseline_preflight(self,*args,**kwargs):
                    now[0]=kwargs['deadline']+1
                    raise TimeoutError('preflight used its search budget')
                def export_request(self,*args,**kwargs):
                    self.exported=True
                    return super().export_request(*args,**kwargs)
            model=Model()
            bundle=search.OperatorSearch(collection_factory=factory,model=model,
                limits=search.SearchLimits(wall_time_seconds=100)).prepare(graph,sources,root/'run',finalize=False)
            self.assertFalse(model.exported)
            self.assertEqual(bundle.choice.status,'fallback_search')
            self.assertEqual(len(collections),1)
            self.assertEqual(collections[0].full,[])

    def test_model_export_and_scoring_share_the_search_deadline(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory,patch.object(search.time,'monotonic',return_value=1000.):
            root=Path(directory)
            graph,sources,collections,factory=lazy.LazySearchTests().fixture(root)
            class Model(lazy.ToyModel):
                def __init__(self):super().__init__();self.export_deadlines=[]
                def export_request(self,*args,**kwargs):
                    self.export_deadlines.append(kwargs['deadline'])
                    return super().export_request(*args,**kwargs)
            model=Model()
            bundle=search.OperatorSearch(collection_factory=factory,model=model,
                limits=search.SearchLimits(wall_time_seconds=100)).prepare(graph,sources,root/'run',finalize=False)
            self.assertEqual(bundle.choice.status,'selected')
            self.assertEqual(model.export_deadlines,[1075.])

    def test_definitely_unscorable_baseline_skips_discretionary_isa(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            graph,sources,collections,factory,official=self.retained_fixture(root)
            factory(graph,sources,root/'seed',search.SearchLimits())
            class Model(lazy.ToyModel):
                def baseline_preflight(self,*args,**kwargs):return {'known_unscorable':True}
                def predict_bounded(self,*args,**kwargs):raise AssertionError('unusable nonbaseline ranking ran')
            bundle=search.OperatorSearch(collection_factory=factory,model=Model()).prepare(
                graph,sources,root/'run',finalize=False)
            self.assertEqual(bundle.choice.status,'fallback_baseline_unjudged')
            self.assertEqual(len(collections),1)
            self.assertEqual(collections[0].full,[])
            self.assertEqual(collections[0].ttgir,[])

    def test_incomplete_baseline_stops_before_discovery_without_claiming_unscorable(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);graph,sources,collections,factory,official=self.retained_fixture(root)
            factory(graph,sources,root/'seed',search.SearchLimits())
            class Model(lazy.ToyModel):
                def baseline_preflight(self,*args,**kwargs):
                    return {'known_unscorable':False,'reference_available':False}
                def predict_bounded(self,*args,**kwargs):raise AssertionError('unadoptable pool was scored')
            bundle=search.OperatorSearch(collection_factory=factory,model=Model()).prepare(graph,sources,root/'run',finalize=False)
            self.assertEqual(bundle.choice.status,'fallback_baseline_incomplete')
            self.assertEqual(len(collections),1)
            report=json.loads(bundle.report_path.read_text())
            self.assertFalse(report['baseline_preflight']['known_unscorable'])

    def test_baseline_preflight_does_not_treat_timeout_as_inapplicability(self):
        from _support import PACKAGE_NAME
        from unittest.mock import patch
        import importlib,time
        adapter=importlib.import_module(PACKAGE_NAME+'.model_adapter')
        for status in ['completed','timed_out','failed']:
            with self.subTest(status=status),tempfile.TemporaryDirectory() as directory:
                model=adapter.OperatorModelAdapter()
                disposition={'status':'unscorable'}
                prediction={'candidate_dispositions':{'baseline':disposition},
                            'candidate_scores':{'baseline':{'status':'unscorable','execution_status':status}}}
                with patch.object(model,'export_request',return_value={}),patch.object(model,'predict_bounded',return_value=prediction):
                    result=model.baseline_preflight(SimpleNamespace(id='graph'),'baseline',{},directory,
                        deadline=time.monotonic()+10,origin='explicit_aot_graph')
                self.assertEqual(result['known_unscorable'],status=='completed')


    def test_baseline_reuse_keeps_attested_ttgir_and_graph_identity(self):
        from unittest.mock import patch
        from _support import PACKAGE_NAME
        import importlib,time
        adapter=importlib.import_module(PACKAGE_NAME+'.model_adapter')
        runtime=importlib.import_module(PACKAGE_NAME+'.runtime')
        contracts=importlib.import_module(PACKAGE_NAME+'.contracts')
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            graph,sources,_,factory=lazy.LazySearchTests().fixture(root)
            collection=factory(graph,sources,root/'collection',search.SearchLimits())
            baseline=runtime.read_verified_variant(collection._artifact(collection.plans[0],True))
            other=runtime.read_verified_variant(collection._artifact(collection.plans[1],False),stage='ttgir')
            mapping={call.id:baseline for call in graph.calls}
            model=adapter.OperatorModelAdapter()
            prediction={'candidate_dispositions':{'b0':{'status':'scored'}},'selected_candidate':'b0'}
            with patch.object(model,'predict_bounded',return_value=prediction):
                model.baseline_preflight(graph,'b0',mapping,root/'baseline',
                    deadline=time.monotonic()+60,origin='explicit_aot_graph')
            request=model.export_request(graph,{'baseline':mapping,'other':{call.id:other for call in graph.calls}},
                root/'complete')
            self.assertEqual(Path(request['candidates'][0]['ttgir']['upper_ir']).parent, root/'baseline')
            self.assertEqual(Path(request['candidates'][1]['ttgir']['upper_ir']).parent, root/'complete')
            self.assertEqual(set(adapter.prepared_ttgir_payloads(request)), {'baseline', 'other'})
            self.assertFalse(any(p.endswith(('.llir', '.amdgcn')) for p in request['read_contract']))
            different=contracts.OperatorGraph('different host',graph.calls,graph.fixed_effects,graph.schedule,graph.tensors,graph.controls)
            changed=model.export_request(different,{'baseline':mapping},root/'changed')
            self.assertEqual(Path(changed['candidates'][0]['ttgir']['upper_ir']).parent,root/'changed')


    def test_official_product_reuses_the_same_artifact_and_binary_contract(self):
        from dataclasses import dataclass
        from _support import PACKAGE_NAME
        import importlib
        frontend=importlib.import_module(PACKAGE_NAME+'.frontend')
        runtime=importlib.import_module(PACKAGE_NAME+'.runtime')
        @dataclass
        class Target:
            backend:str='hip'
            arch:str='gfx936'
            warp_size:int=64
        target=Target()
        metadata={'target':target,'name':'entry','arch':'gfx936','warp_size':64,'num_warps':4}
        kernel=SimpleNamespace(hash='official-compile',metadata=SimpleNamespace(
            target=target,_asdict=lambda:metadata),asm={'ttgir':'module {}','llir':'actual LLVM',
            'amdgcn':'actual ISA','hsaco':b'actual binary'})
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'official'
            frontend.export_official_variant(kernel,root,'source',[])
            artifact=runtime.read_verified_variant(root)
            self.assertEqual(artifact.metadata['layout_search_source_sha256'],'source')
            self.assertEqual((root/'kernel.amdgcn').read_text(),'actual ISA')
            manifest=json.loads((root/'binary-manifest.json').read_text())
            self.assertEqual(manifest['variant_id'],artifact.id)
            self.assertEqual(manifest['sha256'],frontend.file_sha256(root/'kernel.hsaco'))
            import time
            candidates = importlib.import_module(PACKAGE_NAME + '.candidates')
            with candidates.CandidateWorkers(time.monotonic() + 10, root / 'unused', worker_count=1) as workers:
                self.assertEqual(runtime.finalize_selected_binary(root, workers=workers), root / 'kernel.hsaco')
                (root / 'kernel.hsaco').write_bytes(b'tampered')
                with self.assertRaises(frontend.ContractError):
                    runtime.finalize_selected_binary(root, workers=workers)
                self.assertEqual(workers.ordinal, 0)
                self.assertIsNone(workers.pool)

    def test_live_selection_does_not_require_or_insert_b0(self):
        class Model(lazy.ToyModel):


            def predict_bounded(self,candidates,**kwargs):
                self.ids = list(candidates)
                return super().predict_bounded(candidates,**kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            graph,sources,collections,factory,official=self.retained_fixture(root)
            factory(graph,sources,root/'seed',search.SearchLimits())
            def no_b0(*args,**kwargs):
                collection=lazy.ToyCollection(*args,**kwargs)
                plan=tuple(collection.iter_operator_plans())[-1]
                collection.iter_operator_plans=lambda: (candidate for candidate in (plan,))
                collection.originals.clear()
                return collection

            model=Model()
            bundle=search.OperatorSearch(collection_factory=no_b0,model=model).prepare(
                graph,sources,root/'run',origin='compiler_region',finalize=False)
            report=json.loads(bundle.report_path.read_text())
            self.assertEqual(bundle.choice.status,'selected')
            self.assertEqual([bundle.choice.plan_id],model.ids)
            self.assertEqual([p['id'] for p in report['candidate_pool']['plans']],model.ids)
            self.assertTrue(report['baseline_preflight']['reference_available'])
            self.assertEqual(report['baseline_preflight']['comparability_key'], 'test-domain')
            self.assertNotIn('model_mode',report)
            self.assertEqual(set(report['model_selection']['layouts']),{'a','b'})

    def test_live_unavailable_reference_never_constructs_a_pool(self):
        for state in ('completed', 'timed_out', 'failed'):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                graph, sources, calls, seed, _ = self.retained_fixture(root)
                seed(graph, sources, root/'seed', search.SearchLimits())

                class Model(lazy.ToyModel):
                    def predict_bounded(self, candidates, **kwargs):
                        key, = candidates
                        return {'candidate_scores': {key: {'status': 'unscorable', 'execution_status': state}}}

                def unexpected(*args, **kwargs):
                    self.fail('Planning ran without a valid official score')

                bundle = search.OperatorSearch(collection_factory=unexpected, model=Model()).prepare(
                    graph, sources, root/'search', origin='compiler_region')
                report = json.loads(bundle.report_path.read_text())
                self.assertNotIn('candidate_pool', report)
                self.assertEqual(report['baseline_preflight']['execution_status'], state)
                self.assertFalse(report['baseline_preflight']['reference_available'])

    def test_live_selection_can_ignore_unjudged_generated_b0_and_survive_link_failure(self):
        from unittest.mock import patch
        class Model(lazy.ToyModel):
            def predict_bounded(self,candidates,**kwargs):
                result=super().predict_bounded(candidates,**kwargs)
                self.selected=result['selected_candidate']
                if len(candidates) > 1:
                    result['unjudged_layouts']={next(iter(candidates)):{'reason_code':'meant to be unjudged'}}
                return result

        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            graph,sources,collections,factory,official=self.retained_fixture(root)
            factory(graph,sources,root/'seed',search.SearchLimits())
            def normal(*args,**kwargs):
                return lazy.ToyCollection(*args,**kwargs)
            import importlib
            from _support import PACKAGE_NAME
            artifacts = importlib.import_module(PACKAGE_NAME + '.artifacts')
            finalize=artifacts.finalize_selected_binary
            def cannot_link(path,**kwargs):
                if path != official:raise RuntimeError('candidate link failed')
                return finalize(path,**kwargs)
            model=Model()
            with patch.object(artifacts,'finalize_selected_binary',side_effect=cannot_link):
                bundle=search.OperatorSearch(collection_factory=normal,model=model).prepare(
                    graph,sources,root/'run',origin='compiler_region')
            report=json.loads(bundle.report_path.read_text())
            self.assertEqual(bundle.choice.status,'fallback_preflight')
            self.assertTrue(all(a.directory==official for a in bundle.artifacts.values()))
            self.assertEqual(report['model_selection']['plan_id'],model.selected)
            self.assertEqual(report['model_selection']['status'],'selected')
            self.assertTrue(report['model_selected_nonbaseline'])
            self.assertEqual(len(report['candidate_pool']['plans']),9)

    def test_cold_search_scores_before_discretionary_isa(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            graph,sources,collections,factory=lazy.LazySearchTests().fixture(root)
            class Model(lazy.ToyModel):
                def predict_bounded(self,*args,**kwargs):
                    self.full_before_prediction=list(collections[0].full)
                    return super().predict_bounded(*args,**kwargs)
            model=Model()
            result=search.OperatorSearch(collection_factory=factory,model=model).prepare(
                graph,sources,root/'run',finalize=False)
            self.assertEqual(model.full_before_prediction,[])
            self.assertEqual(collections[0].full,[2])
            self.assertEqual(result.choice.status,'selected')

    def test_unjudged_baseline_keeps_official_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            graph,sources,collections,factory=lazy.LazySearchTests().fixture(root)
            class Model(lazy.ToyModel):
                def predict_bounded(self,candidates,**kwargs):
                    result=super().predict_bounded(candidates,**kwargs)
                    baseline=next(iter(candidates))
                    result['unjudged_layouts']={baseline:{'reason_code':'unbound_grid'}}
                    return result
            bundle=search.OperatorSearch(collection_factory=factory,model=Model()).prepare(
                graph,sources,root/'run',finalize=False)
            self.assertEqual(bundle.choice.status,'fallback_baseline_unjudged')
            self.assertTrue(all(a.id==collections[0].plans[0].id for a in bundle.artifacts.values()))

    def test_verified_context_round_trips_tuples_and_float(self):
        from _support import PACKAGE_NAME
        import importlib
        contracts=importlib.import_module(PACKAGE_NAME+'.contracts')
        serde=importlib.import_module(PACKAGE_NAME+'.serde')
        context={'options':{'extern_libs':(('lib','path'),),'factor':0.5},'abi':[{'index':0}]}
        encoded=json.loads(json.dumps(contracts.canonical_value(context)))
        self.assertEqual(serde.restore_canonical(encoded),context)


if __name__=='__main__':unittest.main()

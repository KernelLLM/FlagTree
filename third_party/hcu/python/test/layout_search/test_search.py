import importlib
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package, selection_evidence
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
s = importlib.import_module(PACKAGE_NAME + '.search')
artifacts = importlib.import_module(PACKAGE_NAME + '.artifacts')
engine = importlib.import_module(PACKAGE_NAME + '.compiler')


class Provider:
    def __init__(self, *, fail=None, identical=False):
        self.discoveries = 0; self.lowerings = []; self.fail = fail; self.identical = identical

    def discover(self, source, limits, directory, **kwargs):
        self.discoveries += 1
        plans = [c.KernelPlan(engine.file_sha256(source.ttir), 'cat', c.Topology(4),
            (c.PortChoice('op0', ('#' + x,), ('#' + x,)),), ('op0',)) for x in ('base', 'new')]
        return SimpleNamespace(choices=tuple(SimpleNamespace(plan=plan, family='baseline' if i == 0 else 'structural')
                                   for i, plan in enumerate(plans)),
            variants={plan.id: SimpleNamespace(plan=plan, specification={'tag':i}, source=source, options=source.options)
                      for i, plan in enumerate(plans)}, baseline_id=plans[0].id, diagnostics=())

    def lower(self, variant, directory, artifact_root, *, stage='isa', **kwargs):
        tag = variant.specification['tag']; self.lowerings.append((stage, tag))
        if tag == self.fail: raise RuntimeError('injected native crash')
        key = variant.plan.id
        path = Path(artifact_root) / stage / key; path.mkdir(parents=True)
        metadata = {'arch': 'gfx936', 'warp_size': 64, 'num_warps': 4, 'hash': key,
                    'layout_plan_id': key, 'layout_search_source_sha256': variant.plan.specialization}
        files = {'kernel.llir': 'define void @entry() {}', 'kernel.amdgcn': 'actual GCN %s' % (0 if self.identical else tag),
            'final.ttgir': 'module { // TTGIR %s\n}' % (0 if self.identical else tag), 'compiler-metadata.json': json.dumps(metadata),
            'lowered-certificate.json': json.dumps({'passed': True}), 'kernel-abi.json': '[]'}
        if stage == 'ttgir':
            del files['kernel.llir'], files['kernel.amdgcn']
        for name, content in files.items(): (path / name).write_text(content)
        (path / 'manifest.json').write_text(json.dumps({'schema': 'hcu-variant-artifact.v1',
            'status': 'ttgir_ready' if stage == 'ttgir' else 'complete', 'variant_id': key,
            'files': {name: engine.file_sha256(path / name) for name in files}}))
        return artifacts.read_verified_variant(path, stage=stage)


class Collection:
    def __init__(self, graph, sources, directory, limits, provider, *, deadline):
        from types import SimpleNamespace
        self.directory=Path(directory);self.graph=graph;self.provider=provider
        source=next(iter(sources.values()));space=provider.discover(source,limits,directory)
        self.variants=space.variants;self.originals={source.id:SimpleNamespace(plan=space.variants[space.baseline_id].plan)}
        self.report = dict(enumeration_exhausted=True, discovery_complete=True, policy_complete=True,
                           native_verification_complete=True, final_layout_verification_complete=True)
        self.choices=space.choices
    def iter_operator_plans(self):
        for values in itertools.product(self.choices,repeat=len(self.graph.calls)):
            yield c.OperatorPlan(self.graph.id,tuple((call.id,value.plan.id) for call,value in zip(self.graph.calls,values)))
    def _lower(self, plan, stage):
        try:
            artifact=self.provider.lower(self.variants[plan.id],self.directory,self.directory/'artifacts',stage=stage)
            return {'status':'accepted','artifact_directory':str(artifact.directory),'artifact_stage':stage}
        except Exception as error:return {'status':'rejected','reason':str(error)}

    def lower_executable(self, plan):
        return self._lower(plan, 'isa')

    def lower_ttgir_for_model(self, plan):
        return self._lower(plan, 'ttgir')


def search(provider=None,model=None,limits=None):
    provider=provider or Provider()
    return s.OperatorSearch(model=model,limits=limits,
        collection_factory=lambda *args,**kwargs:Collection(*args,provider=provider,**kwargs))


class Model:
    def __init__(self,*,fail=False,missing=False):
        self.calls=0;self.candidates=None;self.fail=fail;self.missing=missing
    def export_request(self,graph,candidates,directory,**kwargs):
        self.candidates=candidates;return candidates
    def predict(self,candidates):
        self.calls+=1
        if self.fail:raise RuntimeError('injected model failure')
        best=[key for key,mapping in candidates.items() if all('TTGIR 1' in (a.directory/'final.ttgir').read_text() for a in mapping.values())]
        return {'schema':'ttgir-selection.v1','selection_strategy':'independent-score','candidate_count':len(candidates),
            'selected_candidate':None if self.missing else best[0], 'best_candidate_set':[] if self.missing else best,
            'unjudged_layouts':{key:{} for key in candidates} if self.missing else {},
            **selection_evidence(None if self.missing else best[0],best,candidates)}
    def predict_bounded(self,request,*,deadline,progress,**kwargs):
        return self.predict(request)


class SearchTests(unittest.TestCase):
    def fixture(self, temp):
        root = Path(temp)
        source = root / 'source.ttir'; source.write_text('TTIR source')
        calls = tuple(c.KernelCall(name, engine.file_sha256(source), (), (1, 1, 1), 'metadata')
                      for name in ('site0', 'site1'))
        graph = c.OperatorGraph('entry-source', calls, (), ('site0', 'site1'), ())
        sources = {call.id: s.KernelSource(source, {}) for call in calls}
        return root, graph, sources

    def test_full_joint_selection_deduplicates_compiles_and_finalizes_only_winner(self):
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp); provider = Provider(); model = Model()
            finalized = []
            with patch.object(artifacts, 'finalize_selected_binary', side_effect=lambda path,**kwargs: finalized.append(path) or path / 'kernel.hsaco'):
                bundle = search(provider=provider, model=model).prepare(graph, sources, root / 'run')
            self.assertEqual(bundle.choice.status, 'selected')
            self.assertEqual(provider.discoveries, 1)
            self.assertEqual(provider.lowerings, [('ttgir', 0), ('ttgir', 1), ('isa', 1)])
            self.assertEqual(len(model.candidates), 4)
            self.assertEqual(len(finalized), 1)
            self.assertTrue(all('GCN 1' in (a.directory / 'kernel.amdgcn').read_text() for a in bundle.artifacts.values()))
            report = json.loads(bundle.report_path.read_text())
            self.assertEqual(report['status'], 'committed')
            self.assertFalse(report['candidate_gpu_execution'])

    def test_terminal_write_failure_propagates_after_collection_closed(self):
        outcome = importlib.import_module(PACKAGE_NAME + '.outcome')
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp)
            with patch.object(Collection, 'close', create=True) as close:
                def fail_write(path, report):
                    close.assert_called_once()
                    self.assertEqual(report['status'], 'committed')
                    self.assertEqual(len(report['lowering']['compiled_variants']), 2)
                    raise OSError('injected disk full')

                with patch.object(outcome, 'write_record', side_effect=fail_write) as write:
                    with self.assertRaisesRegex(OSError, 'injected disk full'):
                        search().prepare(graph, sources, root / 'run', finalize=False)
                    write.assert_called_once()

    def test_all_candidates_lowers_and_finalizes_every_complete_plan(self):
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp); provider = Provider()
            finalized = []
            persistent = importlib.import_module(PACKAGE_NAME + '.persistent_workers')

            def link(request, response, log, *, deadline):
                record = json.loads(request.read_text())
                self.assertEqual(record['phase'], 'finalize-binary')
                self.assertEqual(record['deadline'], deadline)
                path = Path(record['artifact_directory'])
                finalized.append(path)
                response.write_text(json.dumps({'schema': 'hcu-candidate-worker.v1', 'binary': str(path / 'kernel.hsaco')}))
                return {'returncode': 0, 'pid': 1234}

            with patch.dict('os.environ', HCU_LAYOUT_WORKER_MODE='persistent'), \
                    patch.object(persistent, 'NativeWorkerPool') as pool:
                pool.return_value.execute.side_effect = link
                bundle = s.OperatorSearch(
                    collection_factory=lambda *args, **kwargs: Collection(
                        *args, provider=provider, **kwargs),
                    model=None, compile_mode='all-candidates').prepare(
                        graph, sources, root / 'run')
                pool.assert_called_once()
                self.assertEqual(pool.call_args.kwargs['size'], 1)
                pool.return_value.close.assert_called_once()
            report = json.loads(bundle.report_path.read_text())
            self.assertEqual(bundle.choice.status, 'all_candidates')
            self.assertEqual(provider.lowerings, [('isa', 0), ('isa', 1)])
            self.assertEqual(len(bundle.candidate_artifacts), 4)
            self.assertEqual(len(bundle.candidate_binaries), 4)
            self.assertEqual(len(finalized), 2)
            self.assertEqual(report['compile_mode'], 'all-candidates')
            self.assertTrue(report['lowering']['all_candidates_lowered'])
            self.assertTrue(report['lowering']['all_candidates_finalized'])

    def test_compile_mode_is_explicitly_validated(self):
        with self.assertRaisesRegex(c.ContractError, 'Unknown compile mode'):
            s.OperatorSearch(compile_mode='winner-only')

    def test_exhaustive_finalization_continues_after_a_failed_binary(self):
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp)
            provider = Provider()
            attempts = []

            def finalize(path, **kwargs):
                attempts.append(path)
                if len(attempts) == 1:
                    raise RuntimeError('failed assembly')
                return path / 'kernel.hsaco'

            with patch.object(artifacts, 'finalize_selected_binary', side_effect=finalize):
                bundle = s.OperatorSearch(compile_mode='all-candidates', collection_factory=lambda *args, **kwargs:
                    Collection(*args, provider=provider, **kwargs)).prepare(graph, sources, root / 'run')

            report = json.loads(bundle.report_path.read_text())['lowering']
            self.assertEqual(len(attempts), 2)
            self.assertEqual(len(bundle.candidate_binaries), 1)
            self.assertEqual(len(report['rejected_binary_plans']), 3)
            self.assertEqual(next(iter(report['binary_failures'].values()))['reason'], 'failed assembly')

    def test_all_candidates_does_not_touch_supplied_model_hooks(self):
        class ForbiddenModel:
            def __getattribute__(self, name):
                raise AssertionError('Model-free compilation touched model hook: '+name)
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp); provider = Provider()
            bundle = s.OperatorSearch(
                collection_factory=lambda *args, **kwargs: Collection(*args, provider=provider, **kwargs),
                model=ForbiddenModel(), compile_mode='all-candidates').prepare(
                    graph, sources, root/'run', finalize=False)
            self.assertEqual(bundle.choice.status, 'all_candidates')
            self.assertEqual(len(bundle.candidate_artifacts), 4)
            self.assertEqual(bundle.candidate_binaries, {})
            self.assertTrue(all(a.stage == 'isa' for mapping in bundle.candidate_artifacts.values()
                                for a in mapping.values()))

    def test_failed_variant_eliminates_all_dependent_complete_plans(self):
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp); model = Model()
            bundle = search(provider=Provider(fail=1), model=model).prepare(
                graph, sources, root / 'run', finalize=False)
            self.assertEqual(model.calls, 0)
            report = json.loads(bundle.report_path.read_text())
            self.assertEqual(len(report['lowering']['rejected_complete_plans']), 3)
            self.assertEqual(bundle.choice.status, 'equivalent_baseline')
            self.assertFalse(report['model_selected_nonbaseline'])

    def test_missing_relations_or_model_failure_means_full_baseline(self):
        for model in (Model(missing=True), Model(fail=True)):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temp:
                root, graph, sources = self.fixture(temp)
                bundle = search(provider=Provider(), model=model).prepare(graph, sources, root / 'run', finalize=False)
                self.assertEqual(bundle.choice.status, 'fallback_insufficient')
                self.assertTrue(all('GCN 0' in (a.directory / 'kernel.amdgcn').read_text() for a in bundle.artifacts.values()))

    def test_exact_executable_aliases_are_not_model_guesses(self):
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp); model = Model()
            bundle = search(provider=Provider(identical=True), model=model).prepare(graph, sources, root / 'run', finalize=False)
            report = json.loads(bundle.report_path.read_text())
            self.assertEqual(len(report['lowering']['executable_aliases']), 3)
            stages = report['lowering']['complete_plan_stages']
            self.assertEqual(len(stages), len(report['candidate_pool']['plans']))
            self.assertTrue(all(stage['lowered'] for stage in stages.values()))
            self.assertTrue(all(not stage['model_evaluated'] for stage in stages.values()))
            self.assertEqual(len({stage['model_representative'] for stage in stages.values()}), 1)
            self.assertEqual(model.calls, 0)
            self.assertEqual(bundle.choice.status, 'equivalent_baseline')

    def test_invalid_mandatory_baseline_is_fatal_not_old_compiler_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp)
            with self.assertRaisesRegex(c.ContractError, 'Mandatory B0'):
                search(provider=Provider(fail=0)).prepare(graph, sources, root / 'run', finalize=False)
            self.assertEqual(json.loads((root / 'run/report.json').read_text())['status'], 'failed')

    def test_sources_are_verified_before_workers_start(self):
        with tempfile.TemporaryDirectory() as temp:
            root, graph, sources = self.fixture(temp); provider = Provider()
            sources['site0'].ttir.write_text('changed')
            with self.assertRaises(c.ContractError):
                search(provider=provider).prepare(graph, sources, root / 'run', finalize=False)
            self.assertEqual(provider.discoveries, 0)

    def test_limits_validate_before_native_imports(self):
        for arguments in ({'topologies': (32,)}, {'page_size': 0}, {'wall_time_seconds': True}):
            with self.assertRaises(c.ContractError): s.SearchLimits(**arguments)

    def test_collection_inherits_absolute_deadline_and_expires_before_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            root,graph,sources=self.fixture(temp);provider=Provider();clock=[100.];received=[]
            def factory(*args,**kwargs):
                received.append(kwargs['deadline'])
                value=Collection(*args,provider=provider,**kwargs)
                clock[0]=111.
                return value
            with patch.object(s.time,'monotonic',side_effect=lambda:clock[0]):
                with self.assertRaises(TimeoutError):
                    s.OperatorSearch(collection_factory=factory,model=Model()).prepare(
                        graph,sources,root/'run',deadline=110.,finalize=False)
            self.assertEqual(received,[107.5]);self.assertEqual(provider.lowerings,[])
            self.assertEqual(json.loads((root/'run/report.json').read_text())['status'],'failed')

    def test_model_cannot_commit_or_fallback_after_global_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            root,graph,sources=self.fixture(temp);clock=[100.];model=Model()
            predict=model.predict
            def late(request):
                value=predict(request);clock[0]=111.;return value
            with patch.object(s.time,'monotonic',side_effect=lambda:clock[0]),patch.object(model,'predict',side_effect=late):
                with self.assertRaises(TimeoutError):
                    search(model=model).prepare(graph,sources,root/'run',deadline=110.,finalize=False)
            self.assertEqual(json.loads((root/'run/report.json').read_text())['status'],'failed')

    def test_model_without_deadline_interface_never_runs_plain_predict(self):
        with tempfile.TemporaryDirectory() as temp:
            root,graph,sources=self.fixture(temp);model=Model();model.predict_bounded=None
            with patch.object(model,'predict') as predict:
                bundle=search(model=model).prepare(graph,sources,root/'run',finalize=False)
            predict.assert_not_called()
            self.assertEqual(bundle.choice.status,'fallback_insufficient')
            report=json.loads(bundle.report_path.read_text())
            self.assertTrue(any('predict_bounded' in item.get('reason','') for item in report['diagnostics']))

    def test_finalization_uses_same_deadline_and_cannot_commit_late(self):
        with tempfile.TemporaryDirectory() as temp:
            root,graph,sources=self.fixture(temp);clock=[100.];received=[]
            def late(path,*,deadline,workers):
                received.append(workers);self.assertEqual(workers.deadline, deadline)
                clock[0]=111.;return path/'kernel.hsaco'
            with patch.object(s.time,'monotonic',side_effect=lambda:clock[0]),patch.object(artifacts,'finalize_selected_binary',side_effect=late):
                with self.assertRaises(TimeoutError):
                    search(model=Model()).prepare(graph,sources,root/'run',deadline=110.)
            self.assertEqual([w.deadline for w in received],[110.])
            self.assertTrue(received[0].closed)
            self.assertEqual(json.loads((root/'run/report.json').read_text())['status'],'failed')


if __name__ == '__main__': unittest.main()

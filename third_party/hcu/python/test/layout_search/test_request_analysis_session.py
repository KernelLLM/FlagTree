import importlib
import json
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch,Mock
from _support import PACKAGE_NAME,load_package
load_package()
worker=importlib.import_module(PACKAGE_NAME+'.model_worker')
from cost_model_ttgir.execution import RequestAnalysisSession,mechanism_facts


class ScorerSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        worker.load_package(worker.Path(worker.__file__).parent)

    def test_worker_verifies_the_exact_coordinator_request(self):
        with tempfile.TemporaryDirectory() as temp:
            request = Path(temp) / 'request.json'
            request.write_text('{"id":"a"}')
            _, digest = worker.read_request(request, None)
            request.write_text('{"id":"b"}')
            with self.assertRaisesRegex(ValueError, 'changed'):
                worker.read_request(request, digest)

    def test_worker_keeps_the_same_request_cache_across_candidate_tasks(self):
        observations=[]
        def score(request,candidate,**kwargs):
            cache=mechanism_facts()
            observations.append(cache.get('same-physical-mechanism'))
            cache['same-physical-mechanism']='built'
            return {'status':'scored','execution_status':'completed','score':1.}
        predictor=SimpleNamespace(score_ttgir=score,config={})
        session=RequestAnalysisSession()
        state={'_predictor':predictor,'_request':{},'_candidates':{'a':{'id':'a'},'b':{'id':'b'}},
               '_request_hash':'request','_analysis_session':session}
        with patch.multiple(worker,create=True,**state),patch.object(worker,'load_request'):
            deadline=time.monotonic()+60
            a=worker.score_one('a', {'output_mode':'fast','deadline':deadline})
            b=worker.score_one('b', {'output_mode':'fast','deadline':deadline})
        self.assertEqual(observations,[None,'built'])
        self.assertEqual(b['request_analysis_cache_entries']['mechanisms'],1)
        self.assertIsNone(mechanism_facts())

    def test_ttgir_only_budget_respects_layer_generic_and_search_limits(self):
        cases = [
            (None, 180, 500, 180), (None, 180, 15, 15),
            (45, 180, 500, 45), (None, None, 500, 500), (200, 180, 500, 180),
        ]
        for generic, layer_budget, remaining, expected in cases:
            with self.subTest(generic=generic, layer_budget=layer_budget, remaining=remaining):
                config = {'analysis_timeout_seconds': generic, 'ttgir_timeout_seconds': layer_budget}
                def score(*args, **kwargs):
                    from cost_model_ttgir.configuration import candidate_timeout
                    budget = candidate_timeout(config, kwargs['remaining'])
                    return {'status': 'scored', 'execution_status': 'completed', 'score': budget}
                state = {'_predictor': SimpleNamespace(score_ttgir=score, config=config),
                         '_request': {}, '_candidates': {'a': {'id': 'a'}}, '_request_hash': 'request',
                         '_analysis_session': RequestAnalysisSession()}
                with patch.multiple(worker, create=True, **state), patch.object(worker, 'load_request'):
                    result = worker.score_one('a', {
                        'output_mode': 'fast', 'deadline': time.monotonic()+remaining})
                self.assertAlmostEqual(result['score'], expected, delta=.25)
                self.assertEqual(config['ttgir_timeout_seconds'], layer_budget)

    def test_failed_task_discards_partial_shared_analysis(self):
        session=RequestAnalysisSession()
        def score(*args,**kwargs):
            mechanism_facts()['partial']='unfinished'
            return {'status':'unscorable','execution_status':'timed_out'}
        state={'_predictor':SimpleNamespace(score_ttgir=score,config={}),'_request':{},
               '_candidates':{'a':{'id':'a'}},'_request_hash':'request','_analysis_session':session}
        with patch.multiple(worker,create=True,**state),patch.object(worker,'load_request'):
            worker.score_one('a', {'output_mode':'fast','deadline':time.monotonic()+60})
        self.assertEqual(sum(session.sizes().values()),0)



    def test_later_request_at_same_path_gets_fresh_analysis_ownership(self):
        previous=RequestAnalysisSession();previous.mechanisms['old']='proof'
        predictor=SimpleNamespace(stage_score_memo=Mock(),candidate_score_cache={},_reset_score_model=Mock(),_prepare_request=Mock())
        with tempfile.TemporaryDirectory() as temp:
            request=Path(temp)/'request.json'
            request.write_text(json.dumps({'id':'new','candidates':[]}))
            state={'_predictor':predictor,'_request_path':str(request),'_request_token':'old',
                   '_analysis_session':previous,'_request':None,'_candidates':None,
                   '_request_hash':None,'_evidence_root':None}
            task={'request':str(request),'request_token':'new','evidence':str(Path(temp)/'evidence'),'stage_cache':str(Path(temp)/'stages')}
            with patch.multiple(worker,create=True,**state),patch('cost_model_ttgir.inputs.validated_contract'):
                worker.load_request(task)
                fresh=worker._analysis_session
                self.assertIsNot(fresh,previous)
                worker.load_request(task)
                self.assertIs(worker._analysis_session,fresh)
                self.assertEqual(predictor._prepare_request.call_count,1)
        self.assertEqual(sum(previous.sizes().values()),0)

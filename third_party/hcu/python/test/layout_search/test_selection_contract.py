"""TTGIR score -> output policy -> persisted evidence -> compiler acceptance."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest

from _support import PACKAGE_NAME, load_package
load_package()
from cost_model_ttgir.execution import fast_prediction
from cost_model_ttgir.selection import select
from test_model_boundary import request, good, bad

receiver = importlib.import_module(PACKAGE_NAME + '.selection')
ContractError = importlib.import_module(PACKAGE_NAME + '.contracts').ContractError
worker = importlib.import_module(PACKAGE_NAME + '.model_worker')
evidence = importlib.import_module(PACKAGE_NAME + '.score_evidence')


class SelectionContractTests(unittest.TestCase):
    @staticmethod
    def prediction(table):
        return select(request(), lambda c: worker.completed_score(copy.deepcopy(table.get(c['id'], bad()))))

    @staticmethod
    def transmitted(prediction):
        for result in (prediction, fast_prediction(prediction)):
            yield json.loads(json.dumps(result, allow_nan=False))

    @staticmethod
    def accept(prediction):
        return receiver.select_prediction(('0', '1', '2'), prediction, baseline='2')

    def test_interrupted_analysis_does_not_win_with_provisional_score(self):
        for status in ('timed_out', 'failed'):
            prediction = self.prediction({'0': good(.1, execution_status=status), '1': good(1.), '2': good(2.)})
            for result in self.transmitted(prediction):
                self.assertEqual(self.accept(result).plan_id, '1')
                self.assertEqual(result['unjudged_layouts']['0']['execution_status'], status)
                self.assertIsNone(result['candidate_scores']['0']['score'])

    def test_no_valid_score_never_synthesizes_a_selection(self):
        for result in self.transmitted(self.prediction({})):
            self.assertEqual(result['best_candidate_set'], [])
            self.assertEqual(self.accept(result).status, 'fallback_insufficient')
            self.assertEqual(self.accept(result).plan_id, '2')

    def test_receiver_rejects_foreign_schema_and_inconsistent_scores(self):
        prediction = self.prediction({str(i): good(1.) for i in range(3)})
        for result in self.transmitted(prediction):
            self.assertEqual(self.accept(result).plan_id, '0')
            for mutate in (
                lambda r: r['unjudged_layouts'].update({'1': {'reason': 'unknown tied member'}}),
                lambda r: r.update(schema='mix-selection.v1'),
                lambda r: r.pop('candidate_dispositions'),
                lambda r: r['candidate_dispositions']['0'].update(status='unscorable'),
                lambda r: r.update(selected_candidate='foreign'),
            ):
                malformed = copy.deepcopy(result)
                mutate(malformed)
                with self.assertRaises(ContractError):
                    self.accept(malformed)
            for fields in ({'score': None}, {'score': True}, {'score': float('inf')},
                           {'score': float('nan')}, {'execution_status': 'failed'}):
                malformed = copy.deepcopy(result)
                row = malformed['selected_score'] if malformed.get('output_mode') == 'fast' else malformed['candidate_scores']['0']
                row.update(fields)
                with self.assertRaises(ContractError):
                    self.accept(malformed)

    def test_evidence_round_trip_binds_candidate_and_stage_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            row = {'status': 'scored', 'score': 1., 'stages': [{'score': 1., 'proof': 'frozen TTGIR'}]}
            summary = evidence.save_score(directory, candidate_id='0', request_hash='request',
                                          code_hash='code', config_hash='config', row=row, stage_keys=['a' * 64])
            self.assertEqual(evidence.load_score(summary, candidate_id='0', request_hash='request'), row)
            with self.assertRaises(ValueError):
                evidence.load_score(summary, candidate_id='1')
            with self.assertRaises(ValueError):
                evidence.load_score(summary, request_hash='other')
            path = Path(directory) / 'stages' / ('a' * 64 + '.json.gz')
            path.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                evidence.load_score(summary)

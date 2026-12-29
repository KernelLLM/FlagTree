import importlib,json
from pathlib import Path
import tempfile,unittest
from _support import PACKAGE_NAME,load_package
load_package()
evidence=importlib.import_module(PACKAGE_NAME+'.score_evidence')

class ScoreEvidenceTests(unittest.TestCase):
    def row(self):return {'status':'scored','score':12.5,'comparability_key':'same','layer':'isa',
        'stages':[{'geometry':list(range(10000)),'shape':(16,64)}],
        'opened_files':['/frozen/source'],'evidence_gaps':{'completed_stages':[1,2]}}

    def test_full_source_record_is_retained_losslessly_outside_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            row=self.row();summary=evidence.save_score(temp,candidate_id='../arbitrary-id',request_hash='request',code_hash='code',config_hash='config',row=row)
            self.assertNotIn('stages',summary);self.assertNotIn('opened_files',summary)
            self.assertEqual(summary['score'],12.5)
            actual=evidence.load_score(summary,candidate_id='../arbitrary-id',request_hash='request')
            self.assertEqual(actual,json.loads(json.dumps(row)))
            self.assertEqual(Path(summary['compiler_evidence']['path']).parent,Path(temp))

    def test_hash_summary_and_identity_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            summary=evidence.save_score(temp,candidate_id='id',request_hash='r',code_hash='c',config_hash='c',row=self.row())
            with self.assertRaises(ValueError):evidence.load_score(summary,candidate_id='foreign')
            with self.assertRaises(ValueError):evidence.load_score(dict(summary,score=0))
            Path(summary['compiler_evidence']['path']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):evidence.load_score(summary)

    def test_existing_evidence_is_immutable(self):
        with tempfile.TemporaryDirectory() as temp:
            args=dict(candidate_id='id',request_hash='r',code_hash='c',config_hash='c',row=self.row())
            evidence.save_score(temp,**args)
            with self.assertRaises(ValueError):evidence.save_score(temp,**args)

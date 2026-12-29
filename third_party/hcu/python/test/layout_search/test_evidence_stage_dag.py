import importlib
from pathlib import Path
import tempfile
import unittest
from _support import PACKAGE_NAME,load_package
load_package()
evidence=importlib.import_module(PACKAGE_NAME+'.score_evidence')


class StageEvidenceTests(unittest.TestCase):
    def test_dag_evidence_roundtrip_and_shared_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            row={'status':'scored','score':6.,'stages':[{'score':3.,'geometry':[{'lanes':[1,2]}]}]*2}
            def save(cid):return evidence.save_score(tmp,candidate_id=cid,request_hash='request',code_hash='code',config_hash='config',row=row,stage_keys=['a'*64]*2)
            a=save('a');b=save('b')
            self.assertEqual(evidence.load_score(a),row);self.assertEqual(evidence.load_score(b),row)
            self.assertEqual(len(list((Path(tmp)/'stages').glob('*.json.gz'))),1)
            stage=next((Path(tmp)/'stages').glob('*.json.gz'));stage.write_bytes(b'tamper')
            with self.assertRaisesRegex(ValueError,'Stage score evidence changed'):evidence.load_score(a)

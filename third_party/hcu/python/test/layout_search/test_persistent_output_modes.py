import importlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from _support import PACKAGE_NAME,load_package
load_package()


class PersistentOutputTests(unittest.TestCase):
    def test_fast_evidence_and_later_request_share_pool_not_request_state(self):
        root=Path(__file__).resolve().parents[5]
        spec=importlib.util.spec_from_file_location('_persistent_fixture',root/'cost_model/tests/integration/frozen_fixture.py')
        fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
        Adapter=importlib.import_module(PACKAGE_NAME+'.model_adapter').OperatorModelAdapter
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);request=fixture.materialize(directory/'inputs');results=[]
            for i,mode in enumerate(('fast','evidence','fast')):
                case=directory/str(i);case.mkdir();(case/'request.json').write_text(json.dumps(request))
                result=Adapter(model_jobs=2,output_mode=mode).predict_bounded(request,
                    deadline=time.monotonic()+60,progress=case/'progress.json')
                self.assertIsNone(result['selected_candidate']);results.append(result)
                self.assertFalse((case/'prediction-worker.json.stages').exists())
                if mode=='fast':
                    self.assertEqual(len(result['candidate_scores']),2)
                    self.assertFalse((case/'prediction-worker.json.evidence').exists())
                else:
                    self.assertIn('candidate_scores',result)
                    self.assertTrue(list((case/'prediction-worker.json.evidence').glob('*.json.gz')))
            self.assertEqual(len({x['compiler_scoring_adapter']['service_pid'] for x in results}),1)
            path=Path(request['candidates'][0]['ttgir']['kernels'][0]['ttgir'])
            data=path.read_bytes();before=path.stat();path.write_bytes(b'x'*len(data));os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns))
            case=directory/'mutation';case.mkdir();(case/'request.json').write_text(json.dumps(request))
            result=Adapter(model_jobs=2,output_mode='evidence').predict_bounded(request,
                deadline=time.monotonic()+60,progress=case/'progress.json')
            row=result['candidate_scores'][request['candidates'][0]['id']]
            self.assertEqual(row['reason_code'],'artifact_hash_mismatch')

import hashlib,importlib,json,os
from pathlib import Path
import tempfile
import unittest
from _support import PACKAGE_NAME,load_package
load_package()
resources=importlib.import_module(PACKAGE_NAME+'.resources')
inputs=importlib.import_module('cost_model_ttgir.inputs')

class ModelExecutionTests(unittest.TestCase):
    def request(self,path):
        return {'schema':'ttgir-request.v1','id':'one','instance':{},
            'candidates':[{'id':'a','layout_identity':'layout-a','ttgir':{'kernels':[{'ttgir':str(path)}]}}],
            'read_contract':{str(path):hashlib.sha256(path.read_bytes()).hexdigest()}}

    def test_hash_revalidates_same_size_and_restored_mtime(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'input.ttgir';path.write_text('module {}');request=self.request(path)
            inputs.validate_request(request);before=path.stat();path.write_text('module []');os.utime(path,ns=(before.st_atime_ns,before.st_mtime_ns))
            with self.assertRaises(inputs.InputError):inputs.validate_request(request)

    def test_hash_detects_inode_replacement_and_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'input.ttgir';path.write_text('module {}');request=self.request(path)
            replacement=path.with_suffix('.new');replacement.write_text('module []');replacement.replace(path)
            with self.assertRaises(inputs.InputError):inputs.validate_request(request)
            request=self.request(path);request['instance']['winner']='a'
            with self.assertRaises(inputs.InputError):inputs.validate_request(request)

    def test_legacy_configuration_rejected(self):
        api=importlib.import_module('cost_model_ttgir.api')
        for setting in ({'candidate_limit':64},{'bound_contracts':'old'},{'selection_strategy':'pairwise'}):
            with self.assertRaises(ValueError):api.Predictor(setting)

    def test_expired_coordinator_deadline_never_launches_worker(self):
        from unittest.mock import patch
        import time
        adapter=importlib.import_module(PACKAGE_NAME+'.model_adapter').OperatorModelAdapter()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp);request={'id':'immutable'};(path/'request.json').write_text(json.dumps(request))
            with patch('subprocess.Popen') as launch:
                with self.assertRaises(TimeoutError):adapter.predict_bounded(request,deadline=time.monotonic()-1,progress=path/'progress.json')
                launch.assert_not_called()

import importlib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import tempfile,unittest
from unittest.mock import Mock,patch
from _support import PACKAGE_NAME,load_package
load_package()
c=importlib.import_module(PACKAGE_NAME+'.contracts')
worker=importlib.import_module(PACKAGE_NAME+'.candidate_worker')
search=importlib.import_module(PACKAGE_NAME+'.search')
engine=importlib.import_module(PACKAGE_NAME+'.compiler')

class ModelLoweringTests(unittest.TestCase):
    def test_isa_only_lowering_does_not_link_unselected_binary(self):
        for phase,links in (('lower-isa',0),('lower',1)):
            with self.subTest(phase=phase),tempfile.TemporaryDirectory() as temp:
                path=Path(temp)/'source.ttir';path.write_text('module {}')
                plan=c.KernelPlan('source','catalog',c.Topology(4),(),())
                artifact=SimpleNamespace(directory=Path(temp),id='variant',certificate={'passed':True})
                compiler=SimpleNamespace(lower=Mock(return_value=artifact),finalize_binary=Mock(return_value=path))
                request={'schema':'hcu-candidate-worker.v1','source':str(path),'source_sha256':engine.file_sha256(path),
                    'phase':phase,'plan':asdict(plan),'specification':{},'artifact_root':temp}
                with patch.object(worker,'make_compiler',return_value=compiler),patch.object(worker,'_typed_plan',return_value=plan):
                    result=worker.run(request)
                self.assertEqual(compiler.finalize_binary.call_count,links)
                self.assertEqual('hsaco' in result,bool(links))

    def test_lowering_concurrency_is_bounded_before_native_work(self):
        for jobs in (0,3,True):
            with self.assertRaises(c.ContractError):search.OperatorSearch(lowering_jobs=jobs)
        self.assertEqual(search.OperatorSearch(lowering_jobs=2).lowering_jobs,2)

class CandidateDispatchTests(unittest.TestCase):
    def test_two_cpu_workers_have_distinct_request_and_log_directories(self):
        from concurrent.futures import ThreadPoolExecutor
        import json,time
        candidates=importlib.import_module(PACKAGE_NAME+'.candidates')
        class Process:
            def __init__(self,command,**kwargs):
                self.returncode=0;self.pid=999999999
                Path(command[-1]).write_text(json.dumps({'schema':'hcu-candidate-worker.v1','gpu_execution':False}))
            def wait(self,**kwargs):return 0
        with tempfile.TemporaryDirectory() as temp:
            workers=candidates.CandidateWorkers(time.monotonic()+30,Path(temp))
            workers.worker_mode='oneshot'
            with patch.object(candidates.subprocess,'Popen',Process),patch.dict('os.environ',{'HCU_LAYOUT_WORKER_MODE':'oneshot'}),ThreadPoolExecutor(max_workers=2) as pool:
                results=list(pool.map(lambda i:workers.run({'ordinal':i}),range(100)))
            self.assertEqual(workers.ordinal,100)
            self.assertEqual(len(list(Path(temp).glob('task-*/request.json'))),100)
            self.assertEqual(len(results),100)

import importlib
from pathlib import Path
import tempfile,unittest
from unittest.mock import patch
from _support import PACKAGE_NAME,load_package
load_package()
c=importlib.import_module(PACKAGE_NAME+'.contracts')
worker=importlib.import_module(PACKAGE_NAME+'.candidate_worker')
search=importlib.import_module(PACKAGE_NAME+'.search')
engine=importlib.import_module(PACKAGE_NAME+'.compiler')

class ModelLoweringTests(unittest.TestCase):
    def test_research_requests_rejected_before_native_construction(self):
        for phase in ('lower', 'lower-isa', 'lower-ttgir', 'plan-supplies'):
            with self.subTest(phase=phase), self.assertRaisesRegex(c.ContractError, 'phase'):
                worker.run({'schema': 'hcu-candidate-worker.v1', 'phase': phase})
        with self.assertRaisesRegex(c.ContractError, 'selection'):
            worker.run({'schema': 'hcu-candidate-worker.v1', 'phase': 'continue-isa',
                        'artifact_directory': 'unselected'})

    def test_lowering_concurrency_is_bounded_before_native_work(self):
        for jobs in (0,3,True):
            with self.assertRaises(c.ContractError):search.OperatorSearch(lowering_jobs=jobs)
        self.assertEqual(search.OperatorSearch(lowering_jobs=2).lowering_jobs,2)

class CandidateDispatchTests(unittest.TestCase):
    def test_paired_verification_preserves_order_and_spills_only_while_idle(self):
        import threading
        import time
        from unittest.mock import Mock
        candidates = importlib.import_module(PACKAGE_NAME + '.candidates')
        together = threading.Barrier(2, timeout=5)
        second_finished = threading.Event()

        def execute(request, task):
            together.wait()
            batch = request['candidates']
            if batch[0] == 0:
                self.assertTrue(second_finished.wait(timeout=5))
            else:
                second_finished.set()
            return batch

        with tempfile.TemporaryDirectory() as temp:
            workspace = Mock(staged=False)
            with candidates.CandidateWorkers(time.monotonic() + 10, Path(temp), workspace=workspace) as workers:
                with patch.object(workers, '_execute', side_effect=execute):
                    batches = workers.verify({'candidates': list(range(7))})
                self.assertEqual(batches, [[0, 1, 2, 3], [4, 5, 6]])
                self.assertEqual(workers.in_flight, 0)
                workspace.check_capacity.assert_called_once()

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

import importlib
import io
import json
from pathlib import Path
import struct
import tempfile
import threading
import time
from types import ModuleType
import unittest
from unittest.mock import Mock, patch
from dataclasses import fields
from _support import PACKAGE_NAME, load_package

load_package()
budget=importlib.import_module(PACKAGE_NAME+'.budget')
candidates=importlib.import_module(PACKAGE_NAME+'.candidates')
service=importlib.import_module(PACKAGE_NAME+'.model_transport')
workers=importlib.import_module(PACKAGE_NAME+'.persistent_workers')
resources=importlib.import_module(PACKAGE_NAME+'.resources')
model_service=importlib.import_module(PACKAGE_NAME+'.persistent_model')


class DeadlineTests(unittest.TestCase):
    def test_pool_close_between_startup_and_exchange_cannot_restart_the_slot(self):
        with tempfile.TemporaryDirectory() as temp:
            pool = workers.NativeWorkerPool(Path(temp), size=1)
            slot = pool.slots[0]; exchange = slot.execute; started_when_closed = []
            def cancel_before_exchange(*args):
                pool.close()
                return exchange(*args)
            try:
                with patch.object(slot, '_start', side_effect=lambda: started_when_closed.append(pool.closed)), \
                     patch.object(slot, 'execute', side_effect=cancel_before_exchange):
                    with self.assertRaisesRegex(workers.WorkerFailure, 'closed'):
                        pool.execute('request', 'response', 'log', deadline=time.monotonic() + 30)
                self.assertEqual(started_when_closed, [False])
            finally:
                pool.close()

    def test_close_during_request_write_cannot_restart_a_worker_pool(self):
        with tempfile.TemporaryDirectory() as temp:
            collection = candidates.CandidateWorkers(time.monotonic() + 30, Path(temp))
            collection.worker_mode = 'persistent'
            with patch.object(candidates, 'write_record', side_effect=lambda *args, **kwargs: collection.close()), \
                 patch.object(workers, 'NativeWorkerPool') as create_pool:
                with self.assertRaisesRegex(candidates.CandidateBudgetExceeded, 'closed'):
                    collection.run({'phase': 'discover'})
            create_pool.assert_not_called()

    def test_close_cancels_an_inflight_oneshot_worker_and_its_child(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); marker = root / 'child-pid'
            collection = candidates.CandidateWorkers(time.monotonic() + 30, root / 'workers')
            collection.worker_mode = 'oneshot'
            script = ('import subprocess,sys,time\nfrom pathlib import Path\n'
                      "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])\n"
                      f'marker=Path({str(marker)!r}); pending=marker.with_suffix(".tmp")\n'
                      'pending.write_text(str(child.pid)); pending.replace(marker)\n'
                      'time.sleep(30)\n')
            popen = candidates.subprocess.Popen; launched = []; outcome = {}; finished = threading.Event()
            def launch(command, **kwargs):
                process = popen([candidates.sys.executable, '-c', script], **kwargs)
                launched.append((process, workers.process_identity(process.pid)))
                return process
            def run():
                try: outcome['result'] = collection.run({'phase': 'discover'})
                except Exception as error: outcome['error'] = error
                finally: finished.set()
            thread = threading.Thread(target=run, daemon=True)
            with patch.object(candidates.subprocess, 'Popen', side_effect=launch):
                try:
                    thread.start()
                    for _ in range(200):
                        if marker.exists(): break
                        finished.wait(.01)
                    self.assertTrue(marker.exists(), 'Oneshot worker did not start its child')
                    begin = time.monotonic()
                    collection.close()
                    self.assertTrue(finished.wait(2), 'Oneshot worker survived collection cancellation')
                    self.assertLess(time.monotonic() - begin, 2)
                    self.assertIsInstance(outcome.get('error'), RuntimeError)
                    self.assertIsNotNone(launched[0][0].poll())
                    status = Path('/proc/%d/stat' % int(marker.read_text()))
                    for _ in range(100):
                        try: stat = status.read_text().rsplit(')', 1)[-1].split()
                        except FileNotFoundError: break
                        state = stat[0] if stat else None
                        if state == 'Z': break
                        time.sleep(.01)
                    else: self.fail('Oneshot compiler child survived collection cancellation')
                finally:
                    collection.close()
                    for process, start_identity in launched:
                        workers.terminate_process_group(process, start_identity)
                    thread.join(timeout=2)


    def test_only_one_public_time_budget(self):
        self.assertTrue(issubclass(candidates.CandidateBudgetExceeded, TimeoutError))
        self.assertEqual([field.name for field in fields(candidates.CandidateLimits)
                          if 'time' in field.name],['wall_time_seconds'])
        with self.assertRaises(TypeError):candidates.CandidateLimits(worker_timeout_seconds=1)

    def test_native_queue_wait_consumes_the_shared_deadline(self):
        with tempfile.TemporaryDirectory() as temp:
            pool=workers.NativeWorkerPool(Path(temp),size=1)
            clock=[100.]
            def acquired(**kwargs):
                self.assertEqual(kwargs['timeout'],1.)
                clock[0]=102.
                return pool.slots[0]
            try:
                with patch.object(budget.time,'monotonic',side_effect=lambda:clock[0]),\
                     patch.object(pool.available,'get',side_effect=acquired),\
                     patch.object(pool.slots[0],'execute') as execute:
                    with self.assertRaises(TimeoutError):pool.execute('request','response','log',deadline=101.)
                    execute.assert_not_called()
            finally:pool.close()

    def test_partial_socket_reads_do_not_restart_the_budget(self):
        clock=[100.];timeouts=[]
        payload=json.dumps({'ok':True}).encode();data=io.BytesIO(struct.pack('!Q',len(payload))+payload)
        class Socket:
            def settimeout(self,value):timeouts.append(value)
            def recv(self,size):
                clock[0]+=.2
                return data.read(1)
        with patch.object(budget.time,'monotonic',side_effect=lambda:clock[0]):
            with self.assertRaises(TimeoutError):service.receive_frame(Socket(),deadline=101.)
        self.assertGreater(timeouts[0],timeouts[-1])
        self.assertLess(data.tell(),8)

    def test_model_keeps_candidate_budget_under_shared_pool_deadline(self):
        api=ModuleType('cost_model_ttgir.api');api.Predictor=Mock(return_value='predictor')
        config={'analysis_timeout_seconds':9,'ttgir_timeout_seconds':3,
                'pool_deadline_seconds':15}
        with patch.object(resources,'prediction_config',return_value=dict(config)),\
             patch.object(resources,'_model_package'),patch.dict('sys.modules',{'cost_model_ttgir.api':api}):
            self.assertEqual(resources.create_predictor(),'predictor')
        actual=api.Predictor.call_args.args[0]
        self.assertEqual(actual,{'analysis_timeout_seconds':9,'ttgir_timeout_seconds':3})

    def test_model_deadline_kills_the_service_and_its_child(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'model_worker.py').write_text('''import subprocess,sys,time
from pathlib import Path
child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
Path(__file__).with_name('child-pid').write_text(str(child.pid))
time.sleep(30)
''')
            worker=model_service.ModelService(root,1,'fast')
            begin=time.monotonic()
            try:
                with self.assertRaises(TimeoutError):
                    worker.predict(root/'request.json',root/'output.json',root/'progress.json',
                                   begin+.75,'fast')
                self.assertLess(time.monotonic()-begin,2.)
                self.assertIsNotNone(worker.process.poll())
                child=int((root/'child-pid').read_text())
                status=Path('/proc/%d/stat'%child)
                for _ in range(100):
                    try:stat=status.read_text().rsplit(')',1)[-1].split()
                    except FileNotFoundError:break
                    if stat and stat[0]=='Z':break
                    time.sleep(.01)
                else:self.fail('Model scorer child survived deadline cancellation')
            finally:worker.close()


if __name__=='__main__':unittest.main()

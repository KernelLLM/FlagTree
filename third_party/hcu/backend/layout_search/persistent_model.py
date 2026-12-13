"""Process-local bounded registry of warm CPU model services.

Each service serializes requests, owns <=8 scorers, and has an independent
process group. Deadline/cancellation destroys that entire group, not just the
coordinator. No service survives the owning compiler process at normal exit.
"""
import atexit
from collections import OrderedDict
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import uuid
from .model_transport import send_frame, receive_frame
from .budget import check_deadline, remaining

_services=OrderedDict()
_registry_lock=threading.RLock()
_active_gate=threading.BoundedSemaphore(1)


class ModelService:
    def __init__(self,root,jobs,output_mode):
        self.lock=threading.Lock();self.closed=False
        self.directory=Path(tempfile.mkdtemp(prefix='hcu-layout-model-'))
        self.log=self.directory/'worker.log'
        self.control,child=socket.socketpair()
        command=[sys.executable,'-B',str(root/'model_worker.py'),'--root',str(root),
                 '--jobs',str(jobs),'--output-mode',output_mode,'--server-fd',str(child.fileno())]
        environment=dict(os.environ,HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
        try:
            with self.log.open('wb') as log:
                self.process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=environment,
                    start_new_session=True,pass_fds=(child.fileno(),))
        except BaseException:
            self.control.close();raise
        finally:child.close()
    def close(self):
        if self.closed:return
        self.closed=True
        try:self.control.close()
        except OSError:pass
        # Also kills descendants after a coordinator crash.
        try:os.killpg(self.process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        self.process.wait()
    def predict(self,source,output,progress,deadline,output_mode):
        if not self.lock.acquire(timeout=remaining(deadline)):
            raise TimeoutError('Model deadline expired waiting for warm service')
        try:
            if self.closed or self.process.poll() is not None:raise RuntimeError('Warm model service unavailable; log='+str(self.log))
            self.control.settimeout(remaining(deadline))
            nonce=uuid.uuid4().hex
            send_frame(self.control,{'command':'predict','request':str(source.resolve()),'output':str(output.resolve()),
                'progress':str(progress.resolve()),'output_mode':output_mode,'nonce':nonce,'deadline':deadline}, deadline=deadline)
            response=receive_frame(self.control,deadline=deadline)
            if response.get('nonce')!=nonce or not response.get('ok'):
                raise RuntimeError('Model service failed: '+str(response)+'; log='+str(self.log))
            result=json.loads(output.read_text());check_deadline(deadline)
            adapter=result.get('compiler_scoring_adapter',{})
            if adapter.get('unfinished_scores') or adapter.get('budget_exhausted'):
                self.close()
            result.setdefault('compiler_scoring_adapter',{})['service_log']=str(self.log)
            return result
        except BaseException:
            self.close();raise
        finally:
            self.lock.release()


def predict(root,jobs,output_mode,source,output,progress,deadline):
    # Output policy is request-local. Fast/evidence share the same warm pool,
    # but never share entries whose payload differs by policy.
    check_deadline(deadline)
    # A service belongs to this process's immutable model snapshot. Source and
    # calibration identities are still verified by Predictor and prepared-cache
    # contracts; compute them in isolated scorers, never on the waiting client.
    key=(str(root.resolve()),jobs)
    if not _active_gate.acquire(timeout=remaining(deadline)):
        raise TimeoutError('Model deadline expired waiting for the bounded scorer pool')
    try:
        with _registry_lock:
            server=_services.get(key)
            if server is None or server.closed or server.process.poll() is not None:
                for other in _services.values():other.close()
                _services.clear()
                check_deadline(deadline)
                server=ModelService(root,jobs,output_mode);_services[key]=server
        return server.predict(source,output,progress,deadline,output_mode)
    finally:
        _active_gate.release()


def close_services():
    with _registry_lock:
        for service in _services.values():service.close()
        _services.clear()

atexit.register(close_services)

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
import shutil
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
        self.owner = os.getpid()
        self.lock=threading.Lock();self.closed=False
        self.directory=Path(tempfile.mkdtemp(prefix='hcu-layout-model-'))
        self.log=self.directory/'worker.log'
        try:
            self.control, child = socket.socketpair()
            with child, self.log.open('wb') as log:
                command=[sys.executable,'-B',str(root/'model_worker.py'),'--root',str(root),
                         '--jobs',str(jobs),'--output-mode',output_mode,'--server-fd',str(child.fileno())]
                environment=dict(os.environ,HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
                self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                                start_new_session=True, pass_fds=(child.fileno(),))
        except BaseException:
            if hasattr(self, 'control'):
                self.control.close()
            shutil.rmtree(self.directory, ignore_errors=True)
            raise

    def close(self):
        if self.closed:return
        self.closed=True
        try:self.control.close()
        except OSError:pass
        if os.getpid() != self.owner:
            return
        # Also kills descendants after a coordinator crash.
        try:os.killpg(self.process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        self.process.wait()
        if not self.log.exists() or self.log.stat().st_size == 0:
            shutil.rmtree(self.directory, ignore_errors=True)

    def predict(self,source,output,progress,deadline,output_mode,*,request_digest=None):
        if not self.lock.acquire(timeout=remaining(deadline)):
            raise TimeoutError('Model deadline expired waiting for warm service')
        try:
            if self.closed or self.process.poll() is not None:raise RuntimeError('Warm model service unavailable; log='+str(self.log))
            self.control.settimeout(remaining(deadline))
            nonce=uuid.uuid4().hex
            send_frame(self.control,{'command':'predict','request':str(source.resolve()),'output':str(output.resolve()),
                'request_digest':request_digest,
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


def _service(root, jobs, output_mode, deadline):
    # Fast/evidence share one isolated pool. Requests carry their own policy.
    key = str(root.resolve()), jobs
    with _registry_lock:
        server = _services.get(key)
        if server is None or server.closed or server.process.poll() is not None:
            close_services()
            check_deadline(deadline)
            server = ModelService(root, jobs, output_mode)
            _services[key] = server
        return server


def preload(root, jobs, output_mode, deadline):
    """Overlap CPU calibration loading with the mandatory official JIT."""
    if not _active_gate.acquire(blocking=False):
        return
    try:
        if not _services:
            _service(root, jobs, output_mode, deadline)
    except (OSError, TimeoutError):
        # A failed speculative start is retried at the ordinary score gate.
        pass
    finally:
        _active_gate.release()


def predict(root,jobs,output_mode,source,output,progress,deadline,*,request_digest=None):
    check_deadline(deadline)
    if not _active_gate.acquire(timeout=remaining(deadline)):
        raise TimeoutError('Model deadline expired waiting for the bounded scorer pool')
    try:
        server = _service(root, jobs, output_mode, deadline)
        return server.predict(source,output,progress,deadline,output_mode,request_digest=request_digest)
    finally:
        _active_gate.release()


def close_services():
    with _registry_lock:
        for service in _services.values():service.close()
        _services.clear()


def _after_fork():
    # A child cannot inherit a thread's held locks or use the parent's request
    # socket, and its atexit handler must never kill the parent's scorers.
    global _active_gate, _registry_lock
    _active_gate = threading.BoundedSemaphore(1)
    _registry_lock = threading.RLock()
    close_services()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)
atexit.register(close_services)

"""One warm, crash-isolated CPU scoring service per compiler process."""
import atexit
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import uuid

from .budget import check_deadline, remaining
from .model_transport import send_frame, receive_frame
from .persistent_workers import process_identity, terminate_process_group


# The socket carries one request at a time. Hold the same lock across service
# selection and the exchange so a different job count cannot evict a busy pool.
_gate = threading.Lock()
_service = None


class ModelService:
    def __init__(self, root, jobs):
        self.key = root.resolve(), jobs
        self.owner = os.getpid()
        self.closed = False
        self.directory = Path(tempfile.mkdtemp(prefix='hcu-layout-model-'))
        self.log = self.directory / 'worker.log'
        try:
            self.control, child = socket.socketpair()
            with child, self.log.open('wb') as log:
                command = [sys.executable, '-B', str(root / 'model_worker.py'), '--root', str(root),
                           '--jobs', str(jobs), '--server-fd', str(child.fileno())]
                environment = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
                self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                                start_new_session=True, pass_fds=(child.fileno(),))
        except BaseException:
            if hasattr(self, 'control'):
                self.control.close()
            shutil.rmtree(self.directory, ignore_errors=True)
            raise
        self.start_identity = process_identity(self.process.pid)

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.control.close()
        except OSError:
            pass
        if os.getpid() != self.owner:
            return
        terminate_process_group(self.process, self.start_identity)
        try:
            if self.log.stat().st_size:
                return
        except FileNotFoundError:
            pass
        shutil.rmtree(self.directory, ignore_errors=True)

    def predict(self, source, output, progress, deadline, output_mode, *, request_digest=None):
        try:
            nonce = uuid.uuid4().hex
            send_frame(self.control, {
                'command': 'predict', 'request': str(source.resolve()), 'output': str(output.resolve()),
                'progress': str(progress.resolve()), 'request_digest': request_digest,
                'output_mode': output_mode, 'nonce': nonce, 'deadline': deadline,
            }, deadline=deadline)
            response = receive_frame(self.control, deadline=deadline)
            if response.get('nonce') != nonce or not response.get('ok'):
                raise RuntimeError(f'Model service failed: {response}; log={self.log}')
            result = json.loads(output.read_text())
            check_deadline(deadline)
            adapter = result.setdefault('compiler_scoring_adapter', {})
            if adapter.get('unfinished_scores') or adapter.get('budget_exhausted'):
                self.close()
            adapter['service_log'] = str(self.log)
            return result
        except BaseException:
            self.close()
            raise


def _get_service(root, jobs, deadline):
    global _service
    # Fast and evidence requests carry their own policy and share calibration.
    if _service is not None:
        if _service.key == (root.resolve(), jobs) and not _service.closed and _service.process.poll() is None:
            return _service
        _service.close()
    check_deadline(deadline)
    _service = ModelService(root, jobs)
    return _service


def preload(root, jobs, deadline):
    """Overlap CPU calibration loading with the mandatory official JIT."""
    if not _gate.acquire(blocking=False):
        return
    try:
        if _service is None or _service.closed:
            _get_service(root, jobs, deadline)
    except OSError:
        # A failed speculative start is retried at the ordinary score gate.
        pass
    finally:
        _gate.release()


def predict(root, jobs, output_mode, source, output, progress, deadline, *, request_digest=None):
    if not _gate.acquire(timeout=remaining(deadline)):
        raise TimeoutError('Model deadline expired waiting for the bounded scorer pool')
    try:
        service = _get_service(root, jobs, deadline)
        return service.predict(source, output, progress, deadline, output_mode, request_digest=request_digest)
    finally:
        _gate.release()


def close_services():
    global _service
    with _gate:
        if _service is not None:
            _service.close()
            _service = None


def _after_fork():
    # Discard inherited locks and sockets without killing the parent's scorers.
    global _gate
    _gate = threading.Lock()
    close_services()


if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_after_fork)
atexit.register(close_services)

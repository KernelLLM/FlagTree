"""Bounded crash-isolated native servers; no GPU/native imports in the client.

Only filenames cross the control pipe. Native stdout/stderr go to each task's
own log, so compiler diagnostics cannot corrupt the response protocol.
"""
from __future__ import annotations
import weakref
from contextlib import contextmanager
import json
import os
from pathlib import Path
import queue
import select
import signal
import subprocess
import sys
import threading
import traceback
from .budget import check_deadline, remaining
from .parallelism import MAX_NATIVE_JOBS


class WorkerFailure(RuntimeError):
    pass


def process_identity(pid):
    try:
        text = Path('/proc/%d/stat' % pid).read_text()
        return text.rsplit(')', 1)[1].split()[19]
    except (FileNotFoundError, IndexError):
        return None


def terminate_process_group(process, start_identity):
    current = process_identity(process.pid)
    # A reaped leader can still have compiler children in its process group.
    # Linux reserves that group id while those children exist.
    if start_identity is not None and current in (None, start_identity):
        try: os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError: pass
    return process.wait()


class WorkerSlot:
    def __init__(self, command, directory, environment, *, max_requests=256):
        self.command, self.directory = list(command), Path(directory)
        self.environment, self.max_requests = dict(environment), max_requests
        self.process = None
        self.control = None
        self.requests = 0
        self.buffer = b''
        self.generations = 0
        self.start_identity = None
        self.last_returncode = None

    def _start(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        read_fd, write_fd = os.pipe()
        os.set_inheritable(write_fd, True)
        try:
            with (self.directory / 'server.log').open('ab') as log:
                self.process = subprocess.Popen(self.command + ['--serve', '--control-fd', str(write_fd)],
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=(write_fd,), env=self.environment, start_new_session=True, bufsize=0)
        except BaseException:
            os.close(read_fd)
            raise
        finally:
            os.close(write_fd)
        self.control, self.requests, self.buffer = read_fd, 0, b''
        self.start_identity = process_identity(self.process.pid)
        self.generations += 1

    def close(self):
        process, self.process = self.process, None
        if process is not None:
            try:
                if process.stdin is not None:
                    process.stdin.close()
                self.last_returncode = terminate_process_group(process, self.start_identity)
            finally:
                if self.control is not None:
                    os.close(self.control);self.control=None
                self.buffer=b''

    def prepare(self):
        """Called under the pool lock so shutdown cannot race a restart."""
        if self.process is None or self.process.poll() is not None or self.requests >= self.max_requests:
            self.close()
            self._start()

    def execute(self, request, response, log, deadline):
        message = {'request': str(request), 'response': str(response), 'log': str(log)}
        try:
            check_deadline(deadline)
            if self.process is None:
                raise WorkerFailure('Native worker is closed')
            self.process.stdin.write((json.dumps(message) + '\n').encode())
            self.process.stdin.flush()
            self.requests += 1
            while b'\n' not in self.buffer:
                ready, _, _ = select.select([self.control], [], [], remaining(deadline))
                if not ready:
                    raise TimeoutError('Persistent native worker timed out')
                chunk = os.read(self.control, 65536)
                if not chunk:
                    raise WorkerFailure('Native server exited without acknowledgement')
                self.buffer += chunk
                if len(self.buffer) > 1 << 20:
                    raise WorkerFailure('Oversized native acknowledgement')
            line, self.buffer = self.buffer.split(b'\n', 1)
            result = json.loads(line)
            if result.get('request') != str(request):
                raise WorkerFailure('Foreign native acknowledgement')
            check_deadline(deadline)
            return result
        except BaseException as error:
            self.close()
            error.returncode=self.last_returncode
            raise


def _close_slots(slots):
    # The finalizer retains slots, never their pool/collection owner. A bound
    # atexit method would pin every discarded model-free collection until exit.
    for slot in slots:
        try:slot.close()
        except Exception:pass


def prewarm(lifetime, directory, size, deadline):
    if os.environ.get('HCU_LAYOUT_WORKER_MODE', 'persistent') != 'persistent':
        return None
    pool = lifetime.enter_context(NativeWorkerPool(directory, size=size, preload=True))
    try:
        pool.start(deadline)
    except OSError:
        # The search may retry with its smaller ordinary pool.
        pool.close()
        return None
    return pool


class NativeWorkerPool:
    def __init__(self, directory, *, size=2, command=None, environment=None, max_requests=256, preload=False):
        if type(size) is not int or not 1 <= size <= MAX_NATIVE_JOBS:
            raise ValueError(f'Native worker count must be between 1 and {MAX_NATIVE_JOBS}')
        command = command or [sys.executable, '-B', '-m', 'triton.backends.hcu.layout_search.candidate_worker']
        if preload:
            command = [*command, '--preload']
        environment = environment or dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                                           PYTHONDONTWRITEBYTECODE='1')
        self.slots = [WorkerSlot(command, Path(directory) / ('server-%d' % i), environment,
                                 max_requests=max_requests) for i in range(size)]
        # Serial discovery and validation reuse one warm process. A spare
        # slot is only started when concurrent lowering actually needs it.
        self.available = queue.LifoQueue()
        for slot in reversed(self.slots): self.available.put(slot)
        self.closed = False
        self.lock = threading.Lock()
        self._finalizer=weakref.finalize(self,_close_slots,self.slots)

    def start(self, deadline):
        """Start the isolated interpreters without submitting candidate work."""
        with self.lock:
            if self.closed:
                raise WorkerFailure('Native pool is closed')
            for slot in self.slots:
                check_deadline(deadline)
                slot.prepare()

    def execute(self, request, response, log, *, deadline, preferred_pid=None):
        check_deadline(deadline)
        if self.closed: raise WorkerFailure('Native pool is closed')
        slot = None
        if preferred_pid is not None:
            with self.lock:
                ready = []
                while True:
                    try: ready.append(self.available.get_nowait())
                    except queue.Empty: break
                if ready:
                    slot = next((candidate for candidate in ready if candidate.process is not None and
                                 candidate.process.pid == preferred_pid), ready[0])
                    for candidate in ready:
                        if candidate is not slot: self.available.put(candidate)
        if slot is None:
            try: slot = self.available.get(timeout=remaining(deadline))
            except queue.Empty: raise TimeoutError('Native pool queue deadline expired')
        try:
            with self.lock:
                if self.closed: raise WorkerFailure('Native pool is closed')
                check_deadline(deadline)
                slot.prepare()
            return slot.execute(request, response, log, deadline)
        finally:
            self.available.put(slot)

    def close(self):
        with self.lock:
            if self.closed: return
            self.closed = True
        self._finalizer.detach()
        for slot in self.slots: slot.close()

    def __enter__(self): return self
    def __exit__(self, *args): self.close()


def _flush_native_output():
    # Python flush() does not flush a C extension's buffered printf/fprintf.
    import ctypes
    ctypes.CDLL(None).fflush(None)


@contextmanager
def task_output(path):
    """Redirect Python and C++ writes, not just Python's sys.stdout object."""
    sys.stdout.flush(); sys.stderr.flush(); _flush_native_output()
    saved = os.dup(1), os.dup(2)
    try:
        with open(path, 'ab', buffering=0) as stream:
            os.dup2(stream.fileno(), 1); os.dup2(stream.fileno(), 2)
            yield
    finally:
        try:
            sys.stdout.flush(); sys.stderr.flush(); _flush_native_output()
        finally:
            os.dup2(saved[0], 1); os.dup2(saved[1], 2)
            os.close(saved[0]); os.close(saved[1])


def serve(handler, control_fd):
    """Server for a stateful handler; every request retains a truthful status."""
    def terminate(signum, frame):
        signal.signal(signum, signal.SIG_DFL)
        try: os.killpg(os.getpgrp(), signum)
        except ProcessLookupError: pass
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    # A killed coordinator must not orphan a server or its clang children.
    if sys.platform.startswith('linux'):
        import ctypes
        parent = os.getppid()
        ctypes.CDLL(None).prctl(1, signal.SIGTERM)
        if os.getppid() != parent: terminate(signal.SIGTERM, None)
    from .candidates import write_record
    with os.fdopen(control_fd, 'wb', buffering=0) as control:
        for line in sys.stdin.buffer:
            item = json.loads(line)
            ack = {'request': item['request'], 'pid': os.getpid(), 'returncode': 0}
            with task_output(item['log']):
                try:
                    request = json.loads(Path(item['request']).read_text())
                    response = handler(request)
                    write_record(item['response'], response)
                except Exception as error:
                    traceback.print_exc()
                    ack.update(returncode=1, error_type=type(error).__name__, reason=str(error))
                    if isinstance(error, OSError):
                        ack['errno'] = error.errno
            control.write((json.dumps(ack) + '\n').encode())

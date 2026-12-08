"""Keep the verified seed and its port prices alive through domain narrowing."""

from contextlib import contextmanager
import os
import select
import subprocess
from tempfile import TemporaryFile

from wave_policy import generation_timeout


class PortSession:
    def __init__(self, worker, log, catalogue, graph):
        self.worker = worker
        self.log = log
        self.catalogue_path = catalogue
        self.graph_path = graph

    def _read(self, expected, path, *, allow_legacy=False):
        ready, _, _ = select.select([self.worker.stdout], [], [], generation_timeout(180))
        if not ready:
            raise RuntimeError("Native port probe did not respond")
        status = self.worker.stdout.readline()
        if status != expected:
            # Older probes exit with status 2 for a command they do not support.
            if allow_legacy and not status and self.worker.wait(timeout=generation_timeout(5)) == 2:
                return None
            self.log.seek(0)
            reason = self.log.read(2048).decode(errors="replace")
            raise RuntimeError(f"Native port probe failed: {reason}")
        data = path.read_bytes()
        path.unlink()
        return data

    def catalogue(self):
        return self._read(b"catalogue\n", self.catalogue_path, allow_legacy=True)

    def graph(self):
        self.worker.stdin.write(b"graph\n")
        self.worker.stdin.flush()
        data = self._read(b"graph\n", self.graph_path)
        if self.worker.wait(timeout=generation_timeout(5)):
            raise RuntimeError("Native port probe failed after graph output")
        return data


@contextmanager
def port_session(probe, source, directory, dot_facts):
    catalogue = directory / "catalogue.port.json"
    graph = directory / "narrowed.port.json"
    domains = directory / "domains.json"
    env = os.environ | {"LAYOUT_MIXED_RANK_TWO_CAP": "0"}
    for name in ("LAYOUT_BUDGET_CATALOGUE", "LAYOUT_BUDGET_DOMAINS", "LAYOUT_BUDGET_DOT_FACTS"):
        env.pop(name, None)
    if dot_facts:
        env["LAYOUT_BUDGET_DOT_FACTS"] = "1"
    with TemporaryFile() as log:
        command = [probe, source, "--budgeted-port-session", catalogue, domains, graph]
        with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as worker:
            try:
                yield PortSession(worker, log, catalogue, graph)
            finally:
                if worker.poll() is None:
                    worker.kill()

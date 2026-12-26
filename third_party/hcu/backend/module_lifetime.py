"""Ownership for selected HCU code objects and the graphs that use them."""

from contextvars import ContextVar
from functools import partial
import logging
import os
import sys

from triton.compiler.compiler import CompiledKernel


_capture = ContextVar('hcu_module_capture', default=None)
_log = logging.getLogger(__name__)


def _retire(unload, module, device, launched):
    try:
        unload(module, device, launched)
    except Exception:
        # The driver must not unload if synchronization fails. A poisoned
        # context (or its already-destroyed device) is left to process cleanup.
        _log.warning('Unable to retire selected HCU module on device %s', device, exc_info=True)


class SelectedKernel(CompiledKernel):
    """Keep independently loaded code alive for as long as its launcher."""

    def _load_binary(self, utils, device, check_threads):
        launcher, self._run = self._run, None
        module, function, n_regs, n_spills, max_threads = utils.load_owned_binary(
            self.name, self.kernel, self.metadata.shared, device)
        try:
            check_threads(max_threads)
            owner = HIPModule(module, device, utils.unload_binary, utils.is_stream_capturing)
        except BaseException:
            _retire(utils.unload_binary, module, device, False)
            raise
        self._run = partial(owner.launch, launcher)
        self.module, self.function = module, function
        self.n_regs, self.n_spills, self.n_max_threads = n_regs, n_spills, max_threads


class HIPModule:
    """Own one HIP module; the launcher and managed graphs take strong leases.

    Borrowed native handles must not be launched outside the owning launcher.
    An external graph has no lease callback, so pin those modules until process
    exit. Leaving one loaded is safer than freeing code a graph can still replay.
    """

    def __init__(self, module, device, unload, is_capturing):
        self._pid = os.getpid()
        self._device = device
        self._unload = unload
        self._is_capturing = is_capturing
        self._launched = self._pinned = False
        self._module = module

    def launch(self, launcher, grid_x, grid_y, grid_z, stream, *args):
        if grid_x and grid_y and grid_z:
            self.track_launch(stream)
        return launcher(grid_x, grid_y, grid_z, stream, *args)

    def track_launch(self, stream):
        self._launched = True
        if self._pinned:
            return
        capture = _capture.get()
        if capture is not None and capture[0] == stream:
            capture[1].add(self)
        elif self._is_capturing(stream) is not False:
            # Capturing in an external graph, or unable to check. Synchronizing
            # now or in the finalizer cannot rule out *future* graph replays.
            self._pinned = True

    def __del__(self):
        if not hasattr(self, '_module') or self._pinned or sys is None or sys.is_finalizing() or os.getpid() != self._pid:
            return
        retired = (self._unload, self._module, self._device, self._launched)
        capture = _capture.get()
        if capture is not None:
            # An unrelated module could die during capture. Synchronization
            # must not be attempted until torch has ended the capture.
            capture[2].append(retired)
        else:
            _retire(*retired)


class _OwnedGraph:
    def __init__(self, graph, keepalive):
        self._graph = graph
        self._keepalive = tuple(keepalive)
        self._modules = set()

    def replay(self):
        self._graph.replay()

    def reset(self):
        if self._graph is not None:
            # Drop the native graph/executable first; leases can't be kept on
            # a Torch graph's __dict__, which can die before its native handle.
            self._graph.reset()
            self._graph = None
            self._modules.clear()
            self._keepalive = ()

    def __del__(self):
        if (self._modules or self._keepalive) and sys is not None and not sys.is_finalizing():
            try:
                self.reset()
            except Exception:
                for module in self._modules:
                    module._pinned = True
                _log.warning('Unable to reset HCU graph; retaining its modules', exc_info=True)


def capture_graph(invoke, *, stream=None, keepalive=()):
    """Own selected modules and graph-bound resources (e.g. timing events)."""
    import torch

    graph = _OwnedGraph(torch.cuda.CUDAGraph(), keepalive)
    deferred = []
    try:
        with torch.cuda.graph(graph._graph, stream=stream):
            active = torch.cuda.current_stream().cuda_stream
            token = _capture.set((active, graph._modules, deferred))
            try:
                invoke()
            finally:
                _capture.reset(token)
    finally:
        enclosing = _capture.get()
        if enclosing is not None:
            enclosing[2].extend(deferred)
        else:
            for retired in deferred:
                _retire(*retired)
    return graph

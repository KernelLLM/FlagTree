"""Ownership for selected HCU code objects and the graphs that use them."""

from contextvars import ContextVar
from functools import lru_cache, partial
import ctypes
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


class _HIPRuntime:
    """Resolve ownership APIs only for independently loaded search results."""

    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        try:
            self.lib.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
            self.lib.hipSetDevice.argtypes = [ctypes.c_int]
            self.lib.hipDeviceSynchronize.argtypes = []
            self.lib.hipModuleUnload.argtypes = [ctypes.c_void_p]
            self.lib.hipGetErrorString.argtypes = [ctypes.c_int]
            self.lib.hipGetErrorString.restype = ctypes.c_char_p
        except AttributeError as error:
            raise RuntimeError('HIP runtime cannot release independently loaded modules') from error
        self.capture = getattr(self.lib, 'hipStreamIsCapturing', None)
        if self.capture is not None:
            self.capture.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]

    def is_stream_capturing(self, stream):
        status = ctypes.c_int()
        if self.capture is None or self.capture(stream, ctypes.byref(status)):
            return None
        return bool(status.value)

    def _check(self, status):
        if status:
            message = self.lib.hipGetErrorString(status)
            raise RuntimeError(message.decode(errors='replace') if message else f'HIP error {status}')

    def unload_binary(self, module, device, synchronize):
        # Finalizers may run on a thread with another current device.
        previous = ctypes.c_int()
        self._check(self.lib.hipGetDevice(ctypes.byref(previous)))
        if previous.value != device:
            self._check(self.lib.hipSetDevice(device))
        try:
            if synchronize:
                self._check(self.lib.hipDeviceSynchronize())
            self._check(self.lib.hipModuleUnload(module))
        finally:
            if previous.value != device:
                self._check(self.lib.hipSetDevice(previous.value))


@lru_cache(maxsize=1)
def _runtime():
    from ..driver import _get_path_to_hip_runtime_dylib
    return _HIPRuntime(_get_path_to_hip_runtime_dylib())


class SelectedKernel(CompiledKernel):
    """Keep independently loaded code alive for as long as its launcher."""

    def _init_handles(self):
        if self.module is not None:
            return
        from triton.runtime.driver import driver
        device = driver.active.get_current_device()
        runtime = _runtime()
        try:
            super()._init_handles()
            owner = HIPModule(self.module, device, runtime.unload_binary, runtime.is_stream_capturing)
        except BaseException:
            if self.module is not None:
                _retire(runtime.unload_binary, self.module, device, False)
                self.module = self.function = None
            raise
        self._owner, self._launcher = owner, self._run
        self._run = partial(owner.launch, self._run)

    def launch_plan(self, grid):
        return grid, (), (), ()

    def bind_checked_launch(self, physical):
        """For callers that already verified the logical grid and live ABI."""
        from triton import knobs
        regular = super().__getitem__(physical)
        launcher = self._launcher
        if (not all(physical) or launcher.global_scratch_size or launcher.profile_scratch_size
                or getattr(self.metadata, 'debug_enabled', False)
                or getattr(self.metadata, 'debug_launch_hidden_arg', False)):
            return regular

        x, y, z = physical
        cooperative, launch = launcher.launch_cooperative_grid, launcher.launch
        track, function, metadata = self._owner.track_launch, self.function, self.packed_metadata

        def run(*args, stream):
            # Profilers may attach after preloading. Preserve the full launcher
            # whenever a hook could observe metadata or launch arguments.
            enter, leave = knobs.runtime.launch_enter_hook, knobs.runtime.launch_exit_hook
            if ((enter is not None and (type(enter) is not knobs.HookChain or enter.calls))
                    or (leave is not None and (type(leave) is not knobs.HookChain or leave.calls))):
                return regular(*args, stream=stream)
            track(stream)
            return launch(cooperative, x, y, z, stream, function, None, None, metadata, None, None, None, *args)

        return run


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

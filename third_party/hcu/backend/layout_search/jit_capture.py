"""Capture an operator by executing its ordinary JIT launches on real inputs."""
from __future__ import annotations
import inspect
from pathlib import Path
import textwrap
from contextlib import contextmanager
from functools import partial
from .budget import check_deadline
from .contracts import ContractError, OperatorGraph, UnsupportedScope, identity
from .frontend import TensorRegistry, export_jit_specialization, run_official_jit
from .host import HostExtraction, binding_snapshot


def entry_source_identity(function, source):
    return identity((function.__module__, function.__qualname__, source))


@contextmanager
def observe_host_effects(*, ignore=lambda: False, fixture=None):
    """Observe payload reads and device work outside ordinary JIT launches."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    effects=set()
    def tensors(value):
        if isinstance(value,torch.Tensor):yield value
        elif isinstance(value,dict):
            for child in value.values():yield from tensors(child)
        elif isinstance(value,(tuple,list)):
            for child in value:yield from tensors(child)
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            if fixture is not None and not ignore():
                fixture.before_host_op(func, args, kwargs)
            result=func(*args,**(kwargs or {}))
            if ignore():return result
            schema=func._schema;name=schema.name
            if fixture is not None and name.startswith('aten::empty'):
                fixture.allocated(result)
            device_work=any(value.device.type=='cuda' for value in tensors((args,kwargs,result)))
            alias_view=not schema.is_mutable and schema.returns and all(r.alias_info is not None for r in schema.returns)
            if name=='aten::_local_scalar_dense' or (device_work and not alias_view and not name.startswith('aten::empty')):
                effects.add(name)
            return result
    with Observe():yield effects


class JITHostExtractor:
    def __init__(self, directory, *, exporter=None, deadline=None, fixture=None):
        self.fixture = fixture
        self.launch_count = 0
        self.directory = Path(directory)
        self.exporter = partial(export_jit_specialization, _specializations={}) if exporter is None else exporter
        self.registry = TensorRegistry()
        self.exports = []
        self.functions = []
        self.compiled_kernels = {}
        self.stream = None
        self.devices = set()
        self.deadline = deadline
        self.inside_jit = False
        self.optimization_error = None
        self.original_completed = False

    def _check_deadline(self):
        if self.deadline is not None:
            check_deadline(self.deadline)

    def run_jit(self, function, args, grid, warmup, kwargs):
        from triton.runtime._layout_region import require_marker, LayoutTuneError, operator_boundary
        if operator_boundary.get() is not None:
            if warmup:
                raise LayoutTuneError("Warmup inside a tuning boundary is unsupported")
            require_marker(function, self.launch_count + 1)
            if function.pre_run_hooks:
                raise LayoutTuneError("Cannot isolate JIT launch hooks")
        if self.fixture is not None:
            self.fixture.before_launch(args, kwargs)
        self.launch_count += 1
        self.inside_jit=True
        try:return self._capture_jit(function,args,grid,warmup,kwargs)
        finally:self.inside_jit=False

    def _capture_jit(self, function, args, grid, warmup, kwargs):
        import torch
        stream = (torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream)
        if self.fixture is not None and stream != self.fixture.stream:
            raise UnsupportedScope('Cross-stream HCU operator cannot be isolated')
        self.devices.add(stream[0])
        if self.stream is None: self.stream = stream
        if stream != self.stream or warmup:
            self.optimization_error = UnsupportedScope('Multi-stream or warmup host retains ordinary JIT')
        actual_grid = []
        def capture_grid(bound):
            result = grid(bound) if callable(grid) else grid
            actual_grid.append(tuple(result))
            return result
        # Official execution errors propagate. Export errors only disable layout
        # optimization; they must not abort the rest of an otherwise valid host.
        kernel = run_official_jit(function,args,capture_grid,kwargs,warmup=warmup)
        if self.fixture is not None:
            self.fixture.launches.append((function, args, actual_grid[0], dict(kwargs)))
        if self.optimization_error is not None: return kernel
        try:
            names = function.signature.parameters
            binding = function.signature.bind(*args, **{k:v for k,v in kwargs.items() if k in names})
            binding.apply_defaults()
            options = {k:v for k,v in kwargs.items() if k not in names}
            if len(actual_grid)!=1: raise ContractError('Official JIT did not perform exactly one launch')
            callsite = 'call%d'%len(self.exports)
            exported = self.exporter(function,dict(binding.arguments),actual_grid[0],
                self.directory/callsite,callsite=callsite,options=options,
                compiled_kernel=kernel,tensor_registry=self.registry)
            self.compiled_kernels[callsite] = kernel
            self.exports.append(exported); self.functions.append(function)
        except Exception as error:
            self.optimization_error = error
        return kernel

    def extract(self, function, inputs):
        from . import _require_enabled
        _require_enabled()
        self._check_deadline()
        from triton.runtime._layout_region import active_layout_region
        import torch
        if active_layout_region.get() is not None:
            raise UnsupportedScope('Nested operator capture is not supported')
        bound = inspect.signature(function).bind(**inputs); bound.apply_defaults()
        self.input_specs = {}
        source = ''
        try:
            self.input_specs = self.registry.convert(dict(bound.arguments))
            source = textwrap.dedent(inspect.getsource(function))
        except Exception as error:
            self.optimization_error = error
        token = active_layout_region.set(self)
        try:
            host_returned = False
            try:
                with observe_host_effects(ignore=lambda: self.inside_jit, fixture=self.fixture) as host_effects:
                    self.result = function(*bound.args, **bound.kwargs)
                host_returned = True
            finally:
                # Drain the original device work before success, fallback, or
                # an exception can let the caller restore its fixture.
                if host_returned:
                    self.devices.add(torch.cuda.current_device())
                for device in sorted(self.devices):
                    torch.cuda.synchronize(device)
            self.original_completed = True
            if not self.launch_count:
                from triton.runtime._layout_region import LayoutTuneError
                raise LayoutTuneError(f'{function.__qualname__}: operator boundary contains no Triton launch')
            if self.optimization_error is not None:
                raise UnsupportedScope('Ordinary host retained: '+str(self.optimization_error)) from self.optimization_error
            self._check_deadline()
        finally:
            active_layout_region.reset(token)
        if not self.exports:
            raise UnsupportedScope('No ordinary JIT launches in the operator')
        guards = [('function-source', function, None, source)]
        closure = inspect.getclosurevars(function)
        for name, value in closure.globals.items():
            guards.append(('mapping', function.__globals__, name, binding_snapshot(value)))
        for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
            guards.append(('cell', cell, name, binding_snapshot(cell.cell_contents)))
        for kernel in self.functions:
            guards.append(('jit-source', kernel, None, kernel.src))
        calls = tuple(export.call for export in self.exports)
        controls = tuple(control for export in self.exports for control in export.controls)
        result_spec = self.registry.convert(self.result)
        graph = OperatorGraph(entry_source_identity(function, source),
            calls, (), tuple(call.id for call in calls), tuple(self.registry.tensors.values()), controls)
        return HostExtraction(graph, {export.call.id: export.source for export in self.exports},
            tuple(self.exports), result_spec, tuple(guards), tuple(self.functions),tuple(sorted(host_effects)))

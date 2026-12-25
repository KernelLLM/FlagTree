"""Private storage-preserving inputs and replay of captured launch sites."""

from .benchmark_state import (AdapterError, StorageSnapshot, require_disjoint_storages,
                              storage_bytes, tensors)
from .contracts import UnsupportedScope


def _map_inputs(value, copy_tensor):
    import torch
    if isinstance(value, torch.Tensor):
        return copy_tensor(value)
    if type(value) in (tuple, list):
        return type(value)(_map_inputs(item, copy_tensor) for item in value)
    if type(value) is dict:
        return {key: _map_inputs(item, copy_tensor) for key, item in value.items()}
    if value is None or type(value) in (bool, float, int, str):
        return value
    raise UnsupportedScope(f"Cannot isolate operator argument {type(value).__name__}")


def private_inputs(arguments):
    """Copy each allocation once, including gaps and all overlapping views."""
    import torch
    copies = {}
    views = {}

    def clone(tensor):
        if tensor.layout != torch.strided or tensor.is_conj() or tensor.is_neg():
            raise UnsupportedScope("Expected ordinary strided tensor views")
        if id(tensor) in views:
            return views[id(tensor)]
        handle = tensor.untyped_storage()._cdata
        if handle not in copies:
            copies[handle] = storage_bytes(tensor).clone()
        view = torch.empty(0, device=tensor.device, dtype=tensor.dtype)
        view.set_(copies[handle].untyped_storage(), tensor.storage_offset(), tensor.shape, tensor.stride())
        if view.data_ptr() % 16 != tensor.data_ptr() % 16:
            raise UnsupportedScope("Cannot preserve input alignment")
        views[id(tensor)] = view
        return view

    result = _map_inputs(arguments, clone)
    require_disjoint_storages(views.values(), (v for _, v in tensors(arguments)), purpose="HCU tuning")
    return result


class AutomaticFixture:
    """Own storage until both HIP graphs have been released."""

    tolerances = None

    def __init__(self, arguments):
        import torch
        self.stream = torch.cuda.current_device(), torch.cuda.current_stream().cuda_stream
        self.inputs = private_inputs(arguments)
        self.launches = []
        self.initial = {}
        self.allocated(self.inputs)
        self.external = set(self.initial)

    def allocated(self, result):
        for _, tensor in tensors(result):
            if tensor.device.type != "cuda" or tensor.device.index != self.stream[0]:
                raise UnsupportedScope("All operator tensors must be on the current HCU")
            key = tensor.untyped_storage()._cdata
            if key not in self.initial:
                raw = storage_bytes(tensor)
                self.initial[key] = raw, raw.clone()

    def before_host_op(self, func, args, kwargs):
        schema = func._schema
        if schema.is_mutable or schema.name.startswith(("aten::rand", "aten::bernoulli")):
            raise UnsupportedScope(f"Cannot isolate host effect {schema.name}")
        if schema.name.startswith("aten::empty") or schema.name == "aten::_local_scalar_dense":
            return
        if schema.returns and all(r.alias_info is not None for r in schema.returns):
            return
        raise UnsupportedScope(f"Unmodeled host operation {schema.name}")

    def before_launch(self, args, kwargs):
        for _, value in tensors((args, kwargs)):
            if value.untyped_storage()._cdata not in self.initial:
                raise UnsupportedScope("Kernel argument references storage outside the private operator")

    def snapshot(self, extractor):
        objects = {spec.name: tensor for tensor in extractor.registry.objects
                   for spec in (extractor.registry.tensors[id(tensor)],)}
        outputs = dict(tensors(extractor.result, "return"))
        scratch = {}
        for export in extractor.exports:
            by_index = {arg.index: arg.tensor for arg in export.call.arguments}
            for index in export.written_arguments:
                name = by_index.get(index)
                if name not in objects:
                    raise AdapterError("Unbound storage for a kernel write")
                value = objects[name]
                if value.untyped_storage()._cdata in self.external:
                    outputs[name] = value
                else:
                    scratch[name] = value
        if not outputs:
            raise AdapterError("No observable tensor output or proven in-place write")
        # The official capture already ran. Reconstruct pre-launch storage before
        # building the write masks, then verify its results against those masks.
        observed = [(raw, raw.clone()) for raw, _ in self.initial.values()]
        for raw, initial in self.initial.values():
            raw.copy_(initial)
        snapshot = StorageSnapshot(self.inputs, outputs, scratch)
        for raw, value in observed:
            raw.copy_(value)
        snapshot.reference()
        snapshot.restore()
        self.initial.clear()
        snapshot.launches = tuple(self.launches)
        return snapshot


def replay(prepared, snapshot):
    """Bind captured temporaries directly; no host allocations during graph capture."""
    from .operator import PreparedInvocation, StorageBindings, validate_metadata
    from triton.runtime.driver import driver

    kernels, abis = prepared._load(fallback=False)
    device = driver.active.get_current_device()
    storage = StorageBindings()
    validate_metadata(prepared.input_specs, snapshot.inputs, storage, expected_device=device)
    invocation = PreparedInvocation(prepared, kernels, abis, storage, device=device)
    for function, args, grid, kwargs in snapshot.launches:
        invocation.run_jit(function, args, grid, False, kwargs)
    if invocation.position != len(prepared.extraction.graph.calls):
        raise AdapterError("Incomplete private launch replay")

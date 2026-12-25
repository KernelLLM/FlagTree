"""Shared storage/alias restoration and output comparison for HCU evaluations."""
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
import hashlib
from pathlib import Path
import math

from .recording import write_record as write


class AdapterError(ValueError):
    pass


class NumericalError(AssertionError):
    pass


def assert_tensor_close(actual,expected,**tolerances):
    """Compare FP8 through an exact widening supported by Torch CPU tests."""
    import torch
    if actual.dtype!=expected.dtype:
        raise NumericalError('Output dtype differs from the official result')
    if actual.dtype.is_floating_point and actual.element_size()==1:
        actual,expected=actual.float(),expected.float()
    torch.testing.assert_close(actual,expected,**tolerances)


def tensors(value, path='inputs'):
    """Stable source paths, independent of Python object IDs or output order."""
    import torch
    if isinstance(value, torch.Tensor):
        yield path, value
    elif hasattr(value, 'base') and type(value).__name__ == 'TensorDescriptor':
        yield from tensors(value.base, path + '.base')
    elif isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise AdapterError('Fixture mapping keys must be strings: ' + path)
        for key in sorted(value):
            yield from tensors(value[key], path + '[' + repr(key) + ']')
    elif isinstance(value, (tuple, list)):
        for index, child in enumerate(value):
            yield from tensors(child, path + '[' + str(index) + ']')


def require_disjoint_storages(private_tensors, production_tensors, *, purpose):
    """Check discovered tensor bases, not just handles or named arguments."""
    def allocations(values):
        result = set()
        for tensor in values:
            storage = tensor.untyped_storage()
            begin = storage.data_ptr()
            result.add((tensor.device, storage._cdata, begin, begin + storage.nbytes()))
        return result

    live = allocations(production_tensors)
    for device, handle, start, end in allocations(private_tensors):
        if any(device == d and (handle == h or max(start, s) < min(end, e)) for d, h, s, e in live):
            raise AdapterError(f'{purpose} must not alias production storage')


def region(value):
    import torch
    tensor, mask = value if isinstance(value, tuple) else (value, None)
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        raise AdapterError('Output/write regions require real strided tensors')
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != tensor.shape:
            raise AdapterError('Valid-output mask must be boolean with the output shape')
        mask = mask.detach().to('cpu', copy=True)
    return tensor, mask


def storage_bytes(tensor):
    import torch
    storage = tensor.untyped_storage()
    return torch.empty(0, dtype=torch.uint8, device=tensor.device).set_(
        storage, 0, (storage.nbytes(),), (1,))


_CHECK_CHUNK_BYTES = 1024 * 1024
_REPLAY_DEVICE_BYTES = 64 * 1024 * 1024


def _stage_replay_copies(copies):
    """Pack bounded device shadows; CPU snapshots remain the validation source."""
    import torch

    copies = list(copies)
    by_device = {}
    for index, (target, initial) in enumerate(copies):
        size = initial.numel()  # All snapshots are uint8.
        if target.device.type == 'cuda' and 0 < size <= _REPLAY_DEVICE_BYTES:
            by_device.setdefault(target.device, []).append((index, size))
    for device, entries in by_device.items():
        free, _ = torch.cuda.mem_get_info(device)
        budget = min(_REPLAY_DEVICE_BYTES, free // 16)
        size, selected = 0, []
        for index, length in entries:
            if size + length <= budget:
                selected.append((index, size, length))
                size += length
        if not selected:
            continue
        try:
            # One allocation avoids device allocator overhead per small span.
            shadow = torch.empty(size, dtype=torch.uint8, device=device)
        except torch.cuda.OutOfMemoryError:
            # Another allocation can race the free-memory probe.
            continue
        for index, offset, length in selected:
            target, initial = copies[index]
            view = shadow.narrow(0, offset, length)
            view.copy_(initial)
            copies[index] = (target, view)
    return tuple(copies)


def _copy_back(copies):
    for target, initial in copies:
        target.copy_(initial)


@dataclass
class _WriteSpan:
    start: int
    end: int
    # None means the entire span is writable. Allocate a mask only for holes.
    allowed: object = None
    initial: object = None


def _write_spans(regions):
    """Merge overlapping byte envelopes without allocating masks for gaps."""
    import torch
    bounds = []
    for value, mask in regions:
        if not value.numel() or (mask is not None and not mask.any()):
            continue
        width = value.element_size()
        start = value.storage_offset() * width
        dims = sorted((stride * width, size) for size, stride in zip(value.shape, value.stride()) if size > 1)
        length = width
        dense = mask is None
        for stride, size in dims:
            dense &= stride <= length  # Includes stride-zero and overlapping views.
            length += stride * (size - 1)
        bounds.append((start, start + length, dense, value, mask))
    bounds.sort(key=lambda item: (item[0], -item[1]))
    spans = []
    group = []

    def finish(begin, end, group):
        dense_end = begin
        for start, stop, dense, _, _ in group:
            if start > dense_end:
                break
            if dense:
                dense_end = max(dense_end, stop)
        if dense_end == end:
            return _WriteSpan(begin, end)
        allowed = torch.zeros(end - begin, dtype=torch.bool)
        for start, stop, dense, value, mask in group:
            if dense:
                allowed[start - begin:stop - begin] = True
                continue
            width = value.element_size()
            if mask is None:
                # fill_ supports expanded/overlapping views; copy_ does not.
                view = torch.as_strided(allowed, (*value.shape, width),
                    (*(stride * width for stride in value.stride()), 1), start - begin)
                view.fill_(True)
            else:
                indices = mask.nonzero(as_tuple=True)
                offsets = torch.full((indices[0].numel(),), start - begin, dtype=torch.int64)
                for index, stride in zip(indices, value.stride()):
                    offsets += index * stride * width
                for byte in range(width):
                    allowed[offsets + byte] = True
        return _WriteSpan(begin, end, allowed)

    for region in bounds:
        start, stop = region[:2]
        if not group or start > end:
            if group:
                spans.append(finish(begin, end, group))
            begin, end, group = start, stop, []
        end = max(end, stop)
        group.append(region)
    if group:
        spans.append(finish(begin, end, group))
    return spans


def _digest(raw):
    # raw is a contiguous uint8 slice; the CPU ndarray shares that buffer.
    return hashlib.sha256(raw.detach().cpu().numpy()).digest()


@dataclass
class _StorageState:
    name: str
    raw: object
    spans: list = field(default_factory=list)
    initial: object = None
    guards: list = field(default_factory=list)

    def gaps(self):
        end = 0
        for span in self.spans:
            if end < span.start:
                yield end, span.start
            end = span.end
        if end < self.raw.numel():
            yield end, self.raw.numel()

    def capture(self, regions, *, compact):
        self.spans = _write_spans(regions)
        if not compact:
            self.initial = self.raw.detach().to('cpu', copy=True)
            return
        for span in self.spans:
            span.initial = self.raw[span.start:span.end].detach().to('cpu', copy=True)
        for start, end in self.gaps():
            for lo in range(start, end, _CHECK_CHUNK_BYTES):
                hi = min(lo + _CHECK_CHUNK_BYTES, end)
                self.guards.append((lo, hi, _digest(self.raw[lo:hi])))

    def restore_copies(self):
        if self.initial is not None:
            yield self.raw, self.initial
        else:
            for span in self.spans:
                yield self.raw[span.start:span.end], span.initial

    def differences(self):
        if self.initial is None:
            for start, end, expected in self.guards:
                if _digest(self.raw[start:end]) != expected:
                    yield start, end
        else:
            for start, end in self.gaps():
                yield from self._different_bytes(start, end, self.initial[start:end])
        for span in self.spans:
            if span.allowed is not None:
                initial = span.initial if self.initial is None else self.initial[span.start:span.end]
                yield from self._different_bytes(span.start, span.end, initial, span.allowed)

    def _different_bytes(self, start, end, initial, allowed=None):
        for lo in range(start, end, _CHECK_CHUNK_BYTES):
            hi = min(lo + _CHECK_CHUNK_BYTES, end)
            local = slice(lo - start, hi - start)
            difference = self.raw[lo:hi].detach().cpu() != initial[local]
            if allowed is not None:
                difference &= ~allowed[local]
            if difference.any():
                yield lo + int(difference.nonzero()[0, 0]), None


class StorageSnapshot:
    """Keep live views/aliases; compact trials save only writable envelopes.

    Compact snapshots hash the protected remainder in bounded chunks. This
    still detects illegal writes outside every view but cannot roll those bytes
    back. A violating private fixture must be discarded. Offline evidence uses
    a full snapshot instead and can recover even from an undeclared write.
    """
    def __init__(self, inputs, outputs, writable=None, *, device_type='cuda', compact=False,
                 explicit_writes=False):
        import torch
        if not outputs:
            raise AdapterError('A complete, named output set is required')
        self.inputs = inputs
        self.outputs = {name: region(value) for name, value in outputs.items()}
        self.writable = {name: region(value) for name, value in (writable or {}).items()}
        self.compact = compact
        self.storages = {}
        self.manifest = {}
        self._handles = {}
        self._replay_reset = None
        self.expected = None
        self.actual = None
        self.corrupted_storage = {}
        roots = dict(inputs=inputs, outputs={n: v[0] for n, v in self.outputs.items()},
                     writable={n: v[0] for n, v in self.writable.items()})
        self.roots = roots
        for path, value in tensors(roots, 'fixture'):
            if value.layout != torch.strided or (device_type is not None and value.device.type != device_type):
                raise AdapterError('Expected a ' + str(device_type) + ' strided tensor at ' + path)
            if device_type == 'cuda' and value.device.index != torch.cuda.current_device():
                raise AdapterError('Tensor is on a different HCU device at ' + path)
            handle = value.untyped_storage()._cdata
            if handle not in self.storages:
                self.storages[handle] = _StorageState('storage' + str(len(self.storages)), storage_bytes(value))
            self._handles[path] = handle
            self.manifest[path] = self.metadata(value, self.storages[handle].name)
        regions = {}
        # A returned alias may span substantially more than the actual write
        # target. The native ABI provides the narrower view for automatic trials.
        write_regions = self.writable.values() if explicit_writes else chain(self.outputs.values(), self.writable.values())
        for value, mask in write_regions:
            regions.setdefault(value.untyped_storage()._cdata, []).append((value, mask))
        for handle, entry in self.storages.items():
            entry.capture(regions.get(handle, ()), compact=compact)

    @staticmethod
    def metadata(value, storage):
        pointer = value.data_ptr()
        return dict(storage=storage, shape=list(value.shape), strides=list(value.stride()),
            offset=value.storage_offset(), dtype=str(value.dtype), device=str(value.device),
            storage_bytes=value.untyped_storage().nbytes(), alignment=math.gcd(pointer, 16))

    def validate_metadata(self):
        current = dict(tensors(self.roots, 'fixture'))
        if set(current) != set(self.manifest):
            raise AdapterError('Fixture tensor paths changed')
        for path, value in current.items():
            handle = value.untyped_storage()._cdata
            if handle != self._handles[path] or self.metadata(value, self.storages[handle].name) != self.manifest[path]:
                raise AdapterError('Fixture storage/view identity changed at ' + path)

    def _restore_copies(self):
        for entry in self.storages.values():
            yield from entry.restore_copies()

    def restore(self):
        self.validate_metadata()
        if self._replay_reset is None:
            _copy_back(self._restore_copies())
        else:
            self._replay_reset()

    def replay_restorer(self):
        """Validate once before graph-only replays, not before each reset."""
        self.validate_metadata()
        if self._replay_reset is None:
            copies = _stage_replay_copies(self._restore_copies())
            self._replay_reset = partial(_copy_back, copies)
        return self._replay_reset

    def unchanged(self):
        self.validate_metadata()
        self.corrupted_storage = {}
        for entry in self.storages.values():
            failure = next(entry.differences(), None)
            if failure is not None:
                start, end = failure
                where = f'byte {start}' if end is None else f'bytes [{start}, {end}); discard the private fixture'
                if not self.compact:
                    self.corrupted_storage[entry.name] = entry.raw.detach().to('cpu', copy=True)
                raise NumericalError(f'Illegal write to {entry.name} at {where}')

    def values(self):
        result = {}
        for name, (value, mask) in self.outputs.items():
            cpu = value.detach().to('cpu', copy=True)
            result[name] = cpu if mask is None else cpu[mask]
        return result

    def reference(self):
        self.unchanged()
        self.expected = self.values()

    def compare(self, *, tolerances=None, compare=None):
        import torch
        self.actual = None
        self.unchanged()
        if self.expected is None:
            raise AdapterError('Missing official output reference')
        actual = self.values()
        self.actual = actual
        if set(actual) != set(self.expected):
            raise AdapterError('Complete output sets differ')
        try:
            if compare is not None:
                if compare(actual, self.expected) is False:
                    raise NumericalError('Operator comparison returned False')
            else:
                for name in sorted(actual):
                    try:
                        assert_tensor_close(actual[name], self.expected[name],
                            **(tolerances or {}).get(name, {}))
                    except (AssertionError, ValueError) as error:
                        raise NumericalError(f'{name}: {error}') from error
        except AdapterError:
            raise
        except (AssertionError, ValueError) as error:
            raise NumericalError('Output comparison failed: ' + str(error)) from error

    def save(self, directory):
        import torch
        if self.compact:
            raise AdapterError('Full evidence requires a non-compact storage snapshot')
        directory = Path(directory)
        write(directory / 'storage-manifest.json', self.manifest)
        evidence = {}
        for entry in self.storages.values():
            allowed = torch.zeros(entry.raw.numel(), dtype=torch.bool)
            for span in entry.spans:
                allowed[span.start:span.end] = True if span.allowed is None else span.allowed
            evidence[entry.name] = dict(initial=entry.initial, allowed=allowed)
        torch.save(evidence, directory / 'initial-storage.pt')
        if self.expected is not None:
            torch.save(self.expected, directory / 'official-outputs.pt')

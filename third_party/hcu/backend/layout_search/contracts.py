"""Immutable CPU-only contracts for whole-operator layout planning.

These types do not execute user code, inspect tensors, compile kernels, or rank
layouts. Facts must be provided by a trusted compiler/caller exporter. Candidate
legality and final physical certificates remain separate from schema validity.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from functools import cached_property
import hashlib
import json
import math
from typing import Any


# All cache layers and isolated workers must agree on the candidate grammar.
CANDIDATE_POLICY = 'layout-static.v13.1'


def _require_enabled():
    from triton import knobs

    if not knobs.enable_layout_tuning:
        raise RuntimeError("HCU layout search is disabled; set TRITON_HCU_ENABLE_LAYOUT_TUNING=1 before starting Python.")


class ContractError(ValueError):
    pass


class UnsupportedScope(ContractError):
    pass


def _integer(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f'{name} must be an integer, not {type(value).__name__}')
    if minimum is not None and value < minimum:
        raise ContractError(f'{name} must be >= {minimum}')
    return value


def _name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f'{name} must be a nonempty string')
    return value


def canonical_value(value: Any) -> Any:
    """Typed canonical form: tuples/lists and bool/int cannot collide."""
    # Most leaves are builtins; do not run dataclass/Enum reflection on each.
    # Exact types preserve the old treatment of Enum/dataclass subclasses.
    if value is None or type(value) in (str, bool, int):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return {'type': type(value).__name__,
                'fields': {f.name: canonical_value(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, Enum):
        return {'enum': type(value).__name__, 'value': canonical_value(value.value)}
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError('Nonfinite scalar cannot be part of an instance identity')
        return {'float': value.hex()}
    if isinstance(value, tuple):
        return {'tuple': [canonical_value(x) for x in value]}
    if isinstance(value, list):
        return {'list': [canonical_value(x) for x in value]}
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ContractError('Identity mapping keys must be strings')
        return {'mapping': {k: canonical_value(v) for k, v in sorted(value.items())}}
    raise ContractError(f'Unsupported identity payload: {type(value).__name__}')


def identity(value: Any) -> str:
    encoded = json.dumps(canonical_value(value), sort_keys=True, separators=(',', ':'),
                         allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Target:
    arch: str = 'gfx936'
    wave_size: int = 64

    def __post_init__(self):
        if self.arch != 'gfx936' or type(self.wave_size) is not int or self.wave_size != 64:
            raise UnsupportedScope('HCU layout search is calibrated for gfx936/Wave64 only')


@dataclass(frozen=True)
class Topology:
    num_warps: int
    num_ctas: int = 1
    target: Target = Target()

    def __post_init__(self):
        _integer(self.num_warps, 'num_warps', minimum=1)
        _integer(self.num_ctas, 'num_ctas', minimum=1)
        if self.num_warps not in (1, 2, 4, 8, 16):
            raise UnsupportedScope('Unsupported gfx936 layout-search wave count')
        if self.num_ctas != 1:
            raise UnsupportedScope('Multi-CTA layout search is not validated')


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    strides: tuple[int, ...]
    storage: str
    offset: int = 0
    address_space: int = 1
    alignment: int = 16

    def __post_init__(self):
        _name(self.name, 'tensor name'); _name(self.dtype, 'dtype'); _name(self.storage, 'storage')
        if not isinstance(self.shape, tuple) or not isinstance(self.strides, tuple):
            raise ContractError('Shape/strides must be immutable tuples')
        if len(self.shape) != len(self.strides):
            raise ContractError('Shape/stride ranks differ')
        for d in self.shape:
            _integer(d, 'shape extent', minimum=0)
        for s in self.strides:
            _integer(s, 'stride')
        _integer(self.offset, 'storage offset', minimum=0)
        _integer(self.address_space, 'address space', minimum=0)
        _integer(self.alignment, 'pointer alignment', minimum=1)
        if self.alignment & (self.alignment - 1):
            raise ContractError('Pointer alignment must be a power of two')


class ControlOrigin(str, Enum):
    COMPILE_CONSTANT = 'compile_constant'
    HOST_SCALAR = 'entry_host_scalar'
    METADATA = 'tensor_metadata'
    DERIVED_METADATA = 'source_derived_metadata'
    COMMON_PREFIX = 'executed_common_prefix_control'


@dataclass(frozen=True)
class ControlBinding:
    name: str
    value: int | float | bool
    origin: ControlOrigin
    source_node: str

    def __post_init__(self):
        _name(self.name, 'control name'); _name(self.source_node, 'control source')
        if not isinstance(self.origin, ControlOrigin):
            raise ContractError('Control origin must be explicit')
        if type(self.value) not in (int, float, bool):
            raise ContractError('Control values are scalar, not tensor payloads')
        canonical_value(self.value)


@dataclass(frozen=True)
class ArgumentBinding:
    index: int
    tensor: str | None = None
    scalar: str | None = None
    null_pointer: bool = False

    def __post_init__(self):
        _integer(self.index, 'ABI argument index', minimum=0)
        if type(self.null_pointer) is not bool:
            raise ContractError('Null-pointer binding must be explicit')
        if sum((self.tensor is not None, self.scalar is not None, self.null_pointer)) != 1:
            raise ContractError('An argument needs exactly one tensor/scalar/null source')
        if self.tensor is not None: _name(self.tensor, 'tensor source')
        if self.scalar is not None: _name(self.scalar, 'scalar source')


@dataclass(frozen=True)
class KernelCall:
    id: str
    specialization: str
    buffers: tuple[str, ...]
    grid: tuple[int, int, int]
    grid_provenance: str
    stream: str = 'serial0'
    arguments: tuple[ArgumentBinding, ...] = ()

    def __post_init__(self):
        _name(self.id, 'callsite'); _name(self.specialization, 'specialization')
        _name(self.grid_provenance, 'grid source'); _name(self.stream, 'stream')
        if not isinstance(self.buffers, tuple) or not all(isinstance(x, str) for x in self.buffers):
            raise ContractError('Kernel buffer references must be a tuple of names')
        if not isinstance(self.grid, tuple) or len(self.grid) != 3:
            raise ContractError('Grid must contain exactly three axes')
        for axis in self.grid:
            _integer(axis, 'grid axis', minimum=0)
        if not isinstance(self.arguments, tuple) or len({x.index for x in self.arguments}) != len(self.arguments):
            raise ContractError('Kernel ABI bindings must be immutable and unique')


@dataclass(frozen=True)
class FixedEffect:
    id: str
    semantic: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    source_provenance: str
    layout_invariant: bool = True

    def __post_init__(self):
        _name(self.id, 'effect id'); _name(self.semantic, 'effect semantic')
        _name(self.source_provenance, 'effect source')
        if not isinstance(self.reads, tuple) or not isinstance(self.writes, tuple):
            raise ContractError('Fixed-effect buffer references must be immutable')
        if type(self.layout_invariant) is not bool:
            raise ContractError('Effect invariance must be explicit')


@dataclass(frozen=True)
class OperatorGraph:
    entry_identity: str
    calls: tuple[KernelCall, ...]
    fixed_effects: tuple[FixedEffect, ...]
    schedule: tuple[str, ...]
    tensors: tuple[TensorSpec, ...]
    controls: tuple[ControlBinding, ...] = ()
    target: Target = Target()

    def __post_init__(self):
        _name(self.entry_identity, 'operator entry identity')
        for value in (self.calls, self.fixed_effects, self.schedule, self.tensors, self.controls):
            if not isinstance(value, tuple):
                raise ContractError('Operator graph collections must be immutable tuples')
        nodes = [x.id for x in self.calls] + [x.id for x in self.fixed_effects]
        if len(set(nodes)) != len(nodes):
            raise ContractError('Duplicate call/effect occurrence id')
        if len(set(self.schedule)) != len(self.schedule) or set(self.schedule) != set(nodes):
            raise ContractError('Schedule must contain every occurrence exactly once')
        names = {x.name for x in self.tensors}
        if len(names) != len(self.tensors):
            raise ContractError('Duplicate tensor binding')
        references = [ref for call in self.calls for ref in call.buffers]
        references += [ref for effect in self.fixed_effects for ref in effect.reads + effect.writes]
        if not set(references) <= names:
            raise ContractError('Unbound storage/view reference')
        if len({x.name for x in self.controls}) != len(self.controls):
            raise ContractError('Duplicate control binding')
        controls = {x.name for x in self.controls}
        for call in self.calls:
            for binding in call.arguments:
                if binding.tensor is not None and binding.tensor not in names:
                    raise ContractError('Unbound tensor argument')
                if binding.scalar is not None and binding.scalar not in controls:
                    raise ContractError('Unbound scalar argument')
        if len({x.stream for x in self.calls}) > 1:
            raise UnsupportedScope('Unproven multi-stream operator ordering')

    @cached_property
    def id(self) -> str:
        return identity(self)

    @property
    def requires_common_prefix(self) -> bool:
        return any(x.origin is ControlOrigin.COMMON_PREFIX for x in self.controls)


@dataclass(frozen=True)
class PortChoice:
    op_id: str
    operands: tuple[str | None, ...]
    results: tuple[str | None, ...]

    def __post_init__(self):
        _name(self.op_id, 'operation id')
        for collection in (self.operands, self.results):
            if not isinstance(collection, tuple):
                raise ContractError('Port choices must be immutable')
            if any(x is not None and (not isinstance(x, str) or not x) for x in collection):
                raise ContractError('Invalid encoding payload')

    @cached_property
    def _identity_json(self) -> bytes:
        # PortChoice is immutable and shared by many complete plans. Cache its
        # exact existing canonical representation, rather than visiting every
        # encoding string through dataclass reflection for every plan.
        return json.dumps(canonical_value(self), sort_keys=True, separators=(',', ':'),
                          allow_nan=False).encode()


@dataclass(frozen=True)
class KernelPlan:
    specialization: str
    catalog_id: str
    topology: Topology
    choices: tuple[PortChoice, ...]
    required_op_ids: tuple[str, ...]
    block_argument_encodings: tuple[tuple[str, str], ...] = ()
    view_choices: tuple[tuple[str, str], ...] = ()
    compilation_identity: str = ''

    def __post_init__(self):
        _name(self.specialization, 'specialization'); _name(self.catalog_id, 'catalog identity')
        if not isinstance(self.compilation_identity, str):
            raise ContractError('Compiler context identity must be a string')
        if not isinstance(self.choices, tuple) or not isinstance(self.required_op_ids, tuple):
            raise ContractError('Kernel plans must be immutable')
        ids = [x.op_id for x in self.choices]
        if len(set(ids)) != len(ids) or len(set(self.required_op_ids)) != len(self.required_op_ids):
            raise ContractError('Duplicate operation choice')
        if set(ids) != set(self.required_op_ids):
            raise ContractError('Incomplete or foreign operation assignment')
        for collection in (self.block_argument_encodings, self.view_choices):
            if not isinstance(collection, tuple):
                raise ContractError('Linked block/view choices must be immutable')
            for pair in collection:
                if not isinstance(pair, tuple) or len(pair) != 2:
                    raise ContractError('Linked block/view choice must be a name/encoding pair')
                _name(pair[0], 'linked value'); _name(pair[1], 'linked encoding')
            if len({item[0] for item in collection}) != len(collection):
                raise ContractError('Linked block/view choices must be unique')

    @cached_property
    def id(self) -> str:
        # Keep the v1 identity byte-for-byte compatible with archived plans.
        # Only serialization work is shared: every ordered port, including
        # zero/replica encodings, remains in the hash input.
        digest = hashlib.sha256()
        digest.update(b'{"fields":{')
        for position, field in enumerate(sorted(fields(self), key=lambda item: item.name)):
            if position:
                digest.update(b',')
            digest.update(json.dumps(field.name).encode())
            digest.update(b':')
            value = getattr(self, field.name)
            if field.name == 'choices':
                digest.update(b'{"tuple":[')
                for index, choice in enumerate(value):
                    if index:
                        digest.update(b',')
                    digest.update(choice._identity_json)
                digest.update(b']}')
            else:
                digest.update(json.dumps(canonical_value(value), sort_keys=True,
                                         separators=(',', ':'), allow_nan=False).encode())
        digest.update(b'},"type":')
        digest.update(json.dumps(type(self).__name__).encode())
        digest.update(b'}')
        return digest.hexdigest()


@dataclass(frozen=True)
class OperatorPlan:
    graph_id: str
    assignments: tuple[tuple[str, str], ...]

    def __post_init__(self):
        _name(self.graph_id, 'graph identity')
        if not isinstance(self.assignments, tuple):
            raise ContractError('Operator assignment must be immutable')
        for pair in self.assignments:
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise ContractError('Invalid callsite/variant binding')
            _name(pair[0], 'callsite'); _name(pair[1], 'variant')
        if len({x[0] for x in self.assignments}) != len(self.assignments):
            raise ContractError('Duplicate callsite assignment')

    def validate(self, graph: OperatorGraph, variants: dict[str, KernelPlan]) -> None:
        if self.graph_id != graph.id:
            raise ContractError('Operator plan belongs to another graph/profile')
        mapping = dict(self.assignments)
        if set(mapping) != {x.id for x in graph.calls}:
            raise ContractError('Operator plan must cover every kernel occurrence')
        for call in graph.calls:
            if mapping[call.id] not in variants:
                raise ContractError('Unknown kernel variant')
            variant = variants[mapping[call.id]]
            if variant.specialization != call.specialization or variant.topology.target != graph.target:
                raise ContractError('Kernel specialization/target mismatch')

    @cached_property
    def id(self) -> str:
        # Assignment ordering is not execution ordering: the graph owns schedule.
        return identity(('operator-plan.v1', self.graph_id, tuple(sorted(self.assignments))))

"""Restricted metadata AST interpretation of an operator's *actual* host source.

Never execute the Python body with fake tensors. Unknown calls/statements,
opaque attributes and tensor payload operations stop extraction before execution.
This is a supported-language boundary, not a security sandbox for hostile code.
"""
from __future__ import annotations
import ast
from dataclasses import dataclass, replace
import inspect
import math
import operator
from pathlib import Path
import textwrap
from types import ModuleType
from .contracts import (ContractError, ControlBinding, ControlOrigin, FixedEffect,
                        OperatorGraph, TensorSpec, UnsupportedScope, identity)
from .frontend import DescriptorSpec, export_jit_specialization


def binding_snapshot(value):
    """Freeze mutable metadata, never retain a live dict/list as its own guard."""
    if value is None or type(value) in (str, int, float, bool): return (type(value).__name__, value)
    if type(value) in (tuple, list): return (type(value).__name__, tuple(binding_snapshot(x) for x in value))
    if type(value) is dict:
        return ('dict', tuple(sorted((binding_snapshot(key), binding_snapshot(item)) for key, item in value.items())))
    if isinstance(value, (TensorSpec, ControlBinding, DescriptorSpec)):
        return ('metadata', identity(value))
    return ('object', type(value).__module__, type(value).__qualname__, id(value))


@dataclass(frozen=True)
class Scalar:
    value: int | float | bool
    origin: ControlOrigin
    source: str


@dataclass(frozen=True)
class Dtype:
    name: str


def dtype_name(name):
    name = str(name).removeprefix('torch.')
    return {'float16': 'fp16', 'f16': 'fp16', 'float32': 'fp32', 'f32': 'fp32',
            'float64': 'fp64', 'f64': 'fp64', 'bfloat16': 'bf16', 'int8': 'i8', 'uint8': 'u8',
            'int16': 'i16', 'int32': 'i32', 'int64': 'i64', 'bool': 'i1'}.get(name, name)


@dataclass(frozen=True)
class Method:
    tensor: TensorSpec
    name: str


@dataclass(frozen=True)
class Builtin:
    name: str


@dataclass(frozen=True)
class Lambda:
    node: ast.Lambda
    environment: dict


@dataclass(frozen=True)
class Launch:
    kernel: object
    grid: object


@dataclass(frozen=True)
class HostExtraction:
    graph: OperatorGraph
    sources: dict
    exports: tuple
    result: object
    guards: tuple
    jit_functions: tuple = ()
    unmodeled_host_ops: tuple = ()


class _Return(Exception):
    def __init__(self, value): self.value = value


class MetadataHostExtractor:
    def __init__(self, directory, *, exporter=export_jit_specialization, kernel_types=None, step_limit=100000):
        self.directory = Path(directory)
        self.exporter = exporter
        self.kernel_types = kernel_types
        self.step_limit = step_limit
        self.steps = 0
        self.tensors = {}; self.controls = {}; self.calls = []; self.effects = []; self.schedule = []
        self.exports = []; self.sources = {}; self.guards = []; self.source_closure = []; self.jit_functions = []
        self.next_tensor = 0

    def _step(self):
        self.steps += 1
        if self.steps > self.step_limit:
            raise UnsupportedScope('Metadata host interpretation exceeded its bounded step budget')

    def _tensor(self, tensor):
        old = self.tensors.setdefault(tensor.name, tensor)
        if old != tensor: raise ContractError('Conflicting host tensor/view identity')
        return tensor

    def _new_tensor(self, shape, dtype, *, strides=None, storage=None, offset=0, alignment=16):
        shape = tuple(self.raw(x) for x in shape)
        if not all(type(x) is int and x >= 0 for x in shape):
            raise UnsupportedScope('Allocation shape is not proven nonnegative integer metadata')
        if strides is None:
            stride = 1; values = []
            for extent in reversed(shape):
                values.append(stride); stride *= max(extent, 1)
            strides = tuple(reversed(values))
        name = 'host_tmp_%d' % self.next_tensor; self.next_tensor += 1
        return self._tensor(TensorSpec(name, shape, dtype_name(dtype.name if isinstance(dtype, Dtype) else dtype),
            tuple(strides), storage or ('allocation:' + name), offset, alignment=alignment))

    @staticmethod
    def raw(value):
        return value.value if isinstance(value, Scalar) else value

    def _scalar(self, value, *dependencies, node='metadata-expression'):
        if type(value) not in (int, float, bool): return value
        deps = [x for x in dependencies if isinstance(x, Scalar)]
        origins = {x.origin for x in deps}
        if ControlOrigin.COMMON_PREFIX in origins:
            origin = ControlOrigin.COMMON_PREFIX
        elif origins & {ControlOrigin.METADATA, ControlOrigin.DERIVED_METADATA}:
            origin = ControlOrigin.DERIVED_METADATA
        elif ControlOrigin.HOST_SCALAR in origins:
            origin = ControlOrigin.HOST_SCALAR
        else:
            origin = ControlOrigin.COMPILE_CONSTANT
        return Scalar(value, origin, node)

    def _truth(self, value):
        value = self.raw(value)
        if value is None or type(value) in (int, float, bool, str) or isinstance(value, (tuple, list, dict)):
            return bool(value)
        raise UnsupportedScope('Host branch depends on a tensor payload or opaque object')

    def _is_kernel(self, value):
        if self.kernel_types is None:
            from triton.runtime.jit import JITFunction
            self.kernel_types = (JITFunction,)
        return isinstance(value, self.kernel_types)

    def _attribute(self, value, name):
        if isinstance(value, TensorSpec):
            if name == 'shape': return tuple(Scalar(x, ControlOrigin.METADATA, value.name + '.shape') for x in value.shape)
            if name == 'ndim': return Scalar(len(value.shape), ControlOrigin.METADATA, value.name + '.ndim')
            if name == 'dtype': return Dtype(dtype_name(value.dtype))
            if name == 'device': return 'cuda'
            if name in ('stride', 'numel', 'is_contiguous', 'view', 'reshape', 'contiguous', 'zero_', 'sum', 'to', 'max', 'item'):
                return Method(value, name)
            raise UnsupportedScope('Unsupported tensor metadata attribute: ' + name)
        if isinstance(value, ModuleType):
            module = value.__name__
            if module == 'torch':
                if name in ('empty', 'empty_like', 'zeros', 'zeros_like', 'empty_strided'):
                    return Builtin('torch.' + name)
                if name in ('float16', 'float32', 'float64', 'bfloat16', 'int8', 'uint8', 'int16', 'int32', 'int64', 'bool'):
                    return Dtype(dtype_name(name))
            if module == 'triton' and name in ('cdiv', 'next_power_of_2'):
                return Builtin('triton.' + name)
            namespace = vars(value)
            if name not in namespace: raise UnsupportedScope('Opaque module attribute: ' + module + '.' + name)
            member = namespace[name]
            self.guards.append(('mapping', namespace, name, binding_snapshot(member)))
            return member
        if isinstance(value, dict) and name in ('get', 'items', 'values', 'keys'):
            return ('dict-method', value, name)
        # No arbitrary property access, __getattr__, getattr or object methods.
        raise UnsupportedScope('Opaque host attribute: ' + type(value).__name__ + '.' + name)

    def expression(self, node, environment):
        self._step()
        if isinstance(node, ast.Constant):
            if node.value is None or type(node.value) in (int, float, bool, str): return node.value
        if isinstance(node, ast.Name):
            if node.id in environment: return environment[node.id]
            if node.id in ('range', 'len', 'tuple', 'list', 'int', 'float', 'bool', 'min', 'max', 'abs', 'sum', 'zip', 'enumerate'):
                return Builtin(node.id)
            raise UnsupportedScope('Unbound host name: ' + node.id)
        if isinstance(node, (ast.Tuple, ast.List)):
            items = [self.expression(x, environment) for x in node.elts]
            return tuple(items) if isinstance(node, ast.Tuple) else items
        if isinstance(node, ast.Dict):
            result = {}
            for key, value in zip(node.keys, node.values):
                if key is None: result.update(self.expression(value, environment))
                else: result[self.raw(self.expression(key, environment))] = self.expression(value, environment)
            return result
        if isinstance(node, ast.Attribute): return self._attribute(self.expression(node.value, environment), node.attr)
        if isinstance(node, ast.Subscript):
            value = self.expression(node.value, environment)
            index = self.expression(node.slice, environment)
            if self._is_kernel(value): return Launch(value, index)
            if isinstance(value, (tuple, list, dict, str)):
                return value[self.raw(index)]
            raise UnsupportedScope('Only primitive metadata containers may be subscripted')
        if isinstance(node, ast.Slice):
            values = [None if item is None else self.raw(self.expression(item, environment)) for item in (node.lower, node.upper, node.step)]
            return slice(*values)
        if isinstance(node, ast.Lambda): return Lambda(node, dict(environment))
        if isinstance(node, ast.IfExp):
            return self.expression(node.body if self._truth(self.expression(node.test, environment)) else node.orelse, environment)
        if isinstance(node, ast.UnaryOp):
            value = self.expression(node.operand, environment)
            operations = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert, ast.Not: operator.not_}
            if type(self.raw(value)) not in (int, float, bool): raise UnsupportedScope('Opaque unary host operation')
            return self._scalar(operations[type(node.op)](self.raw(value)), value)
        if isinstance(node, ast.BinOp):
            left, right = self.expression(node.left, environment), self.expression(node.right, environment)
            a, b = self.raw(left), self.raw(right)
            if not all(type(x) in (int, float, bool, str, tuple, list) for x in (a, b)):
                raise UnsupportedScope('Host arithmetic is not metadata-only')
            operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
                ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow, ast.BitAnd: operator.and_,
                ast.BitOr: operator.or_, ast.LShift: operator.lshift, ast.RShift: operator.rshift}
            if type(node.op) not in operations: raise UnsupportedScope('Unsupported metadata arithmetic')
            return self._scalar(operations[type(node.op)](a, b), left, right)
        if isinstance(node, ast.BoolOp):
            value = self.expression(node.values[0], environment)
            for item in node.values[1:]:
                if (isinstance(node.op, ast.And) and not self._truth(value)) or (isinstance(node.op, ast.Or) and self._truth(value)):
                    break
                value = self.expression(item, environment)
            return value
        if isinstance(node, ast.Compare):
            left = self.expression(node.left, environment); dependencies = [left]
            operations = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
                ast.Gt: operator.gt, ast.GtE: operator.ge, ast.Is: operator.is_, ast.IsNot: operator.is_not,
                ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}
            for comparison, right_node in zip(node.ops, node.comparators):
                right = self.expression(right_node, environment); dependencies.append(right)
                a, b = self.raw(left), self.raw(right)
                if not all(x is None or type(x) in (int, float, bool, str, tuple, list, dict) or isinstance(x, Dtype) for x in (a, b)):
                    raise UnsupportedScope('Opaque host comparison')
                if not operations[type(comparison)](a, b): return self._scalar(False, *dependencies)
                left = right
            return self._scalar(True, *dependencies)
        if isinstance(node, ast.Call):
            function = self.expression(node.func, environment)
            arguments = []
            for item in node.args:
                if isinstance(item, ast.Starred):
                    expanded = self.expression(item.value, environment)
                    if type(expanded) not in (tuple, list):
                        raise UnsupportedScope('Star arguments must be primitive metadata sequences')
                    arguments.extend(expanded)
                else: arguments.append(self.expression(item, environment))
            keywords = {}
            for item in node.keywords:
                if item.arg is None:
                    expanded = self.expression(item.value, environment)
                    if type(expanded) is not dict or not all(type(key) is str for key in expanded):
                        raise UnsupportedScope('Keyword expansion needs a string-key metadata mapping')
                else:
                    expanded = {item.arg: self.expression(item.value, environment)}
                # Python calls reject duplicates across ** expansions. Silently
                # overwriting here could plan an invocation that real replay
                # rejects (possibly after previous operator kernels have run).
                duplicate = keywords.keys() & expanded.keys()
                if duplicate:
                    raise ContractError('Duplicate expanded host keyword: ' + sorted(duplicate)[0])
                keywords.update(expanded)
            return self.call(function, arguments, keywords)
        raise UnsupportedScope('Unsupported metadata host expression: ' + type(node).__name__)

    def _effect(self, semantic, reads, writes):
        name = 'effect%d' % len(self.effects)
        self.effects.append(FixedEffect(name, semantic, tuple(reads), tuple(writes), 'compiler_region:host_ast'))
        self.schedule.append(name)

    def _method(self, method, arguments, keywords):
        tensor, name = method.tensor, method.name
        if name == 'stride':
            if arguments: return Scalar(tensor.strides[self.raw(arguments[0])], ControlOrigin.METADATA, tensor.name + '.stride')
            return tuple(Scalar(x, ControlOrigin.METADATA, tensor.name + '.stride') for x in tensor.strides)
        if name == 'numel': return Scalar(math.prod(tensor.shape), ControlOrigin.METADATA, tensor.name + '.numel')
        if name == 'is_contiguous':
            expected = 1; contiguous = True
            for extent, stride in zip(reversed(tensor.shape), reversed(tensor.strides)):
                if extent != 1 and stride != expected: contiguous = False
                expected *= max(extent, 1)
            return Scalar(contiguous, ControlOrigin.METADATA, tensor.name + '.is_contiguous')
        if name in ('item', 'max'):
            raise UnsupportedScope('Tensor-derived host control requires a separately certified common prefix; it is not compile-time metadata')
        if name == 'zero_':
            self._effect('zero', (), (tensor.name,)); return tensor
        if name in ('view', 'reshape'):
            if not self.raw(self._method(Method(tensor, 'is_contiguous'), [], {})):
                raise UnsupportedScope('A non-contiguous reshape/copy is not a proven host view')
            shape = arguments[0] if len(arguments) == 1 and isinstance(arguments[0], (tuple, list)) else arguments
            shape = [self.raw(x) for x in shape]
            if shape.count(-1) > 1: raise ContractError('Multiple inferred view dimensions')
            if -1 in shape:
                known = math.prod(x for x in shape if x != -1)
                if not known or math.prod(tensor.shape) % known: raise ContractError('Invalid inferred view extent')
                shape[shape.index(-1)] = math.prod(tensor.shape) // known
            if math.prod(shape) != math.prod(tensor.shape): raise ContractError('Host view changes element count')
            return self._new_tensor(shape, tensor.dtype, storage=tensor.storage, offset=tensor.offset, alignment=tensor.alignment)
        if name == 'contiguous':
            if self.raw(self._method(Method(tensor, 'is_contiguous'), [], {})): return tensor
            output = self._new_tensor(tensor.shape, tensor.dtype)
            self._effect('contiguous_copy', (tensor.name,), (output.name,)); return output
        # No silent sum/cast elision. Their effects need a model/runtime contract
        # before this language boundary can claim to capture the entire operator.
        raise UnsupportedScope('Unimplemented fixed tensor effect: ' + name)

    def _builtin(self, name, arguments, keywords):
        raw = [self.raw(value) for value in arguments]
        if name.startswith('torch.'):
            operation = name.split('.')[1]
            if operation.endswith('_like'):
                reference = arguments[0]
                if not isinstance(reference, TensorSpec): raise UnsupportedScope('Allocation source is not a metadata tensor')
                if not self.raw(self._method(Method(reference, 'is_contiguous'), [], {})):
                    raise UnsupportedScope('Non-contiguous empty_like needs an explicit memory-format contract')
                shape = reference.shape; dtype = keywords.get('dtype', Dtype(reference.dtype))
            else:
                shape = arguments[0] if isinstance(arguments[0], (tuple, list)) else arguments
                if 'dtype' not in keywords or 'device' not in keywords:
                    raise UnsupportedScope('Allocation needs explicit dtype/device metadata, not assumed torch defaults')
                dtype = keywords['dtype']
            if set(keywords) - {'device', 'dtype', 'requires_grad', 'memory_format'}:
                raise UnsupportedScope('Unsupported allocation keyword')
            if keywords.get('memory_format') is not None:
                raise UnsupportedScope('Non-default memory-format allocation is not proven contiguous')
            result = self._new_tensor(shape, dtype)
            if operation.startswith('zeros'): self._effect('zero', (), (result.name,))
            if operation == 'empty_strided': raise UnsupportedScope('Explicit-stride allocation needs a typed allocation contract')
            return result
        if name == 'triton.cdiv': return self._scalar(-(-raw[0] // raw[1]), *arguments)
        if name == 'triton.next_power_of_2': return self._scalar(1 << (raw[0] - 1).bit_length(), *arguments)
        if name == 'len':
            if isinstance(arguments[0], TensorSpec):
                return Scalar(arguments[0].shape[0], ControlOrigin.METADATA, arguments[0].name + '.len')
            return self._scalar(len(arguments[0]), node='metadata-container-len')
        if name == 'range': return tuple(Scalar(x, ControlOrigin.DERIVED_METADATA, 'metadata-range') for x in range(*raw))
        if name in ('tuple', 'list'): return tuple(arguments[0]) if name == 'tuple' else list(arguments[0])
        if name == 'zip': return tuple(zip(*arguments))
        if name == 'enumerate': return tuple(enumerate(arguments[0], *raw[1:]))
        if name in ('int', 'float', 'bool', 'abs'):
            function = {'int': int, 'float': float, 'bool': bool, 'abs': abs}[name]
            if not all(type(x) in (int, float, bool) for x in raw): raise UnsupportedScope('Opaque scalar conversion')
            return self._scalar(function(*raw), *arguments)
        if name in ('min', 'max', 'sum'):
            values = list(arguments[0]) if len(arguments) == 1 and isinstance(arguments[0], (tuple, list)) else arguments
            result = {'min': min, 'max': max, 'sum': sum}[name]([self.raw(x) for x in values])
            return self._scalar(result, *values)
        raise UnsupportedScope('Unsupported metadata builtin: ' + name)

    def call(self, function, arguments, keywords):
        self._step()
        if isinstance(function, Builtin): return self._builtin(function.name, arguments, keywords)
        if isinstance(function, Method): return self._method(function, arguments, keywords)
        if isinstance(function, Lambda):
            names = [argument.arg for argument in function.node.args.args]
            if len(arguments) != len(names) or keywords: raise UnsupportedScope('Unsupported host lambda signature')
            return self.expression(function.node.body, dict(function.environment, **dict(zip(names, arguments))))
        if isinstance(function, Launch): return self._launch(function, arguments, keywords)
        if isinstance(function, tuple) and function[0] == 'dict-method':
            _, mapping, name = function
            if name == 'get': return mapping.get(*[self.raw(x) for x in arguments])
            if arguments or keywords: raise UnsupportedScope('Unexpected mapping method arguments')
            return tuple(getattr(mapping, name)())
        if inspect.isfunction(function): return self._function(function, arguments, keywords)
        raise UnsupportedScope('Opaque host call is not executed: ' + type(function).__name__)

    def _launch(self, launch, arguments, keywords):
        callsite = 'call%d' % len(self.calls)
        signature = launch.kernel.signature
        parameter_names = set(signature.parameters)
        kernel_keywords = {key: value for key, value in keywords.items() if key in parameter_names}
        options = {key: self.raw(value) for key, value in keywords.items() if key not in parameter_names}
        bound = signature.bind(*arguments, **kernel_keywords); bound.apply_defaults()
        values = {}
        for name, value in bound.arguments.items():
            if isinstance(value, Scalar):
                value = ControlBinding(callsite + ':' + name, value.value, value.origin, value.source)
            elif isinstance(value, Dtype):
                import triton.language as tl
                value = tl.str_to_ty(dtype_name(value.name), None)
            values[name] = value
        grid = launch.grid
        if isinstance(grid, Lambda) or inspect.isfunction(grid):
            meta = {name: self.raw(value) for name, value in bound.arguments.items()}
            meta.update(options)
            grid = self.call(grid, [meta], {})
        if not isinstance(grid, (tuple, list)): raise UnsupportedScope('Launch grid is not statically resolved')
        for value in values.values():
            if isinstance(value, ControlBinding):
                old = self.controls.setdefault(value.name, value)
                if old != value: raise ContractError('Conflicting specialization control')
        self.jit_functions.append(launch.kernel)
        if hasattr(launch.kernel, 'src'):
            self.guards.append(('jit-source', launch.kernel, None, launch.kernel.src))
        export = self.exporter(launch.kernel, values, tuple(self.raw(x) for x in grid),
            self.directory / callsite, callsite=callsite, options=options)
        self.exports.append(export); self.calls.append(export.call); self.schedule.append(callsite)
        self.sources[callsite] = export.source
        for control in export.controls:
            old = self.controls.setdefault(control.name, control)
            if old != control: raise ContractError('Conflicting source-derived control')
        for tensor in export.tensors: self._tensor(tensor)
        return None

    def _assign(self, target, value, environment):
        if isinstance(target, ast.Name): environment[target.id] = value; return
        if isinstance(target, (ast.Tuple, ast.List)):
            if len(target.elts) != len(value): raise ContractError('Metadata destructuring mismatch')
            for item, field in zip(target.elts, value): self._assign(item, field, environment)
            return
        raise UnsupportedScope('Host mutation is not a local variable assignment')

    def statements(self, statements, environment):
        for statement in statements:
            self._step()
            if isinstance(statement, ast.Assign):
                value = self.expression(statement.value, environment)
                for target in statement.targets: self._assign(target, value, environment)
            elif isinstance(statement, ast.AnnAssign): self._assign(statement.target, self.expression(statement.value, environment), environment)
            elif isinstance(statement, ast.Expr): self.expression(statement.value, environment)
            elif isinstance(statement, ast.Return): raise _Return(None if statement.value is None else self.expression(statement.value, environment))
            elif isinstance(statement, ast.If):
                self.statements(statement.body if self._truth(self.expression(statement.test, environment)) else statement.orelse, environment)
            elif isinstance(statement, ast.For):
                iterable = self.expression(statement.iter, environment)
                if not isinstance(iterable, (tuple, list)): raise UnsupportedScope('Opaque host loop')
                for item in iterable:
                    self._assign(statement.target, item, environment); self.statements(statement.body, environment)
                self.statements(statement.orelse, environment)
            elif isinstance(statement, ast.Assert):
                if not self._truth(self.expression(statement.test, environment)): raise ContractError('Operator metadata assertion failed')
            elif isinstance(statement, ast.Pass): continue
            else: raise UnsupportedScope('Unsupported host statement: ' + type(statement).__name__)

    def _function(self, function, arguments, keywords):
        source = textwrap.dedent(inspect.getsource(function))
        tree = ast.parse(source)
        nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(nodes) != 1 or isinstance(nodes[0], ast.AsyncFunctionDef): raise UnsupportedScope('Unsupported host function source')
        self.source_closure.append((function.__module__, function.__qualname__, source))
        self.guards.append(('function-source', function, None, source))
        bound = inspect.signature(function).bind(*arguments, **keywords); bound.apply_defaults()
        closure = inspect.getclosurevars(function)
        # inspect.getclosurevars omits globals referenced only by a nested grid
        # lambda; the actual AST sees those too. Resolve without executing code.
        environment = dict(function.__globals__, **closure.nonlocals)
        global_reads = {node.id for node in ast.walk(nodes[0]) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
        for name in sorted(global_reads & function.__globals__.keys()):
            self.guards.append(('mapping', function.__globals__, name, binding_snapshot(function.__globals__[name])))
        for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
            self.guards.append(('cell', cell, name, binding_snapshot(cell.cell_contents)))
        environment.update(bound.arguments)
        try: self.statements(nodes[0].body, environment)
        except _Return as returned: return returned.value
        return None

    def extract(self, function, input_specs):
        def mark(value, name):
            if isinstance(value, TensorSpec): return self._tensor(value)
            if isinstance(value, ControlBinding):
                self.controls[value.name] = value
                return Scalar(value.value, value.origin, value.source_node)
            if type(value) in (int, float, bool):
                control = ControlBinding('entry:' + name, value, ControlOrigin.HOST_SCALAR, 'entry:' + name)
                self.controls[control.name] = control
                return Scalar(value, control.origin, control.source_node)
            if isinstance(value, tuple): return tuple(mark(item, name + ':' + str(i)) for i, item in enumerate(value))
            if isinstance(value, list): return [mark(item, name + ':' + str(i)) for i, item in enumerate(value)]
            if isinstance(value, dict): return {key: mark(item, name + ':' + str(key)) for key, item in value.items()}
            return value
        arguments = {name: mark(value, name) for name, value in input_specs.items()}
        result = self._function(function, [], arguments)
        if not self.calls: raise UnsupportedScope('No supported Triton kernel calls in the operator region')
        graph = OperatorGraph(identity(tuple(self.source_closure)), tuple(self.calls), tuple(self.effects),
            tuple(self.schedule), tuple(self.tensors.values()), tuple(self.controls.values()))
        return HostExtraction(graph, dict(self.sources), tuple(self.exports), result, tuple(self.guards), tuple(self.jit_functions))

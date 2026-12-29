"""Experimental, opt-in launch context for the HCU layout pass.

The caller declares the semantic adapter and a finite workload domain. Values
come from bound launch arguments, never a case label or a reference layout.
This is a compilation contract, not a performance model or a timing source.
"""
from dataclasses import dataclass
import json
import math
import struct


SCHEMA = "hcu-matmul-launch-context-v1"
OPTION = "layout_workload_context"
MAX_VARIANTS = 64
GEOMETRY = ("M", "N", "K", "BLOCK_M", "BLOCK_N", "BLOCK_K")


def _positive(value):
    if type(value) is not int or not 0 < value <= 2**31 - 1:
        raise ValueError("layout context geometry must be a positive i32 integer")
    return value


def _beta(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("layout context beta must be a finite scalar")
    # These declared addmm kernels receive beta as fp32. Reject rounding,
    # overflow and underflow instead of predicting a different runtime branch.
    try:
        exact = struct.unpack("f", struct.pack("f", value))[0] == value
    except (OverflowError, struct.error):
        exact = False
    if not exact:
        raise ValueError("layout context beta must be exactly representable as fp32")
    return float(value)


def _roles(family):
    if family not in ("mm", "addmm"):
        raise ValueError("layout context supports only declared mm/addmm adapters")
    return {role: role.replace("BLOCK_", "BLOCK_SIZE_") if family == "addmm" else role
            for role in GEOMETRY} | ({"beta": "beta"} if family == "addmm" else {})


def _derived(family, values):
    m, n, k, bm, bn, bk = (values[key] for key in GEOMETRY)
    mt, nt = (m + bm - 1) // bm, (n + bn - 1) // bn
    return dict(loop_tiles=(k + bk - 1) // bk, output_tiles=mt * nt,
                bias_enabled=int(values.get("beta", 0) != 0),
                grid=[mt * nt, 1, 1] if family == "mm" else [mt, nt, 1])


def _encode(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class MatmulLayoutContext:
    """Bind one JIT function to mm/addmm semantics and at most 16 workloads.

    Each workload is (M, N, K, beta); use beta=0 for mm. Tile sizes are read
    from the function's constexpr arguments. The kernel author is responsible
    for declaring the correct adapter; this does not infer semantics from names.
    """
    kernel: object
    family: str
    workloads: tuple

    def __post_init__(self):
        _roles(self.family)
        if type(self.workloads) is not tuple or not 1 <= len(self.workloads) <= 16:
            raise ValueError("declare 1..16 immutable layout workloads")
        normalized = []
        for row in self.workloads:
            if type(row) is not tuple or len(row) != 4:
                raise ValueError("layout workload must be an immutable (M,N,K,beta) tuple")
            m, n, k, beta = row
            normalized.append((_positive(m), _positive(n), _positive(k), _beta(beta)))
            if self.family == "mm" and beta != 0:
                raise ValueError("mm workload beta must be zero")
        object.__setattr__(self, "workloads", tuple(sorted(set(normalized))))

    def bind(self, kernel, bound_args):
        if kernel is not self.kernel:
            raise ValueError("layout context belongs to a different JIT function")
        roles = _roles(self.family)
        if not set(roles.values()) <= bound_args.keys():
            raise ValueError("layout context parameter missing")
        constexpr_names = {p.name for p in kernel.params if p.is_constexpr}
        if not {roles[r] for r in GEOMETRY[3:]} <= constexpr_names:
            raise ValueError("layout context tile parameters must be constexpr")
        values = {r: _positive(bound_args[p]) for r, p in roles.items() if r != "beta"}
        if self.family == "addmm":
            values["beta"] = _beta(bound_args["beta"])
        workload = tuple(values[k] for k in ("M", "N", "K")) + (values.get("beta", 0.0),)
        if workload not in self.workloads:
            raise ValueError("workload outside declared layout context domain")
        return _encode(dict(schema=SCHEMA, family=self.family, origin="jit.bound_args",
                            roles=roles, values=values, derived=_derived(self.family, values)))


OPERATOR_SCHEMA = "hcu-operator-launch-context-v1"


def _operator_roles(family):
    if family == 'gemma_rms_norm':
        return dict(rows='M', columns='N', tile_rows='BLOCK_M', tile_columns='BLOCK_N')
    if family == 'moe_sum':
        return dict(tokens='num_tokens', hidden='hidden_size', experts='topk',
                    tile_tokens='TOKENS', tile_hidden='BLOCK_H')
    if family == 'apply_rotary_pos_emb':
        return dict(tokens='seq_len', q_heads='NUM_Q_HEADS', k_heads='NUM_K_HEADS',
                    head_dim='HEAD_DIM', padded_head_dim='PADDED_HEAD_DIM', interleaved='ROTARY_INTERLEAVED')
    if family == 'skip_layer_norm':
        return dict(rows=dict(tensor='X', axis=0), columns='N', tile_columns='BLOCK_SIZE')
    if family in ('swiglu', 'dswiglu'):
        return dict(rows='M', width='H', tile_rows='BLOCK_SIZE_M', tile_width='BLOCK_SIZE_H')
    raise ValueError('unsupported operator family')


def _operator_derived(family, values):
    if set(values) != set(_operator_roles(family)):
        raise ValueError('invalid operator values')
    for name, value in values.items():
        if name == 'interleaved':
            if type(value) is not bool:
                raise ValueError('interleaved must be boolean')
        elif type(value) is not int or not 0 < value <= 2**31 - 1:
            raise ValueError('operator geometry must be positive i32')
    def ceil(a, b):return (a+b-1)//b
    def padded(n):return n > 0 and n & (n-1) == 0
    v = values
    if family == 'gemma_rms_norm':
        if not padded(v['tile_columns']) or v['tile_columns'] < v['columns']:
            raise ValueError('reduction tile does not cover columns')
        grid = [ceil(v['rows'], v['tile_rows']), 1, 1]
    elif family == 'moe_sum':
        grid = [ceil(v['hidden'], v['tile_hidden']), ceil(v['tokens'], v['tile_tokens']), 1]
    elif family == 'apply_rotary_pos_emb':
        if v['head_dim'] % 2 or not padded(v['padded_head_dim']) or v['padded_head_dim'] < v['head_dim']:
            raise ValueError('invalid rotary head geometry')
        grid = [v['tokens'], 1, 1]
    elif family == 'skip_layer_norm':
        if not padded(v['tile_columns']) or v['tile_columns'] < v['columns']:
            raise ValueError('reduction tile does not cover columns')
        grid = [v['rows'], 1, 1]
    else:
        grid = [ceil(v['rows'], v['tile_rows']), ceil(v['width'], v['tile_width']), 1]
    output_tiles = grid[0] * grid[1]
    if output_tiles > 2**53 - 1:
        raise ValueError('context exceeds exact feature range')
    # These exact bodies have no unknown runtime trip-count multiplier. MoE's
    # static_range(topk) and RoPE's constexpr head loops remain in static work.
    return dict(loop_tiles=1, output_tiles=output_tiles, bias_enabled=0, grid=grid)



def _operator_domain(family):
    return {"gemma_rms_norm": ("rows", "columns"),
            "moe_sum": ("tokens", "hidden", "experts"),
            "apply_rotary_pos_emb": ("tokens", "q_heads", "k_heads", "head_dim", "interleaved"),
            "skip_layer_norm": ("rows", "columns"),
            "swiglu": ("rows", "width"), "dswiglu": ("rows", "width")}[family]


def _operator_constexpr(family):
    return {"gemma_rms_norm": ("tile_rows", "tile_columns"),
            "moe_sum": ("hidden", "experts", "tile_tokens", "tile_hidden"),
            "apply_rotary_pos_emb": ("q_heads", "k_heads", "head_dim", "padded_head_dim", "interleaved"),
            "skip_layer_norm": ("tile_columns",),
            "swiglu": ("tile_rows", "tile_width"), "dswiglu": ("tile_rows", "tile_width")}[family]


def _operator_read(family, bound_args):
    result = {}
    for role, parameter in _operator_roles(family).items():
        if type(parameter) is dict:
            tensor = bound_args.get(parameter["tensor"])
            shape = getattr(tensor, "shape", ())
            if len(shape) != 2:
                raise ValueError("layout context requires a rank-two X tensor")
            result[role] = _positive(shape[parameter["axis"]])
            if _positive(shape[1]) != _positive(bound_args.get("N")):
                raise ValueError("layout context X columns disagree with N")
        else:
            value = bound_args.get(parameter)
            if role == "interleaved":
                if type(value) is not bool:
                    raise ValueError("layout context interleaved must be boolean")
                result[role] = value
            else:
                result[role] = _positive(value)
    return result


@dataclass(frozen=True)
class OperatorLayoutContext:
    """Explicit semantics for the six original non-matmul kernel bodies.

    Workloads follow the family domain order; tiles come from constexprs.
    Skip-layernorm rows come from bound X.shape[0], never a measured grid.
    """
    kernel: object
    family: str
    workloads: tuple

    def __post_init__(self):
        _operator_roles(self.family)
        domain = _operator_domain(self.family)
        if type(self.workloads) is not tuple or not 1 <= len(self.workloads) <= 16:
            raise ValueError("declare 1..16 immutable layout workloads")
        for row in self.workloads:
            if type(row) is not tuple or len(row) != len(domain):
                raise ValueError("invalid immutable operator workload")
            for role, value in zip(domain, row):
                if role == "interleaved":
                    if type(value) is not bool:
                        raise ValueError("interleaved workload must be boolean")
                else:
                    _positive(value)
        object.__setattr__(self, "workloads", tuple(sorted(set(self.workloads))))

    def bind(self, kernel, bound_args):
        if kernel is not self.kernel:
            raise ValueError("layout context belongs to a different JIT function")
        mapping = _operator_roles(self.family)
        constexpr_names = {p.name for p in kernel.params if p.is_constexpr}
        if not {mapping[r] for r in _operator_constexpr(self.family)} <= constexpr_names:
            raise ValueError("operator layout tile/static parameters must be constexpr")
        values = _operator_read(self.family, bound_args)
        workload = tuple(values[k] for k in _operator_domain(self.family))
        if workload not in self.workloads:
            raise ValueError("workload outside declared layout context domain")
        return _encode(dict(schema=OPERATOR_SCHEMA, family=self.family, origin="jit.bound_args",
                            roles=mapping, values=values, derived=_operator_derived(self.family, values)))


def _parse_operator(doc, payload):
    if doc["schema"] != OPERATOR_SCHEMA or doc["origin"] != "jit.bound_args":
        raise ValueError("invalid operator context provenance")
    if _encode(doc["roles"]) != _encode(_operator_roles(doc["family"])) or type(doc["values"]) is not dict:
        raise ValueError("invalid operator context roles/values")
    if _encode(doc["derived"]) != _encode(_operator_derived(doc["family"], doc["values"])):
        raise ValueError("inconsistent derived operator context")
    if _encode(doc) != payload:
        raise ValueError("layout context must use canonical serialization")
    return doc


def parse_context(payload):
    if type(payload) is not str or len(payload) > 4096:
        raise ValueError("invalid layout context serialization")
    doc = json.loads(payload)
    if type(doc) is not dict or set(doc) != {"schema", "family", "origin", "roles", "values", "derived"}:
        raise ValueError("invalid layout context fields")
    if doc["schema"] == OPERATOR_SCHEMA:
        return _parse_operator(doc, payload)
    if doc["schema"] != SCHEMA or doc["origin"] != "jit.bound_args":
        raise ValueError("invalid layout context provenance")
    roles = _roles(doc["family"])
    if doc["roles"] != roles or type(doc["values"]) is not dict or set(doc["values"]) != set(roles):
        raise ValueError("invalid layout context roles/values")
    for role in GEOMETRY:
        _positive(doc["values"][role])
    if "beta" in roles:
        _beta(doc["values"]["beta"])
    if _encode(doc["derived"]) != _encode(_derived(doc["family"], doc["values"])):
        raise ValueError("inconsistent derived layout context")
    if _encode(doc) != payload:
        raise ValueError("layout context must use canonical serialization")
    return doc


def bind_context(kernel, backend, device, spec, bound_args):
    if not getattr(backend, "supports_layout_workload_context", False):
        raise ValueError("backend does not support layout workload context")
    if type(spec) not in (MatmulLayoutContext, OperatorLayoutContext):
        raise TypeError("JIT layout_workload_context requires an explicit layout context declaration")
    payload = spec.bind(kernel, bound_args)
    # Bound the total context variants even when callers construct new specs.
    with kernel._hash_lock:
        if not hasattr(kernel, "_layout_context_variants"):
            kernel._layout_context_variants = {}
        variants = kernel._layout_context_variants.setdefault(device, set())
        if payload not in variants and len(variants) >= MAX_VARIANTS:
            raise ValueError("layout context variant budget exhausted")
        variants.add(payload)
    return payload


def validate_launch(payload, bound_args, grid):
    doc = parse_context(payload)
    if doc["schema"] == OPERATOR_SCHEMA:
        actual = _operator_read(doc["family"], bound_args)
        if actual != doc["values"]:
            raise ValueError("layout context launch argument mismatch")
        if len(grid) != 3 or any(type(x) is not int for x in grid) or list(grid) != doc["derived"]["grid"]:
            raise ValueError("layout context launch grid mismatch")
        return
    for role, parameter in doc["roles"].items():
        value = bound_args.get(parameter)
        actual = _beta(value) if role == "beta" else _positive(value)
        if actual != doc["values"][role]:
            raise ValueError("layout context launch argument mismatch: " + parameter)
    if len(grid) != 3 or any(type(x) is not int for x in grid) or list(grid) != doc["derived"]["grid"]:
        raise ValueError("layout context launch grid mismatch")


def guard_launcher(launcher, source, payload):
    """Guard both JIT launches and public CompiledKernel.run/grid launches."""
    parse_context(payload)
    if not hasattr(source, "fn"):
        raise ValueError("layout context requires ASTSource argument binding")
    names = tuple(source.fn.arg_names)

    def checked(*args):
        # Launcher ABI: 3 grid dims, stream, function, metadata, launch metadata,
        # enter hook, exit hook, then every bound AST argument (incl constexpr).
        if len(args) != 9 + len(names):
            raise ValueError("layout context launcher argument count mismatch")
        validate_launch(payload, dict(zip(names, args[9:])), args[:3])
        return launcher(*args)

    return checked

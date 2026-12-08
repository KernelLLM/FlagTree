"""Registered Wave launch identity and canonical executable fingerprint."""

import hashlib
import json
import struct
from hashlib import sha256

FIXED_SCHEMA = "early-analytic-fixed-program-v1"


def canonical_bytes(value):
    """Reject NaN/Infinity, preserve types, and ignore dictionary insertion order."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, ensure_ascii=False).encode()


def fingerprint(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(obj, names, where):
    _require(type(obj) is dict and set(obj) == set(names),
             f"{where}: fields must be {sorted(names)}")


def _positive_int(value, where):
    _require(type(value) is int and value > 0, f"{where}: positive integer required")


def _sha(value, where):
    _require(type(value) is str and len(value) == 64 and
             all(c in "0123456789abcdef" for c in value), f"{where}: SHA256 required")


def validate_fixed_program(program):
    """All options except num_warps/layout are deliberately part of identity."""
    _fields(program, {"schema", "source_sha256", "constexpr", "grid", "tensors",
                      "scalar_bindings", "options", "target"}, "fixed program")
    _require(program["schema"] == FIXED_SCHEMA, "fixed program schema mismatch")
    _sha(program["source_sha256"], "source")
    _require(type(program["target"]) is str and bool(program["target"]), "target required")
    _require(type(program["constexpr"]) is dict and bool(program["constexpr"]),
             "all constexpr, including tile dimensions, must be bound")
    _require(type(program["scalar_bindings"]) is dict, "scalar bindings required")
    _require(type(program["grid"]) is list and len(program["grid"]) == 3,
             "explicit three-dimensional grid required")
    for n in program["grid"]:
        _positive_int(n, "grid")
    options = program["options"]
    _require(type(options) is dict and {"num_stages", "num_ctas"} <= set(options),
             "complete fixed compilation options required")
    _require(not ({"num_warps", "layout_num_warps", "layout"} & set(options)),
             "variable warp/layout choices do not belong in fixed options")
    for name in ("num_stages", "num_ctas"):
        _positive_int(options[name], name)
    _require(type(program["tensors"]) is list and bool(program["tensors"]), "tensor metadata required")
    for tensor in program["tensors"]:
        _fields(tensor, {"shape", "stride", "dtype"}, "tensor")
        _require(type(tensor["shape"]) is list and type(tensor["stride"]) is list and
                 len(tensor["shape"]) == len(tensor["stride"]), "shape/stride rank mismatch")
        for n in tensor["shape"]:
            _positive_int(n, "tensor shape")
        _require(all(type(n) is int for n in tensor["stride"]), "integer strides required")
        _require(type(tensor["dtype"]) is str and bool(tensor["dtype"]), "dtype required")
    canonical_bytes(program)
    return fingerprint(program)



ELF64_HEADER = struct.Struct("<16sHHIQQQIHHHHHH")
ELF64_PROGRAM = struct.Struct("<IIQQQQQQ")
ELF64_SECTION = struct.Struct("<IIQQQQIIQQ")
SHF_ALLOC = 2
SHT_NOBITS = 8


def sha(payload):
    return sha256(payload).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def archived_metadata(case, bound, context):
    """Use the public JIT's proven storage relations. The ordinary bound receipt omits them."""
    cache = case.parent / "cache" / case.name
    default, ordinary, contexts = None, None, set()
    for binary in sorted(cache.glob(f"*/{bound['kernel']}.hsaco")):
        data = read(binary.with_suffix(".json"))
        if not data.get("layout_analytic_search"):
            if sha(binary.read_bytes()) == bound["hsaco_sha256"]:
                default, ordinary = data, binary
            continue
        program = data["layout_analytic_search"]["fixed_program"]
        actual = data["layout_execution_context"]
        if program["ttir_sha256"] != bound["ttir_sha256"] or sha(actual.encode()) != program["execution_context_sha256"]:
            continue
        obj = json.loads(actual)
        obj.pop("storage_separation", None)
        if obj == json.loads(context):
            contexts.add(actual)
    if default is None or len(contexts) != 1:
        raise ValueError(f"{case.name}: missing unique public JIT context or original HSACO")
    return default, contexts.pop(), exec_identity(ordinary.read_bytes(), default)



def cstr(table, start):
    return table[start:table.index(b"\0", start)].decode()


def parse_elf(raw):
    header = ELF64_HEADER.unpack_from(raw)
    ident, kind, machine, version, entry, phoff, shoff, flags, _, phsize, phnum, shsize, shnum, names = header
    assert ident[:7] == b"\x7fELF\x02\x01\x01" and machine == 224
    assert phsize == ELF64_PROGRAM.size and shsize == ELF64_SECTION.size
    table = [ELF64_SECTION.unpack_from(raw, shoff + i * shsize) for i in range(shnum)]
    names_header = table[names]
    names_raw = raw[names_header[4]:names_header[4] + names_header[5]]
    sections = {}
    for name, typ, attr, addr, offset, size, _, _, align, stride in table[1:]:
        key = cstr(names_raw, name)
        data = None if typ == SHT_NOBITS else sha(raw[offset:offset + size])
        assert key not in sections
        sections[key] = dict(type=typ, flags=attr, addr=addr, size=size, align=align, stride=stride, data_sha256=data)
    programs = [ELF64_PROGRAM.unpack_from(raw, phoff + i * phsize) for i in range(phnum)]
    return (ident.hex(), kind, machine, version, entry, flags, programs), sections



def exec_identity(elf, meta):
    headers, all_sections = parse_elf(elf)
    loaded = {name: section for name, section in all_sections.items()
              if section["flags"] & SHF_ALLOC}
    launch = {name: meta[name] for name in ("name", "num_warps", "num_ctas", "shared", "target")}
    canonical = json.dumps([headers, loaded, launch], sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode()).hexdigest()


def physical_members(warps, candidates, lower, limit, default_fingerprint=None):
    """Retain the ordinary head and the first X other distinct normal executables."""
    from triton.runtime.errors import HSACOError

    seen, kept, compiled = set(), [], []
    for index, row in enumerate(candidates):
        point = dict(num_warps=warps, raw_trial=index, early_sha256=row["early_sha256"])
        try:
            elf, metadata = lower(row)
            fingerprint = exec_identity(elf, metadata)
            if index == 0 and default_fingerprint is not None and fingerprint != default_fingerprint:
                raise ValueError("Normal lowering differs from the registered ordinary execution")
            point.update(fingerprint=fingerprint, hsaco_sha256=sha256(elf).hexdigest())
            if fingerprint not in seen and len(kept) <= limit:
                seen.add(fingerprint)
                point["trial"] = len(kept)
                kept.append(row | dict(raw_depth=row["depth"], depth=len(kept) + 1))
        except (HSACOError, RuntimeError, ValueError) as error:
            if index == 0:
                raise ValueError(f"Normal lowering rejected the W{warps} ordinary head") from error
            point["failure"] = str(error)
        compiled.append(point)
    return kept, compiled

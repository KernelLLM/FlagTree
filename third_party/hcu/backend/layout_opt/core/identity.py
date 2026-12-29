"""Frozen program, per-pool candidate, projection and descriptor-bound IR identities."""

import hashlib
import json
from pathlib import Path


def digest(payload):
    return hashlib.sha256(payload.encode()).hexdigest()


def fixed_program_identity(ttir, options, grid):
    fixed_options = {
        name: value for name, value in options.__dict__.items()
        if name not in ("num_warps", "warp_size", "layout_num_warps",
                        "layout_execution_context", "layout_workload_context")
        and not name.startswith("layout_analytic_")
    }
    fixed = dict(schema="early-fixed-ttir-program-v1", ttir_sha256=digest(ttir),
                 execution_context_sha256=digest(options.layout_execution_context),
                 grid=grid, fixed_options=fixed_options)
    return fixed, digest(json.dumps(fixed, sort_keys=True, separators=(",", ":"), default=str))


def candidate_key(row):
    return row["num_warps"], row["trial"]


def ordinary_event_identity(module, descriptor_abi):
    contents = module.str_nodebug()
    abi = json.dumps(descriptor_abi, sort_keys=True, separators=(",", ":"))
    return dict(normal_sha256=digest(contents), normal_with_abi_sha256=digest(abi + "\n" + contents))


def physical_input_identity(row, *, scored=False):
    """The absence of a verified suffix in an active Normal pool is terminal for this arm."""
    if "physical_input_sha256" in row:
        return row["physical_input_sha256"]
    return row["input_sha256"] if scored else row["materialized_input_sha256"]


def event_input_identity(row):
    binding = row.get("ordinary_event_binding")
    return binding["normal_sha256"] if binding else row["input_sha256"]


def same_scored_layout(native, projection, deployed):
    return (projection.str_nodebug() == deployed.str_nodebug()
            or native.same_scored_layout(projection, deployed))


def load_candidate(root, row, parse_module, *, scored):
    materialized = row["materialized_input_sha256"]
    fingerprint = row.get("early_input_sha256", row["input_sha256"]) if scored else materialized
    stem = "scored-candidate" if fingerprint != materialized else "candidate"
    module = parse_module(Path(root) / f"warps-{row['num_warps']}" / f"{stem}-{row['trial']}.ttgir")
    if digest(module.str_nodebug()) != fingerprint:
        raise ValueError("unified replay TTGIR differs from frozen representation")
    return module

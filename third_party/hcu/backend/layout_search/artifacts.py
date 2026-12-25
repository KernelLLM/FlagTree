"""Acquire verified layout artifacts and finalize their binaries."""
from __future__ import annotations
from contextlib import nullcontext
import json
from functools import lru_cache
from pathlib import Path
from .contracts import ContractError
from .compiler import LoweredVariant
from .budget import check_deadline


def read_verified_variant(directory, *, stage='isa', deadline=None):
    """Strong acquisition once per immutable file generation, bounded in-process."""
    artifact, _, _ = acquire_variant(directory, stage=stage, deadline=deadline)
    return artifact


def acquire_variant(directory, *, stage='isa', deadline=None):
    """Acquire the artifact, sealed file generations, and ABI at one boundary."""
    from .stage_cache import read_stable, sha, token
    if deadline is not None: check_deadline(deadline)
    directory=Path(directory).resolve()
    manifest_path = directory / 'manifest.json'
    manifest_generation = token(manifest_path)
    manifest_text = read_stable(manifest_path)
    signature = []
    for name, digest in sorted(json.loads(manifest_text).get('files', {}).items()):
        if Path(name).name != name or name in ('.', '..'):
            raise ContractError('Unsafe artifact reference')
        signature.append((name, token(directory / name), digest))
    artifact, abi = _read_verified_variant(directory, stage, tuple(signature), manifest_text)
    if token(manifest_path) != manifest_generation:
        raise ContractError('Variant manifest generation changed during acquisition')
    signature.append(('manifest.json', manifest_generation, sha(manifest_text)))
    if deadline is not None: check_deadline(deadline)
    return artifact, signature, abi


@lru_cache(maxsize=256)
def _read_verified_variant(directory, stage, signature, manifest_text):
    from .stage_cache import read_stable, sha, token
    directory = Path(directory)
    manifest = json.loads(manifest_text)
    ready = manifest.get('status') == 'complete'
    if manifest.get('schema') != 'hcu-variant-artifact.v1' or \
            not (ready or stage == 'ttgir' and manifest.get('status') == 'ttgir_ready'):
        raise ContractError('Variant is not complete for the requested stage')
    required = {'compiler-metadata.json', 'final.ttgir', 'lowered-certificate.json'}
    if stage == 'isa': required |= {'kernel.llir', 'kernel.amdgcn'}
    elif stage != 'ttgir': raise ContractError('Unknown variant readiness stage')
    if not required <= set(manifest.get('files', {})):
        raise ContractError('Variant evidence is incomplete')
    payloads = {}
    for filename, generation, digest in signature:
        path = directory / filename
        data = read_stable(path)
        if sha(data) != digest or token(path) != generation:
            raise ContractError('Variant content changed: ' + filename)
        if filename in ('compiler-metadata.json', 'lowered-certificate.json', 'kernel-abi.json'):
            payloads[filename] = data
    metadata = json.loads(payloads['compiler-metadata.json'])
    certificate = json.loads(payloads['lowered-certificate.json'])
    if not certificate.get('passed'): raise ContractError('Selected layout did not survive lowering')
    if metadata.get('arch') != 'gfx936' or metadata.get('warp_size') != 64:
        raise ContractError('The selected artifact is not gfx936/Wave64')
    if metadata.get('hash') != manifest.get('variant_id'):
        raise ContractError('Native metadata belongs to another variant')
    artifact = LoweredVariant(manifest['variant_id'], directory, metadata, certificate, True, 'isa' if ready else 'ttgir')
    return artifact, payloads.get('kernel-abi.json')


def finalize_selected_binary(directory, *, deadline=None, workers=None, selection=None):
    """Verify a hot binary or link it under the caller's bounded worker lifetime."""
    directory=Path(directory)
    if workers is not None:
        if deadline is not None and deadline != workers.deadline:
            raise ContractError('Binary finalization must share its worker deadline')
        deadline = workers.deadline
    if (directory/'binary-manifest.json').is_file():
        from .compiler import verified_binary_path
        lowered=read_verified_variant(directory,deadline=deadline)
        return verified_binary_path(directory,lowered.id)
    from .compiler import verify_selection
    verify_selection(directory, selection)
    if deadline is not None:
        # Linking may enter Native code or wait for clang/cache locks. Reuse
        # compiler isolation so the same search deadline can cancel descendants.
        check_deadline(deadline)
        if workers is None:
            import tempfile
            from .candidates import CandidateWorkers
            log_root = Path(tempfile.mkdtemp(prefix='binary-finalization-', dir=directory))
            scope = CandidateWorkers(deadline, log_root, worker_count=1)
        else:
            scope = nullcontext(workers)
        with scope as active:
            result = active.run({'schema': 'hcu-candidate-worker.v1', 'phase': 'finalize-binary', 'selection': selection,
                                 'artifact_directory': str(directory.resolve())})
        check_deadline(deadline)
        return Path(result['binary'])
    from .compiler import finalize_variant_binary
    return finalize_variant_binary(read_verified_variant(directory))


def executable_observations(bundle):
    """Post-selection ISA evidence. Call bindings retain the per-occurrence grid in the graph."""
    import re
    from collections import Counter

    resources = {'amdhsa_next_free_vgpr', 'amdhsa_next_free_sgpr', 'amdhsa_group_segment_fixed_size',
                 'amdhsa_private_segment_fixed_size', 'vgpr_spill_count', 'sgpr_spill_count'}
    variants = {}
    for artifact in bundle.artifacts.values():
        if artifact.id in variants:
            continue
        counts, usage = Counter(), {}
        with (artifact.directory / 'kernel.amdgcn').open() as stream:
            for line in stream:
                fields = line.strip().split(None, 1)
                if not fields:
                    continue
                opcode = fields[0]
                if opcode.startswith(('ds_', 'global_', 'buffer_', 'flat_', 'v_mfma', 'v_mmac', 'v_wmma')):
                    counts[opcode] += 1
                key = opcode.strip('.:')
                if key in resources and len(fields) == 2:
                    match = re.match(r'[0-9]+', fields[1])
                    if match:
                        usage[key] = int(match.group())
        binary = json.loads((artifact.directory / 'binary-manifest.json').read_text())
        variants[artifact.id] = dict(num_warps=artifact.metadata.get('num_warps'),
            shared_bytes=artifact.metadata.get('shared'), hsaco_sha256=binary['sha256'],
            static_instruction_counts=dict(counts), static_resources=usage,
            link_cache_hit=binary.get('hsaco_stage_cache_hit'))
    return {'calls': {call: product.id for call, product in bundle.artifacts.items()}, 'variants': variants}


def official_bundle(graph,sources,report_path,*,status,reason,deadline=None,artifacts=None,
                    existing_binary=False):
    """Reuse a successful original JIT before any selected kernel is launched."""
    from .contracts import OperatorPlan
    from .outcome import WinnerBundle
    from .selection import Choice
    selected={}
    for call in graph.calls:
        path=sources[call.id].ttir.parent/'official'
        if not (path/'manifest.json').is_file():return None
        artifact=artifacts[call.id] if artifacts is not None else read_verified_variant(path,deadline=deadline)
        if artifact.metadata['layout_search_source_sha256']!=call.specialization:
            raise ContractError('Official fallback source changed')
        selected[call.id]=artifact
    plan=OperatorPlan(graph.id,tuple((c.id,selected[c.id].id) for c in graph.calls))
    choice=Choice(plan.id,status,reason)
    if existing_binary:
        from .compiler import verified_binary_path
        binaries={a.id:verified_binary_path(a.directory,a.id) for a in selected.values()}
        if any(path is None for path in binaries.values()):
            raise ContractError('Already captured ordinary JIT binary is missing')
    else:
        binaries={a.id:finalize_selected_binary(a.directory) for a in selected.values()}
    return WinnerBundle(graph.id,choice,selected,Path(report_path),binaries)

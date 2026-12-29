"""Native materialization checks and exact complete-module equivalence.

These certificates concern the actual private materialized module and its
continuation, not a projection of selected anchors or a performance score.
"""
import hashlib
import json
from pathlib import Path
import time

from .candidate_records import expand_verification_delta, unpack_candidate_record
from .candidate_workspace import storage_full
from .contracts import ContractError, canonical_value, identity
from .domains import _typed_plan
from .serde import kernel_plan_from_dict
from .stage_cache import read_stable


def verify_materializations(compiler, items, directory, *, interfaces=None, progress=None, publish=False,
                            deadline=None, on_result=None):
    snapshot = interfaces if interfaces is not None else compiler
    compilation = compiler.interface_identity if interfaces is not None else compiler.compilation_identity
    directory = Path(directory) / compilation
    directory.mkdir(parents=True, exist_ok=True)
    results = []
    initial_hits = getattr(snapshot, 'shared_input_hits', 0)
    choices = {}
    last_progress = -float('inf')
    accepted = 0
    timings = {key: 0.0 for key in ('record_validation',
                                    'selected_ir_preparation', 'ir_serialization', 'ir_persistence',
                                    'artifact_publication')}
    for ordinal, item in enumerate(items):
        if deadline is not None:
            from .budget import check_deadline
            check_deadline(deadline)
        row = dict(plan_id=item['plan_id'])
        try:
            begin = time.monotonic()
            if 'delta' in item:
                from .native import baseline_materialization
                if not hasattr(snapshot, '_verification_baseline'):
                    baseline = baseline_materialization(snapshot.catalog)
                    snapshot._verification_baseline = baseline, {op['id']: op for op in baseline['operations']}
                spec = expand_verification_delta(*snapshot._verification_baseline, item['delta'])
                plan = _typed_plan(compiler, spec, snapshot=interfaces)
            else:
                record = unpack_candidate_record(item['record'])
                plan = kernel_plan_from_dict(record['plan'], choice_cache=choices)
                spec = record['specification']
                if plan != _typed_plan(compiler, spec, snapshot=interfaces):
                    raise ContractError('Verification record does not reproduce the compiler plan')
            if plan.id != item['plan_id']:
                raise ContractError('Verification request does not reproduce its compiler snapshot')
            timings['record_validation'] += time.monotonic() - begin
            begin = time.monotonic()
            prepared = compiler.prepare_selected_ir(spec, interfaces=interfaces)
            timings['selected_ir_preparation'] += time.monotonic() - begin
            for name, value in prepared.get('times', {}).items():
                timings['prepare.' + name] = timings.get('prepare.' + name, 0.) + value
            if not prepared['certificate']['passed']:
                raise ContractError('Final candidate did not retain every selected physical anchor')
            begin = time.monotonic()
            canonical = prepared['final_ir'].encode()
            text = prepared['materialized_ir'].encode()
            digest = hashlib.sha256(text).hexdigest()
            timings['ir_serialization'] += time.monotonic() - begin
            begin = time.monotonic()
            path = directory / (plan.id + '.ttgir')
            if path.exists():
                if read_stable(path) != text:
                    raise ContractError('Immutable verified materialization changed')
            else:
                temporary = path.with_suffix('.tmp')
                temporary.write_bytes(text)
                temporary.replace(path)
            final = directory / (plan.id + '.final.ttgir')
            if final.exists() and read_stable(final) != canonical:
                raise ContractError('Immutable normalized candidate changed')
            if not final.exists():
                temporary = final.with_suffix('.tmp')
                temporary.write_bytes(canonical)
                temporary.replace(final)
            # This is the same complete semantic metadata consumed by
            # codegen. Per-plan tracing fields are excluded in _stage too.
            metadata = {k: v for k, v in prepared['metadata'].items()
                        if k not in ('hash', 'layout_plan_id', 'layout_search_source_sha256')}
            context = dict(codegen_identity=compiler.codegen_identity,
                           metadata=metadata, arguments=prepared['arguments'])
            # Preserve tuple/list and every other typed contract in the
            # JSON proof. Plain JSON would silently erase this distinction
            # and fail its own content identity on reload.
            typed_context = canonical_value(context)
            semantic = prepared.get('semantic_ir', canonical.decode()).encode()
            semantic_path = directory / (plan.id + '.semantic.ttgir')
            if semantic_path.exists() and read_stable(semantic_path) != semantic:
                raise ContractError('Immutable semantic candidate IR changed')
            if not semantic_path.exists(): semantic_path.write_bytes(semantic)
            normalization_evidence = {}
            if prepared.get('physical_normalization_ir') is not None:
                for stage, text in zip(('before', 'after'), prepared['physical_normalization_ir']):
                    target = directory / (plan.id + '.physical-' + stage + '.ttgir')
                    data = text.encode()
                    if target.exists() and read_stable(target) != data:
                        raise ContractError('Immutable physical-normalization evidence changed')
                    if not target.exists(): target.write_bytes(data)
                    normalization_evidence[stage] = dict(path=str(target), sha256=hashlib.sha256(data).hexdigest())
            proof = directory / (plan.id + '.final.json')
            proof_data = json.dumps(dict(schema='hcu-final-candidate-verification.v2',
                context=typed_context, physical_survival=prepared['certificate'],
                expectations=prepared['expectations'],
                equivalence_ir=dict(path=str(semantic_path), sha256=hashlib.sha256(semantic).hexdigest(),
                    representation=prepared.get('semantic_ir_representation',
                        'native-op-print-without-debug-locations.v1')),
                physical_normalization=prepared.get('physical_normalization'),
                normalization_evidence=normalization_evidence),
                sort_keys=True, separators=(',', ':')).encode()
            if proof.exists() and read_stable(proof) != proof_data:
                raise ContractError('Immutable final candidate proof changed')
            if not proof.exists(): proof.write_bytes(proof_data)
            row.update(canonical_ttgir=str(final),
                canonical_sha256=hashlib.sha256(canonical).hexdigest(),
                final_layout_verified=True, final_verification=str(proof),
                final_verification_sha256=hashlib.sha256(proof_data).hexdigest(),
                normalization='selected-suffix-and-physical-survival.v1',
                equivalence_ttgir=str(semantic_path),
                equivalence_sha256=hashlib.sha256(semantic).hexdigest(),
                codegen_context=identity(context), continuation='final-ttgir')
            timings['ir_persistence'] += time.monotonic() - begin
            row.update(status='accepted', native_materialization_verified=True,
                       materialized_ttgir=str(path), materialized_sha256=digest,
                       compilation_identity=compilation)
            if publish:
                from .compiler import publish_verified_variant
                begin = time.monotonic()
                artifact = publish_verified_variant(compiler, spec, prepared, row)
                timings['artifact_publication'] += time.monotonic() - begin
                row.update(artifact_directory=str(artifact.directory), artifact_id=artifact.id, artifact_stage='ttgir')
            accepted += 1
        except TimeoutError:
            raise
        except Exception as error:
            if storage_full(error):
                raise
            from .compiler import CandidateLoweringError, EmptySharedFactory
            rejected=isinstance(error,(ValueError,CandidateLoweringError))
            row.update(status='rejected' if rejected else 'unfinished',execution_status='completed' if rejected else 'failed',
                       error_type=type(error).__name__, reason=str(error))
            if isinstance(error, EmptySharedFactory):
                row['empty_shared_factory'] = error.fingerprint
            if getattr(error, 'survival_certificate', None) is not None:
                row['physical_survival'] = error.survival_certificate
        results.append(row)
        if on_result is not None: on_result(results)
        now = time.monotonic()
        if progress is not None and (now - last_progress >= 5 or ordinal + 1 == len(items)):
            last_progress = now
            progress(completed=ordinal + 1, total=len(items), accepted=accepted,
                     rejected=ordinal + 1 - accepted)
    compiler.shared_input_reuses = getattr(snapshot, 'shared_input_hits', 0) - initial_hits
    compiler.verification_timings = timings
    return results


class MaterializationIndex:
    """Merge only exact IR bytes under the same codegen/continuation contract."""
    def __init__(self):
        self.entries = {}

    def find_or_add(self, plan_id, certificate):
        if not certificate.get('native_materialization_verified'):
            raise ContractError('Missing native complete-materialization certificate')
        if not certificate.get('final_layout_verified') or certificate.get('continuation') != 'final-ttgir':
            raise ContractError('Missing complete final-layout survival proof')
        path = Path(certificate['equivalence_ttgir'])
        digest = certificate['equivalence_sha256']
        data = read_stable(path)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ContractError('Verified materialization bytes changed')
        proof = read_stable(certificate['final_verification'])
        if hashlib.sha256(proof).hexdigest() != certificate['final_verification_sha256']:
            raise ContractError('Verified final-layout proof changed')
        decoded = json.loads(proof)
        if decoded.get('schema') != 'hcu-final-candidate-verification.v2':
            raise ContractError('Unknown final verification schema')
        exact_context = json.dumps(decoded['context'], sort_keys=True, separators=(',', ':'), allow_nan=False)
        if (not decoded['physical_survival']['passed'] or
                hashlib.sha256(exact_context.encode()).hexdigest() != certificate['codegen_context']):
            raise ContractError('Final candidate metadata/survival does not reproduce its certificate')
        receipt = decoded['equivalence_ir']
        if (receipt.get('path') != str(path) or receipt.get('sha256') != digest or
                receipt.get('representation') not in ('native-op-print-without-debug-locations.v1',
                                                       'native-full-ir-with-observable-locations.v1')):
            raise ContractError('Semantic IR does not reproduce its final verification proof')
        if hashlib.sha256(read_stable(certificate['canonical_ttgir'])).hexdigest() != certificate['canonical_sha256']:
            raise ContractError('Verified full final IR bytes changed')
        for evidence in decoded['normalization_evidence'].values():
            if hashlib.sha256(read_stable(evidence['path'])).hexdigest() != evidence['sha256']:
                raise ContractError('Verified physical-normalization evidence changed')
        key = exact_context, digest
        values = self.entries.setdefault(key, [])
        for previous, previous_path in values:
            # The digest locates a bucket. It is not an equivalence proof.
            if read_stable(previous_path) == data:
                return previous
        values.append((plan_id, path))
        return None

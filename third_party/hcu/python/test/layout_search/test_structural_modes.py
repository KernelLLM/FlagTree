"""Structural variants retain source identity and seal their semantic evidence."""
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package

load_package()
worker = importlib.import_module(PACKAGE_NAME + '.candidate_worker')
compiler = importlib.import_module(PACKAGE_NAME + '.compiler')
runtime = importlib.import_module(PACKAGE_NAME + '.runtime')
contracts = importlib.import_module(PACKAGE_NAME + '.contracts')


class StructuralModeTests(unittest.TestCase):
    def test_session_cannot_reuse_identity_snapshot_for_packed_graph(self):
        made = []
        def factory(request, *, original=False):
            result = SimpleNamespace(constructor_times={}, mode='original' if original else request['structural_mode'])
            made.append(result)
            return result
        session = worker.CompilerSession()
        request = {'source_sha256': 'frozen-source', 'options': {'num_warps': 1}, 'structural_mode': 'identity'}
        with patch.object(worker, 'make_compiler', factory):
            identity = session.compiler(request)
            packed = session.compiler(dict(request, structural_mode='inputs'))
            self.assertIsNot(identity, packed)
            self.assertIs(identity, session.compiler(request))
            self.assertIs(packed, session.compiler(dict(request, structural_mode='inputs')))
            original = session.compiler(request, original=True)
            self.assertIs(original, session.compiler(dict(request, structural_mode='all'), original=True))
        self.assertEqual(len(made), 3)

    def make_compiler(self, root):
        source = root / 'source.ttir'; source.write_text('module {}\n')
        obj = compiler.KernelCompiler.__new__(compiler.KernelCompiler)
        obj.source = source
        obj.source_identity = hashlib.sha256(source.read_bytes()).hexdigest()
        obj.compilation_identity = 'frozen-structural-context'
        obj.structural_mode = 'inputs'
        obj.structural_ttir = 'module attributes {test_transformed = true} {}\n'
        obj.structural_proof = {'schema': 'hcu-static-field-packing.v1', 'groups': [],
                                'gpu_correctness_checked': False}
        obj.stage_cache = SimpleNamespace(events=[])
        return obj

    def test_original_and_transformed_ir_and_proof_are_sealed_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); obj = self.make_compiler(root)
            artifact = root / 'artifact'; artifact.mkdir()
            obj.write_structural_evidence(artifact)
            certificate = {'passed': True}
            (artifact / 'final.ttgir').write_text('module {}\n')
            (artifact / 'lowered-certificate.json').write_text(json.dumps(certificate))
            compiler.seal_variant_artifact(artifact, 'variant', {'arch': 'gfx936', 'warp_size': 64, 'hash': 'variant'},
                              certificate, {}, 'ttgir', compilation_identity=obj.compilation_identity,
                              source_identity=obj.source_identity, structural_mode=obj.structural_mode)
            manifest = json.loads((artifact / 'manifest.json').read_text())
            self.assertEqual(manifest['structural_mode'], 'inputs')
            self.assertTrue({'structural-source.ttir', 'structural-transformed.ttir', 'structural-proof.json'}
                            <= set(manifest['files']))
            runtime.read_verified_variant(artifact, stage='ttgir')
            (artifact / 'structural-proof.json').write_text('{}')
            with self.assertRaisesRegex(contracts.ContractError, 'Variant content changed'):
                runtime.read_verified_variant(artifact, stage='ttgir')

    def test_source_mutation_cannot_be_hidden_by_structural_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); obj = self.make_compiler(root)
            obj.source.write_text('changed original\n')
            with self.assertRaisesRegex(contracts.ContractError, 'Original TTIR changed'):
                obj.write_structural_evidence(root / 'artifact')


if __name__ == '__main__':
    unittest.main()

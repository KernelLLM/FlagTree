import importlib
import json
from pathlib import Path
import tempfile
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
artifacts = importlib.import_module(PACKAGE_NAME + '.artifacts')
engine = importlib.import_module(PACKAGE_NAME + '.compiler')


class ArtifactCacheTests(unittest.TestCase):
    def fixture(self, root):
        compiler = engine.KernelCompiler.__new__(engine.KernelCompiler)
        compiler.compilation_identity = 'compiler-content'
        compiler.catalog = {'module_fingerprint': 'snapshot'}
        plan = {'module_fingerprint': 'snapshot'}
        key = c.identity(('hcu-variant.v1', compiler.compilation_identity, plan))
        directory = root / key; directory.mkdir()
        names = ('plan.json', 'planning.ttgir', 'materialized.ttgir', 'materialized-expectations.json',
                 'final.ttgir', 'lowered-certificate.json', 'kernel.llir', 'kernel.amdgcn',
                 'compiler-metadata.json', 'lowering-times.json')
        for name in names:
            (directory / name).write_text('{}' if name.endswith('.json') else 'compiler evidence')
        (directory / 'compiler-metadata.json').write_text(json.dumps({'name': 'entry', 'arch': 'gfx936', 'warp_size': 64, 'hash': key}))
        (directory / 'lowered-certificate.json').write_text(json.dumps({'passed': True}))
        manifest = {'schema': 'hcu-variant-artifact.v1', 'variant_id': key, 'status': 'complete',
                    'compilation_identity': compiler.compilation_identity,
                    'files': {name: engine.file_sha256(directory / name) for name in names}}
        (directory / 'manifest.json').write_text(json.dumps(manifest))
        return compiler, plan, directory, manifest

    def test_verified_complete_cache_does_not_compile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); compiler, plan, directory, _ = self.fixture(root)
            result = artifacts.read_verified_variant(directory)
            self.assertTrue(result.cache_hit)
            self.assertEqual(result.metadata['name'], 'entry')

    def test_missing_native_evidence_is_not_a_complete_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); compiler, plan, directory, manifest = self.fixture(root)
            manifest['files'].pop('kernel.amdgcn')
            (directory / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(c.ContractError): artifacts.read_verified_variant(directory)

    def test_tampered_artifact_not_used(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); compiler, plan, directory, _ = self.fixture(root)
            (directory / 'kernel.amdgcn').write_text('tampered')
            with self.assertRaises(c.ContractError): artifacts.read_verified_variant(directory)

    def test_layout_survival_failure_not_selected_from_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); compiler, plan, directory, manifest = self.fixture(root)
            (directory / 'lowered-certificate.json').write_text(json.dumps({'passed': False}))
            manifest['files']['lowered-certificate.json'] = engine.file_sha256(directory / 'lowered-certificate.json')
            (directory / 'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(c.ContractError): artifacts.read_verified_variant(directory)

    def test_foreign_selection_rejected_before_continuation(self):
        with tempfile.TemporaryDirectory() as temp:
            _, _, directory, _ = self.fixture(Path(temp))
            with self.assertRaises(c.ContractError):
                engine.verify_selection(directory, {'plan_id': 'unrelated', 'calls': []})


if __name__ == '__main__': unittest.main()

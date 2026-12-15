"""Encoded snapshots have explicit identity and never alias an early source."""
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package

load_package()
sources = importlib.import_module(PACKAGE_NAME + '.sources')
worker = importlib.import_module(PACKAGE_NAME + '.candidate_worker')
contracts = importlib.import_module(PACKAGE_NAME + '.contracts')
compiler = importlib.import_module(PACKAGE_NAME + '.compiler')


class EncodedSourceTests(unittest.TestCase):
    def test_default_identity_is_preserved_and_encoded_source_is_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.mlir'; source.write_text('module {}')
            options = {'num_warps': 4}
            early = sources.KernelSource(source, options)
            self.assertEqual(early.id, contracts.identity((compiler.file_sha256(source), options)))
            self.assertNotEqual(early.id, sources.KernelSource(source, options, 'ttgir').id)
            with self.assertRaises(contracts.ContractError):
                sources.KernelSource(source, options, 'llvm')

    def test_live_session_separates_identical_bytes_at_different_stages(self):
        made = []
        def factory(request, *, original=False):
            result = SimpleNamespace(constructor_times={}, stage=request.get('source_stage', 'ttir'))
            made.append(result); return result
        request = {'source_sha256': 'same-bytes', 'options': {'num_warps': 4}}
        session = worker.CompilerSession()
        with patch.object(worker, 'make_compiler', factory):
            early = session.compiler(request)
            encoded = session.compiler(dict(request, source_stage='ttgir'))
            self.assertIsNot(early, encoded)
            self.assertIs(early, session.compiler(request))
            self.assertIs(encoded, session.compiler(dict(request, source_stage='ttgir')))
        self.assertEqual(len(made), 2)

    def test_encoded_input_rejects_early_structural_pipeline_before_imports(self):
        with self.assertRaises(contracts.ContractError):
            compiler.KernelCompiler('unused', source_stage='ttgir', structural_mode='inputs')
        with self.assertRaises(contracts.ContractError):
            compiler.KernelCompiler('unused', source_stage='ttgir', late_pipeline=True)


if __name__ == '__main__': unittest.main()

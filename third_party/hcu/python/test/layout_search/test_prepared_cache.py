import importlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import inspect
import textwrap
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package
import test_host as fixtures
from test_search import Provider
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
f = importlib.import_module(PACKAGE_NAME + '.frontend')
h = importlib.import_module(PACKAGE_NAME + '.host')
s = importlib.import_module(PACKAGE_NAME + '.search')
o = importlib.import_module(PACKAGE_NAME + '.operator')
pc = importlib.import_module(PACKAGE_NAME + '.prepared_cache')
engine = importlib.import_module(PACKAGE_NAME + '.compiler')
selection = importlib.import_module(PACKAGE_NAME + '.selection')


class Kernel(fixtures.Kernel):
    cache_key = 'real-device-dependencies-v1'
    used_global_vals = {}


kernel = Kernel()


def region(x, scale):
    kernel[(1,)](x, x, scale, num_warps=4)


def repeated_region(x, scale):
    kernel[(1,)](x, x, scale, num_warps=4)
    kernel[(2,)](x, x, scale, num_warps=4)


def in_place(x, scale):
    x.add_(scale)


def with_entry(extraction, function):
    entry = pc.entry_source_identity(function, textwrap.dedent(inspect.getsource(function)))
    return replace(extraction, graph=replace(extraction.graph, entry_identity=entry))


class PreparedCacheTests(unittest.TestCase):
    def fixture(self, root, *, shared=False, entry=None):
        root = Path(root); specs = {'x': fixtures.HostTests().tensor(), 'scale': 256}
        def exporter(jit, values, grid, directory, *, callsite, options):
            directory = Path(directory); directory.mkdir(parents=True)
            owner = 'call0' if shared else callsite
            ttir = directory.parent / owner / 'kernel.ttir'
            if owner == callsite:
                ttir.write_text('actual frozen TTIR')
            original = fixtures.HostTests().exporter(jit, values, grid, directory, callsite=callsite, options=options)
            call = replace(original.call, specialization=engine.file_sha256(ttir))
            occurrence_record = directory / 'frontend.json'
            export = f.FrontendExport(call, s.KernelSource(ttir, options), original.controls, original.tensors,
                                      (), 'frontend-source', {'compile_hash': 'official-v1'}, occurrence_record)
            record = {'schema': 'hcu-frontend-export.v2',
                'call': asdict(call), 'options': options, 'controls': [asdict(x) for x in export.controls],
                'tensors': [asdict(x) for x in export.tensors], 'arguments': [],
                'frontend_identity': export.frontend_identity, 'jit_identity': export.jit_identity,
                'invocation_identity': f.invocation_identity(jit, values, grid, options, jit_identity=export.jit_identity)}
            if owner != callsite:
                record['specialization_callsite'] = owner
            occurrence_record.write_text(json.dumps(record))
            return export
        function = repeated_region if shared else region
        extraction = h.MetadataHostExtractor(root / 'frontend', exporter=exporter,
            kernel_types=(Kernel,)).extract(function, specs)
        extraction = with_entry(extraction, entry or function)
        source = extraction.sources['call0']; provider = Provider()
        space = provider.discover(source, None, None)
        artifact = provider.lower(space.variants[space.baseline_id], None, root / 'search/artifacts')
        binary = artifact.directory / 'kernel.hsaco'; binary.write_bytes(b'actual binary')
        (artifact.directory / 'binary-manifest.json').write_text(json.dumps({
            'variant_id': artifact.id, 'sha256': engine.file_sha256(binary)}))
        report = root / 'search/report.json'; report.write_text('{"status":"committed"}')
        (root / 'search/input.json').write_text(json.dumps({'graph': asdict(extraction.graph)}))
        bundle = s.WinnerBundle(extraction.graph.id, selection.Choice('plan', 'selected', 'model', ()),
            {call.id: artifact for call in extraction.graph.calls}, report, {artifact.id: binary})
        prepared = SimpleNamespace(input_specs=specs, extraction=extraction, bundle=bundle)
        with patch.object(pc, 'deployment_identity', return_value='compiler-v1'):
            pc.save_prepared_operator(prepared)
        return specs, prepared

    def load(self, specs, root, *, compiler='compiler-v1', function=region):
        def extractor(directory, *, exporter, fixture):
            # The host interpreter is a CPU-only stand-in for actual official
            # launches; production reload always uses JITHostExtractor.
            registry = SimpleNamespace(convert=lambda value: value)
            def forward(jit, values, grid, path, *, callsite, options):
                return exporter(jit, values, grid, path, callsite=callsite, options=options,
                                compiled_kernel=object(), tensor_registry=registry)
            metadata = h.MetadataHostExtractor(directory, exporter=forward, kernel_types=(Kernel,))
            return SimpleNamespace(extract=lambda function, args: with_entry(metadata.extract(function, args), function))
        with patch.object(pc, 'deployment_identity', return_value=compiler), \
             patch.object(pc, 'TensorRegistry', return_value=SimpleNamespace(convert=lambda value: value)), \
             patch.object(pc, 'JITHostExtractor', side_effect=extractor), \
             patch.object(pc, 'official_specialization', return_value=({'compile_hash': 'official-v1'}, {})), \
             patch.object(o, 'PreparedOperator', side_effect=lambda function, inputs, extraction, bundle:
                 SimpleNamespace(function=function, input_specs=inputs, extraction=extraction, bundle=bundle)):
            return pc.load_prepared_operator_isolated(function, specs, root, fixture=SimpleNamespace(inputs=specs))

    def test_isolated_load_never_executes_live_arguments_on_success_or_late_failure(self):
        from triton.runtime.driver import driver
        import torch

        with tempfile.TemporaryDirectory() as root:
            specs, saved = self.fixture(root, entry=in_place)
            live, disposable = torch.zeros(8), torch.zeros(8)
            production = dict(x=live, scale=256)
            validation = dict(x=disposable, scale=256)
            results = []

            def extract(function, args):
                function(**args)
                results.append(args['x'])
                return saved.extraction if len(results) == 1 else replace(
                    saved.extraction, unmodeled_host_ops=('extra host work',))

            class Registry:
                def convert(self, args):
                    self.objects = [args['x']]
                    return dict(x=specs['x'], scale=args['scale'])

            with patch.object(pc, 'deployment_identity', return_value='compiler-v1'), \
                 patch.object(pc, 'TensorRegistry', Registry), \
                 patch.object(pc, 'JITHostExtractor', return_value=SimpleNamespace(extract=extract)), \
                 patch.object(o, 'validate_metadata'), patch.object(o, 'check_source_guards'), \
                 patch.object(driver, '_active', SimpleNamespace(get_current_device=lambda: 0)), \
                 patch.object(o, 'PreparedOperator', return_value=object()):
                load = pc.load_prepared_operator_isolated
                load(in_place, production, root, fixture=SimpleNamespace(inputs=validation))
                with self.assertRaisesRegex(c.ContractError, 'effects outside'):
                    load(in_place, production, root, fixture=SimpleNamespace(inputs=validation))
                with self.assertRaisesRegex(c.ContractError, 'must not alias'):
                    load(in_place, production, root, fixture=SimpleNamespace(inputs=dict(x=live[:], scale=256)))
                alias = torch.frombuffer(live.numpy(), dtype=live.dtype)
                self.assertNotEqual(alias.untyped_storage()._cdata, live.untyped_storage()._cdata)
                with self.assertRaisesRegex(c.ContractError, 'must not alias'):
                    load(in_place, production, root, fixture=SimpleNamespace(inputs=dict(x=alias, scale=256)))
                with self.assertRaisesRegex(c.ContractError, 'validation input contract'):
                    load(in_place, production, root, fixture=SimpleNamespace(inputs=dict(validation, scale=257)))
                # A safe manifest with incomplete coverage must be rejected even
                # before a legacy reload invokes the ordinary host.
                path = Path(root) / 'prepared.json'
                record = json.loads(path.read_text())
                record.pop('manifest_identity')
                record['artifacts'] = {}
                record['manifest_identity'] = c.identity(record)
                path.write_text(json.dumps(record))
                with self.assertRaisesRegex(c.ContractError, 'does not cover'):
                    load(in_place, production, root, fixture=SimpleNamespace(inputs=validation))
            self.assertEqual(len(results), 2)
            self.assertTrue(all(value is disposable for value in results))
            self.assertTrue(torch.equal(live, torch.zeros_like(live)))
            self.assertTrue(torch.equal(disposable, torch.full_like(disposable, 512)))

    def test_round_trip_uses_verified_official_specialization_without_reselecting(self):
        with tempfile.TemporaryDirectory() as root:
            specs, original = self.fixture(root)
            with patch.object(f, 'export_jit_specialization', side_effect=AssertionError('must not compile')), \
                 patch.object(s.OperatorSearch, 'prepare', side_effect=AssertionError('must not search')):
                loaded = self.load(specs, root)
            self.assertEqual(loaded.extraction.graph, original.extraction.graph)
            self.assertEqual(loaded.bundle.choice, original.bundle.choice)
            self.assertEqual(loaded.bundle.artifacts['call0'].id, original.bundle.artifacts['call0'].id)
            self.assertTrue(loaded.extraction.guards)

    def test_input_contract_and_compiler_change_fail_before_replay(self):
        with tempfile.TemporaryDirectory() as root:
            specs, _ = self.fixture(root)
            with self.assertRaisesRegex(c.ContractError, 'input contract'):
                self.load(dict(specs, scale=512), root)
            with self.assertRaisesRegex(c.ContractError, 'compiler/implementation'):
                self.load(specs, root, compiler='compiler-v2')

    def test_round_trip_seals_every_occurrence_but_only_one_shared_ttir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            specs, original = self.fixture(root, shared=True)
            files = json.loads((root / 'prepared.json').read_text())['files']
            self.assertIn('frontend/call0/frontend.json', files)
            self.assertIn('frontend/call1/frontend.json', files)
            self.assertEqual([name for name in files if name.endswith('/kernel.ttir')], ['frontend/call0/kernel.ttir'])
            loaded = self.load(specs, root, function=repeated_region)
            self.assertEqual(loaded.extraction.graph, original.extraction.graph)
            self.assertEqual(loaded.extraction.sources['call0'], loaded.extraction.sources['call1'])
            (root / 'frontend/call1/frontend.json').write_text('{}')
            with self.assertRaisesRegex(c.ContractError, 'content changed'):
                self.load(specs, root, function=repeated_region)

    def test_called_device_dependency_change_invalidates_cached_export(self):
        with tempfile.TemporaryDirectory() as root:
            specs, _ = self.fixture(root)
            with patch.object(kernel, 'cache_key', 'changed-helper-implementation'):
                with self.assertRaisesRegex(c.ContractError, 'source/dependencies'):
                    self.load(specs, root)

    def test_artifact_and_binary_tampering_are_not_recompiled_or_accepted(self):
        for filename in ('kernel.llir', 'kernel.hsaco', 'compiler-metadata.json'):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as root:
                specs, prepared = self.fixture(root)
                (prepared.bundle.artifacts['call0'].directory / filename).write_text('changed')
                with self.assertRaisesRegex(c.ContractError, 'content changed'):
                    self.load(specs, root)

    def test_policy_is_mandatory_even_when_manifest_hash_is_valid(self):
        for policy in (None, 'layout-static.v12', 'layout-static.v13'):
            with self.subTest(policy=policy), tempfile.TemporaryDirectory() as root:
                specs, _ = self.fixture(root)
                path = Path(root) / 'prepared.json'
                record = json.loads(path.read_text())
                self.assertEqual(record.pop('policy'), 'layout-static.v13.1')
                if policy is not None:
                    record['policy'] = policy
                record.pop('manifest_identity')
                record['manifest_identity'] = c.identity(record)
                path.write_text(json.dumps(record))
                with self.assertRaisesRegex(c.ContractError, 'manifest'):
                    self.load(specs, root)

    def test_bundle_manifest_is_immutable(self):
        with tempfile.TemporaryDirectory() as root:
            _, prepared = self.fixture(root)
            with self.assertRaisesRegex(c.ContractError, 'immutable'):
                pc.save_prepared_operator(prepared)

    def test_manifest_edit_and_path_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            specs, _ = self.fixture(root)
            path = Path(root) / 'prepared.json'; record = json.loads(path.read_text())
            record['graph_id'] = 'another-graph'; path.write_text(json.dumps(record))
            with self.assertRaisesRegex(c.ContractError, 'manifest'):
                self.load(specs, root)
            for relative in ('/etc/passwd', '../outside'):
                with self.assertRaisesRegex(c.ContractError, 'Unsafe'):
                    pc._inside(Path(root), relative)

    def test_dependency_key_fingerprints_grid_and_launch_options(self):
        values = {'x': fixtures.HostTests().tensor(), 'y': fixtures.HostTests().tensor(), 'N': 256}
        original = f.invocation_identity(kernel, values, (1,), {'num_warps': 4})
        self.assertNotEqual(original, f.invocation_identity(kernel, values, (2,), {'num_warps': 4}))
        self.assertNotEqual(original, f.invocation_identity(kernel, values, (1,), {'num_warps': 8}))

    def test_official_specialization_is_part_of_invocation_identity(self):
        values = {'x': fixtures.HostTests().tensor(), 'y': fixtures.HostTests().tensor(), 'N': 256}
        small = f.invocation_identity(kernel, values, (1,), {}, jit_identity={'compile_hash': 'range32'})
        large = f.invocation_identity(kernel, values, (1,), {}, jit_identity={'compile_hash': 'range64'})
        self.assertNotEqual(small, large)

    def test_old_metadata_only_manifest_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            specs, _ = self.fixture(root)
            path = Path(root) / 'prepared.json'
            record = json.loads(path.read_text())
            record.pop('manifest_identity')
            record['schema'] = 'hcu-prepared-operator.v1'
            record['manifest_identity'] = c.identity(record)
            path.write_text(json.dumps(record))
            with self.assertRaisesRegex(c.ContractError, 'Invalid prepared'):
                self.load(specs, root)


if __name__ == '__main__': unittest.main()

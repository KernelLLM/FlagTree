import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
f = importlib.import_module(PACKAGE_NAME + '.frontend')


class FrontendBindingTests(unittest.TestCase):
    def test_source_cache_includes_official_specialization_even_if_ttir_is_unchanged(self):
        import json
        from pathlib import Path
        import tempfile
        sources = importlib.import_module(PACKAGE_NAME + '.sources')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel.ttir'; path.write_text('unchanged optimized TTIR')
            record = {'schema': 'hcu-frontend-export.v2',
                      'call': {'specialization': f.file_sha256(path)},
                      'jit_identity': {'compile_hash': 'first-official-specialization'}}
            metadata = path.parent / 'frontend.json'
            metadata.write_text(json.dumps(record))
            source = sources.KernelSource(path, {})
            first = source.id
            record['jit_identity']['compile_hash'] = 'different-official-specialization'
            metadata.write_text(json.dumps(record))
            self.assertNotEqual(first, source.id)
            path.write_text('changed IR')
            with self.assertRaises(c.ContractError):
                _ = source.id

    def test_constexpr_nonfinite_bits_have_exact_identity_without_relaxing_public_scalars(self):
        import inspect
        import struct
        from types import SimpleNamespace
        kernel = SimpleNamespace(signature=inspect.signature(lambda PAD_VALUE: None), cache_key='dependency-key')
        key = lambda value: f.invocation_identity(kernel, {'PAD_VALUE': value}, (1,), {})
        first = struct.unpack('!d', bytes.fromhex('7ff8000000000001'))[0]
        second = struct.unpack('!d', bytes.fromhex('7ff8000000000002'))[0]
        self.assertNotEqual(key(float('inf')), key(float('-inf')))
        self.assertNotEqual(key(first), key(second))
        self.assertEqual(key(first), key(first))
        with self.assertRaises(c.ContractError):
            c.ControlBinding('padding', float('-inf'), c.ControlOrigin.HOST_SCALAR, 'entry.padding')

    def test_actual_abi_excludes_specialized_constants(self):
        tensor = c.TensorSpec('x', (128,), 'bf16', (1,), 'x-storage')
        scalar = c.ControlBinding('eps', 1e-5, c.ControlOrigin.HOST_SCALAR, 'entry.eps')
        abi = [{'index': 0, 'type': '!tt.ptr<bf16>', 'source_names': ['x_ptr']},
               {'index': 1, 'type': 'f32', 'source_names': ['eps']}]
        bindings, controls, tensors = f.bind_frontend_abi(abi,
            {'x_ptr': tensor, 'eps': scalar, 'stride': 1, 'BLOCK': 128}, callsite='site0')
        self.assertEqual([binding.index for binding in bindings], [0, 1])
        self.assertEqual(tensors, (tensor,))
        self.assertEqual(controls, (scalar,))

    def test_descriptor_fields_use_real_codec_order_not_operator_names(self):
        base = c.TensorSpec('base', (32, 64), 'bf16', (64, 1), 's0')
        descriptor = f.DescriptorSpec(base, (32, 64), (64, 1), (16, 32))
        fields = [base, 32, 64, 64, 1, False, 32, 64, 64, 1]
        abi = [{'index': i, 'type': '!tt.ptr<bf16>' if i == 0 else 'i64',
                'source_names': ['arbitrary_descriptor_name']} for i in range(10)]
        bindings, controls, tensors = f.bind_frontend_abi(abi,
            {'arbitrary_descriptor_name': descriptor}, callsite='call',
            descriptor_expansions={'arbitrary_descriptor_name': fields})
        self.assertEqual(len(bindings), 10)
        self.assertEqual([control.value for control in controls], fields[1:])
        self.assertTrue(all(control.origin is c.ControlOrigin.DERIVED_METADATA for control in controls))
        self.assertEqual(tensors, (base,))
        with self.assertRaises(c.UnsupportedScope):
            f.bind_frontend_abi(abi, {'arbitrary_descriptor_name': descriptor}, callsite='call')

    def test_scalar_cannot_be_smuggled_into_a_pointer(self):
        with self.assertRaises(c.ContractError):
            f.bind_frontend_abi([{'index': 0, 'type': '!tt.ptr<f32>', 'source_names': ['arg']}],
                               {'arg': 123}, callsite='call')
        with self.assertRaises(c.UnsupportedScope):
            f.bind_frontend_abi([{'index': 0, 'type': 'i32', 'source_names': ['unknown']}],
                               {}, callsite='call')

    def test_alignment_is_part_of_metadata_identity(self):
        from dataclasses import replace
        tensor = c.TensorSpec('a', (4,), 'f32', (1,), 's0')
        self.assertNotEqual(c.identity(tensor), c.identity(replace(tensor, alignment=1)))
        with self.assertRaises(c.ContractError): replace(tensor, alignment=3)


if __name__ == '__main__': unittest.main()

import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
r = importlib.import_module(PACKAGE_NAME + '.runtime')


class RuntimeBindingTests(unittest.TestCase):
    def test_binding_is_by_exported_argument_origin_not_dictionary_order(self):
        abi = [{'index': 0, 'source_names': ['out']}, {'index': 1, 'source_names': ['N']}]
        self.assertEqual(r.bind_exported_arguments(abi, {'N': 128, 'out': 'buffer'}), ('buffer', 128))

    def test_structured_descriptor_requires_real_codec(self):
        abi = [{'index': i, 'source_names': ['descriptor']} for i in range(3)]
        with self.assertRaises(c.ContractError): r.bind_exported_arguments(abi, {'descriptor': ('base', 2, 1)})
        actual = r.bind_exported_arguments(abi, {'descriptor': ('base', 2, 1)}, expansions={'descriptor': tuple})
        self.assertEqual(actual, ('base', 2, 1))

    def test_missing_or_ambiguous_binding_rejected(self):
        abi = [{'index': 0, 'source_names': ['a', 'b']}]
        with self.assertRaises(c.ContractError): r.bind_exported_arguments(abi, {'a': 1, 'b': 2})
        with self.assertRaises(c.ContractError): r.bind_exported_arguments(abi, {})


if __name__ == '__main__': unittest.main()

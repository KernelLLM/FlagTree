import unittest

from triton.backends.hcu.layout_control_pairing import SCHEMA, _effect, _local_lineage, _normal_logical_text, _region_certificate, compare_observations


class ControlProofTest(unittest.TestCase):
    def test_erases_only_physical_ranked_type_fields(self):
        source = ('#x = #ttg.blocked<{sizePerThread = [1, 2]}>\n'
                  '#s = #ttg.swizzled_shared<{vec = 1}>\n'
                  '#mma = #ttg.amd_mfma<{instrShape = [16, 16, 16]}>\n'
                  'module {\n'
                  '  %0 = tt.load %p, %mask, %other : tensor<4x!tt.ptr<bf16>, #x>\n'
                  '  %1 = ttg.local_alloc %0 : (tensor<4xbf16, #x>) -> !ttg.memdesc<4xbf16, #s, #ttg.shared_memory>\n'
                  '  %2 = ttg.local_load %1 : !ttg.memdesc<4xbf16, #s, #ttg.shared_memory> -> tensor<4xbf16, #ttg.dot_op<{parent = #mma}>>\n}')
        different = source.replace("[1, 2]", "[2, 1]").replace("vec = 1", "vec = 4")
        fingerprint = _normal_logical_text(source, shared_views=False)
        self.assertEqual(fingerprint, _normal_logical_text(different, shared_views=False))
        self.assertNotEqual(_normal_logical_text(source, shared_views=True),
                            _normal_logical_text(different, shared_views=True))
        self.assertNotEqual(fingerprint, _normal_logical_text(source.replace("%mask", "%other_mask"), shared_views=False))
        self.assertNotEqual(fingerprint, _normal_logical_text(source.replace("[16, 16, 16]", "[16, 16, 8]"), shared_views=False))
        self.assertNotEqual(fingerprint, _normal_logical_text(source.replace("4xbf16", "8xbf16"), shared_views=False))

    def test_rejects_layout_alias_outside_a_proved_type_field(self):
        snippet = '#x = #ttg.blocked<{sizePerThread = [1]}>\nmodule attributes {layout = #x} {}'
        with self.assertRaisesRegex(ValueError, "alias-outside"):
            _normal_logical_text(snippet, shared_views=False)

    def test_unknown_loop_and_mutually_exclusive_arms(self):
        def node(i, name, regions=0):
            return dict(id=i, operation=name, region_count=regions, inputs=[], outputs=[], memory_effect="none")
        def block(i, parent, index, operations):
            return dict(id=i, parent_operation=parent, region_index=index, operations=operations)
        graph = dict(nodes=[node(0, "builtin.module", 1), node(1, "tt.func", 1), node(2, "scf.for", 1),
                            node(3, "scf.if", 2), node(4, "scf.yield"), node(5, "scf.yield"),
                            node(6, "scf.yield"), node(7, "tt.return")],
                     blocks=[block(0, 0, 0, [1]), block(1, 1, 0, [2, 7]), block(2, 2, 0, [3, 6]),
                             block(3, 3, 0, [4]), block(4, 3, 1, [5])])
        controls = [dict(kind="scf.for", region="f/0.0"),
                    dict(kind="scf.if", region="f/0.0/scf.for.0/0.0")]
        root, regions, ops, _ = _region_certificate(graph, controls, "f")
        loop, = root["children"]
        branch, = loop["children"][0]["children"]
        self.assertIsNone(loop["trip_count"])
        self.assertIsNone(branch["taken_arm"])
        self.assertEqual([arm["region_id"][-3:] for arm in branch["children"]], ["0.0", "1.0"])
        self.assertEqual(len(regions), 4)
        self.assertEqual(len(ops), 6)

    def test_unmatched_normal_ssa_and_frozen_program(self):
        record = dict(schema=SCHEMA, origin="one", context_sha256="launch", logical_sha256="logical",
                      region_tree={}, region_tree_sha256="tree", priced_region_ids=[], operations=[],
                      memory_effects=[], normal_sha256="arm",
                      direct_dot_operand_paths=[])
        self.assertTrue(compare_observations(record, record)["proved"])
        self.assertFalse(compare_observations(record, record | {"origin": "two"})["proved"])
        self.assertFalse(compare_observations(record, record | {"logical_sha256": "branch"})["proved"])
        self.assertFalse(compare_observations(record, record | {"operations": ["unrolled"]})["proved"])

    def test_explicit_async_and_opaque_memory_fail_closed(self):
        for name, inputs in (("ttg.local_load", [0, 1]), ("tt.atomic_rmw", []), ("tt.load", []),
                             ("tt.reduce", []), ("scf.while", [])):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _effect(dict(operation=name, inputs=inputs, memory_effect="opaque"))

    def test_cfg_keeps_arms_separate_and_rejects_reconvergence(self):
        names = ["builtin.module", "tt.func", "cf.cond_br", "tt.return", "tt.return"]
        nodes = [dict(id=i, operation=name, region_count=int(i < 2), inputs=[], outputs=[], memory_effect="none")
                 for i, name in enumerate(names)]
        graph = dict(nodes=nodes, blocks=[dict(id=i, parent_operation=int(i > 0), region_index=0,
                                                   operations=[i + 1]) for i in range(4)])
        jump = dict(region="f/0.0", kind="cf.cond_br", successors=[1, 2], exact_condition=False)
        tree, ids, _, _ = _region_certificate(graph, [], "f", [jump])
        branch, = tree["children"]
        self.assertEqual(branch["taken_arm"], 1)
        self.assertEqual(ids, ["f/0.0", "f/0.1", "f/0.2"])
        with self.assertRaisesRegex(ValueError, "reconvergence"):
            _region_certificate(graph, [], "f", [jump | {"successors": [1, 1]}])
        with self.assertRaisesRegex(ValueError, "non-forward"):
            _region_certificate(graph, [], "f", [jump | {"successors": [0, 2]}])

    def test_only_direct_initialized_storage_can_change_shared_layout(self):
        def op(i, name, inputs, outputs, effect="none"):
            return dict(operation=i, name=name, inputs=inputs, outputs=outputs, effect=effect, region_id="f/0.0")
        rows = [op(1, "tt.load", [9], [10], "global-read"), op(2, "ttg.local_alloc", [10], [11]),
                op(3, "ttg.local_load", [11], [12]), op(4, "tt.dot", [12, 13, 14], [15])]
        alias, paths = _local_lineage(rows)
        self.assertFalse(alias)
        self.assertEqual([(p["global_read"], p["local_alloc"], p["local_load"], p["dot"]) for p in paths],
                         [(1, 2, 3, 4)])
        alias, paths = _local_lineage(rows + [op(5, "ttg.local_store", [10, 11], [])])
        self.assertTrue(alias)
        self.assertFalse(paths)


if __name__ == "__main__":
    unittest.main()

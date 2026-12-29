import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from triton.backends.hcu.layout_opt.analysis.active_path import observe_control_plan, replay
from triton.backends.hcu.layout_opt.analysis.source_visits import (
    _Scope, _digest, _hash, _tree, observe_source_visits,
)
from triton.backends.hcu.layout_opt.models.control.active_path_cost import (
    make_active_path_proof,
    verify_active_path_proof,
)
from triton.backends.hcu.layout_opt.models.control.shared_loop_cost import compare_same_control


def _source(*, loaded_tensor_shape=(6,), grid=(1, 1, 1), contradict_parent=False):
    def node(oid, kind, inputs=(), output=None, *, effect="none", **attrs):
        return dict(id=oid, operation=kind, inputs=list(inputs),
                    outputs=[] if output is None else [output], memory_effect=effect,
                    region_count=int(kind in {"tt.func", "scf.for", "scf.if"}), integer_attributes=attrs)

    graph = dict(
        nodes=[
            node(0, "tt.func"),
            node(1, "arith.constant", output=2, value=0),
            node(2, "arith.constant", output=3, value=1),
            node(3, "arith.constant", output=4, value=3),
            node(4, "tt.load", [0], 5, effect="read"),
            node(5, "arith.minsi", [4, 5], 6),
            node(6, "arith.cmpi", [2, 6], 7, predicate=5),
            node(7, "cf.cond_br", [7]),
            node(8, "tt.return"),
            node(9, "scf.for", [2, 4, 3]),
            node(10, "arith.muli", [8, 4], 9),
            node(11, "arith.cmpi", [2, 6] if contradict_parent else [9, 6], 10,
                 predicate=5 if contradict_parent else 2),
            node(12, "scf.if", [10]),
            node(13, "scf.yield"),
            node(14, "scf.yield"),
            node(15, "tt.return"),
        ],
        values=[dict(id=i, type="!tt.ptr<i32>" if i == 0 else "i1" if i in (7, 10) else "i32")
                for i in range(11)],
        blocks=[
            dict(id=0, parent_operation=0, region_index=0, arguments=[0], operations=list(range(1, 8))),
            dict(id=1, parent_operation=0, region_index=0, arguments=[], operations=[8]),
            dict(id=2, parent_operation=0, region_index=0, arguments=[], operations=[9, 15]),
            dict(id=3, parent_operation=9, region_index=0, arguments=[8], operations=[10, 11, 12, 14]),
            dict(id=4, parent_operation=12, region_index=0, arguments=[], operations=[13]),
        ],
    )
    controls = dict(
        cfg=[dict(region="kernel/0.0", kind="cf.cond_br", successors=[1, 2])],
        structured_control=[dict(region="kernel/0.2", kind="scf.for", exact_trips=3),
                            dict(region="kernel/0.2/scf.for.0/0.0", kind="scf.if")],
    )
    context = json.dumps(dict(grid=grid, arguments=[dict(index=0, kind="pointer", tensor=dict(
        element_bytes=4, shape=loaded_tensor_shape, strides=[1]))]))
    scope = _Scope(graph, controls, "kernel")
    outline = scope.tree()
    tree = _tree(outline, "source", root=True)
    source, ctx = _digest("source"), _digest(context)
    plan = observe_control_plan(scope, outline, context)
    return dict(source_sha256=source, context_sha256=ctx, source_tree=tree, active_path_plan=plan)


class ActivePathWitnessTest(unittest.TestCase):
    def _quote(self, source, positive, *, negative=None):
        tree = source["source_tree"]
        control = _hash([source["source_sha256"], source["context_sha256"], tree])
        priced = []

        def collect(node):
            if node["kind"] in {"root", "sequence"}:
                priced.append(node["region_id"])
            for child in node["children"]:
                collect(child)

        collect(tree)
        prices = {token: (0., 0.) for token in priced}
        prices[positive] = (2.5, 4.)
        if negative:
            prices[negative] = (-1., -1.)
        scenarios = {"test": prices, "stress": {token: (lo * 2, hi * 2) for token, (lo, hi) in prices.items()}}
        certificate = dict(proved=True, control_sha256=control, region_tree=tree,
                           priced_region_ids=priced, operations=[])
        result = compare_same_control(certificate, scenarios, require_unknown=False)
        binding = dict(reference=_digest("a"), candidate=_digest("b"), program=_digest("p"),
                       control=control, context=source["context_sha256"], scenarios=sorted(scenarios))
        proof = make_active_path_proof(source, certificate, result, scenarios, binding)
        if proof:
            binding["active_path_basis_sha256"] = proof["basis_sha256"]
        return proof, binding, scenarios

    def test_one_input_drives_the_exit_and_loop_guard_together(self):
        positive = "source/entry/0/1/0/0/0/0"
        source = _source()
        proof, binding, scenarios = self._quote(source, positive)
        self.assertEqual(replay(source["active_path_plan"], source["source_tree"], 0)["visits"],
                         {"source/entry": 1, "source/entry/0/0": 1})
        self.assertEqual(proof["condition"]["visits"][positive], 1)
        self.assertEqual(proof["scenarios"], {"test": 2.5, "stress": 5.})
        self.assertTrue(verify_active_path_proof(proof, binding, scenarios))
        serialized = json.loads(json.dumps(proof))
        self.assertTrue(verify_active_path_proof(serialized, binding, json.loads(json.dumps(scenarios))))
        serialized["condition"]["visits"][positive] = 3
        self.assertFalse(verify_active_path_proof(serialized, binding, scenarios))
        scenarios["test"][positive] = (3., 4.)
        self.assertFalse(verify_active_path_proof(proof, binding, scenarios))

    def test_pressure_scenario_regression_remains_a_veto(self):
        quote = self._quote(_source(), "source/entry/0/1/0/0/0/0", negative="source/entry/0/0")
        self.assertIsNone(quote[0])

    def test_witness_cannot_assign_a_missing_memory_element(self):
        proof, _, _ = self._quote(_source(loaded_tensor_shape=(0,)), "source/entry/0/1/0/0/0/0")
        self.assertIsNone(proof)

    def test_positive_tree_witness_does_not_make_a_contradictory_path_reachable(self):
        proof, _, _ = self._quote(_source(contradict_parent=True), "source/entry/0/1/0/0/0/0")
        self.assertIsNone(proof)

    def test_replay_covers_every_cta_in_a_small_read_only_launch(self):
        proof, _, _ = self._quote(_source(grid=(2, 1, 1)), "source/entry/0/1/0/0/0/0")
        self.assertEqual(proof["scenarios"], {"test": 5., "stress": 10.})

    def test_native_source_control_uses_the_loaded_word_and_induction(self):
        try:
            from triton._C.libtriton import hcu, ir
        except ImportError:
            self.skipTest("HCU libtriton is unavailable")
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend

        context = ir.context()
        ir.load_dialects(context)
        HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
        launch = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                                 grid=[1, 1, 1], launch_arity=3, arguments=[
                                     dict(index=0, path=[0], kind="pointer",
                                          tensor=dict(element_bytes=4, shape=[1], strides=[1]))]),
                            sort_keys=True, separators=(",", ":"))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.ttir"
            path.write_text("""
module {
  tt.func public @kernel(%data: !tt.ptr<i32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %three = arith.constant 3 : i32
    %pid = tt.get_program_id x : i32
    %outside = arith.cmpi sge, %pid, %one : i32
    cf.cond_br %outside, ^exit, ^read
  ^exit:
    tt.return
  ^read:
    %loaded = tt.load %data : !tt.ptr<i32>
    %end = arith.minsi %loaded, %three : i32
    %skip = arith.cmpi sle, %end, %zero : i32
    cf.cond_br %skip, ^exit, ^loop
  ^loop:
    scf.for %i = %zero to %three step %one : i32 {
      %offset = arith.muli %i, %three : i32
      %active = arith.cmpi slt, %offset, %end : i32
      scf.if %active {
        tt.store %data, %offset : !tt.ptr<i32>
      }
    }
    tt.return
  }
}
""", encoding="utf-8")
            source = ir.parse_mlir_module(str(path), context)
            source.context = context
        contract = observe_source_visits(source, hcu, launch,
                                         source_sha256=_digest(source.str_nodebug()), observe_active_path=True)
        token = "source/entry/0/1/0/1/0/0/0/0"
        proof, _, _ = self._quote(contract, token)
        self.assertEqual(proof["condition"]["initial_reads"], [[0, 0, 32, 1]])
        self.assertEqual(proof["condition"]["visits"][token], 1)


if __name__ == "__main__":
    unittest.main()

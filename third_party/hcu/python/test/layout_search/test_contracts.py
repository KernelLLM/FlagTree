import importlib
import unittest
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')


class ContractTests(unittest.TestCase):
    def graph(self, *, control=None, second_specialization='k'):
        tensor = c.TensorSpec('a', (16, 64), 'bf16', (64, 1), 'storage0')
        calls = (c.KernelCall('first', 'k', ('a',), (1, 1, 1), 'expr0'),
                 c.KernelCall('second', second_specialization, ('a',), (2, 1, 1), 'expr1'))
        fixed = c.FixedEffect('zero', 'zero', (), ('a',), 'source-zero')
        return c.OperatorGraph('closure', calls, (fixed,), ('zero', 'first', 'second'),
                               (tensor,), () if control is None else (control,))

    def variant(self, specialization='k', waves=4):
        return c.KernelPlan(specialization, 'catalog', c.Topology(waves),
                            (c.PortChoice('store', ('#b', '#b', '#b'), ()),), ('store',))

    def test_identity_preserves_types(self):
        self.assertNotEqual(c.identity(True), c.identity(1))
        self.assertNotEqual(c.identity((1, 2)), c.identity([1, 2]))
        self.assertNotEqual(c.identity(1), c.identity(1.0))
        self.assertEqual(c.identity({'b': 2, 'a': 1}), c.identity({'a': 1, 'b': 2}))

    def test_nonfinite_and_tensor_payloads_rejected(self):
        with self.assertRaises(c.ContractError): c.identity(float('nan'))
        with self.assertRaises(c.ContractError): c.identity(object())
        with self.assertRaises(c.ContractError): c.identity({1: 'a'})

    def test_target_and_wave_capability(self):
        for kwargs in ({'arch': 'gfx938'}, {'wave_size': 32}, {'wave_size': True}):
            with self.assertRaises(c.UnsupportedScope): c.Target(**kwargs)
        for waves in (0, 3, 32, True):
            with self.assertRaises(c.ContractError): c.Topology(waves)
        with self.assertRaises(c.UnsupportedScope): c.Topology(4, num_ctas=2)

    def test_tensor_shape_and_alias_identity(self):
        t = c.TensorSpec('a', (2, 4), 'f32', (4, 1), 's')
        other = c.TensorSpec('a', (2, 4), 'f32', (4, 1), 'other')
        self.assertNotEqual(c.identity(t), c.identity(other))
        with self.assertRaises(c.ContractError): c.TensorSpec('a', (True,), 'f32', (1,), 's')
        with self.assertRaises(c.ContractError): c.TensorSpec('a', (4,), 'f32', (4, 1), 's')

    def test_repeated_callee_is_two_occurrences(self):
        graph = self.graph()
        self.assertEqual(len(graph.calls), 2)
        self.assertEqual(graph.calls[0].specialization, graph.calls[1].specialization)
        plan = self.variant(); variants = {plan.id: plan}
        full = c.OperatorPlan(graph.id, (('first', plan.id), ('second', plan.id)))
        full.validate(graph, variants)
        with self.assertRaises(c.ContractError):
            c.OperatorPlan(graph.id, (('first', plan.id),)).validate(graph, variants)

    def test_fixed_steps_are_not_dropped(self):
        graph = self.graph()
        with self.assertRaises(c.ContractError):
            c.OperatorGraph(graph.entry_identity, graph.calls, graph.fixed_effects,
                            ('first', 'second'), graph.tensors)

    def test_same_shape_different_control_not_same_profile(self):
        a = self.graph(control=c.ControlBinding('max_ctx', 128, c.ControlOrigin.COMMON_PREFIX, 'ctx-max'))
        b = self.graph(control=c.ControlBinding('max_ctx', 4096, c.ControlOrigin.COMMON_PREFIX, 'ctx-max'))
        self.assertNotEqual(a.id, b.id)
        self.assertTrue(a.requires_common_prefix)
        self.assertFalse(self.graph().requires_common_prefix)

    def test_scalar_reduce_has_input_only_choice(self):
        choice = c.PortChoice('sum', ('#b',), (None,))
        plan = c.KernelPlan('k', 'cat', c.Topology(1), (choice,), ('sum',))
        self.assertTrue(plan.id)

    def test_complete_kernel_assignment_required(self):
        with self.assertRaises(c.ContractError):
            c.KernelPlan('k', 'cat', c.Topology(4), (), ('load', 'store'))

    def test_callsite_can_choose_distinct_wave_variants(self):
        graph = self.graph(); p = self.variant(waves=1); q = self.variant(waves=8)
        plan = c.OperatorPlan(graph.id, (('first', p.id), ('second', q.id)))
        plan.validate(graph, {p.id: p, q.id: q})
        reordered = c.OperatorPlan(graph.id, (('second', q.id), ('first', p.id)))
        self.assertEqual(plan.id, reordered.id)

    def test_wrong_specialization_or_graph_rejected(self):
        graph = self.graph(second_specialization='other'); p = self.variant()
        plan = c.OperatorPlan(graph.id, (('first', p.id), ('second', p.id)))
        with self.assertRaises(c.ContractError): plan.validate(graph, {p.id: p})
        with self.assertRaises(c.ContractError):
            c.OperatorPlan('foreign', (('first', p.id), ('second', p.id))).validate(self.graph(), {p.id: p})


if __name__ == '__main__':
    unittest.main()

import copy
import importlib
import json
from types import SimpleNamespace
import unittest
from _support import PACKAGE_NAME, load_package
from test_propagation import catalog, infer_mock
load_package()
d = importlib.import_module(PACKAGE_NAME + '.diagnostics.domains')
s = importlib.import_module(PACKAGE_NAME + '.serde')
c = importlib.import_module(PACKAGE_NAME + '.contracts')


class DomainTests(unittest.TestCase):
    def compiler(self, verify=True):
        source = catalog()
        source['operations'][0]['semantic_roles'] = {'load-value': [{'side': 'result', 'index': 0}]}
        source['operations'][2]['semantic_roles'] = {'store-value': [{'side': 'operand', 'index': 1}]}
        source['operations'][3]['semantic_roles'] = {'reduce-input': [{'side': 'operand', 'index': 0}]}
        class Module:
            def verify(self): return verify
        return SimpleNamespace(catalog=source, source_identity='source', compilation_identity='compiler-A',
            options=SimpleNamespace(num_warps=4), infer=infer_mock(source), planning=object(), context=object(),
            hcu=SimpleNamespace(layout=SimpleNamespace(materialize=lambda *args: Module())))

    def test_domains_complete_and_budgeted(self):
        compiler = self.compiler()
        before = copy.deepcopy(compiler.catalog)
        domain = d.build_kernel_domain(compiler, max_plans=2)
        self.assertEqual(len(domain.native_specifications), 2)
        self.assertTrue(domain.candidate_budget_truncated)
        self.assertGreater(domain.closure_requests, 0)
        self.assertEqual(compiler.catalog, before)
        self.assertTrue(all(x.plan.id in domain.native_specifications for x in domain.choices))
        self.assertEqual(domain.choices[0].plan.id, domain.baseline_id)
        self.assertTrue(all(len(x.plan.choices) == 4 for x in domain.choices))

    def test_native_failures_are_diagnosed(self):
        domain = d.build_kernel_domain(self.compiler(verify=False), max_plans=8)
        self.assertEqual(len(domain.native_specifications), 1)
        self.assertTrue(domain.rejected_roots)
        self.assertIn('verification', domain.rejected_roots[0]['reason'])

    def test_family_round_robin_reaches_different_sites(self):
        compiler = self.compiler()
        memo = d.InferenceMemo(compiler.infer)
        closure = d.close_layout_candidates(compiler.catalog, memo)
        roots = list(d.root_requests(compiler.catalog, closure))
        self.assertEqual({root[0] for root, _ in roots[:3]}, {'op0', 'op2', 'op3'})
        self.assertEqual({family for _, family in roots[:3]}, {'natural-anchor'})
        for value in (0, True, 1.5):
            with self.assertRaises(c.ContractError): d.build_kernel_domain(compiler, max_plans=value)

    def test_compiler_options_and_block_arguments_participate_in_identity(self):
        from dataclasses import asdict, replace
        plan = d.build_kernel_domain(self.compiler(), max_plans=1).choices[0].plan
        self.assertNotEqual(plan.id, replace(plan, compilation_identity='compiler-B').id)
        self.assertNotEqual(plan.id, replace(plan, block_argument_encodings=(('iterarg', '#new'),)).id)
        self.assertEqual(plan, s.kernel_plan_from_dict(json.loads(json.dumps(asdict(plan)))))
        for value in ((('bad',),), (('arg', None),), (['arg', '#new'],)):
            with self.assertRaises(c.ContractError): replace(plan, block_argument_encodings=value)


    def test_site_and_policy_diagonal_visits_every_pair_without_starvation(self):
        tasks = [(('load', 'result', 0, '#a'), (), 'family'),
                 (('load', 'result', 0, '#b'), (), 'family'),
                 (('store', 'operand', 0, '#a'), (), 'family')]
        policies = ((True, True, False), (False, True, True))
        order = list(d.interleave_root_policies(tasks, policies))
        self.assertEqual(len(order), 6)
        self.assertEqual({task[0][0] for task, _ in order[:2]}, {'load', 'store'})
        self.assertEqual(len({(task[0], policy) for task, policy in order}), 6)


    def test_geometry_slots_cover_wide_register_seeds_without_parsing_encodings(self):
        port = {'encoding': '#base', 'shape': [64, 128], 'candidates': [
            {'encoding': '#opaque16', 'encoding_kind': 'blocked', 'physical': {
                'register': [[0,1],[0,2],[0,4],[0,8],[32,0]], 'lane': [[0,16],[0,32],[0,64],[1,0],[2,0],[4,0]]}},
            {'encoding': '#opaque4', 'encoding_kind': 'blocked', 'physical': {
                'register': [[0,1],[0,2],[32,0]], 'lane': [[0,4],[0,8],[0,16],[0,32],[1,0],[2,0]]}}]}
        self.assertIn('register-1x16:lane-1', d.geometry_family(port, '#opaque16', 'seed'))
        self.assertIn('register-1x4:lane-1', d.geometry_family(port, '#opaque4', 'seed'))


if __name__ == '__main__': unittest.main()

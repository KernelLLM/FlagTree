"""Closure continuation and native-certified request reuse preserve domains."""
import copy
import importlib
import json
import unittest
from _support import PACKAGE_NAME, load_package
from test_propagation import catalog, infer_mock

load_package()
p = importlib.import_module(PACKAGE_NAME + '.propagation')


def domains(closure):
    return {key: set(values) for key, values in closure.port_domains.items()}


def relations(closure):
    return {json.dumps(value, sort_keys=True) for value in closure.local_configurations}


class IncrementalClosureTests(unittest.TestCase):
    def test_natural_and_two_feedback_stages_equal_cold_closure(self):
        source = catalog()
        memo = p.InferenceMemo(infer_mock(source))
        graph = p.GraphIndex(source)
        natural = p.close_layout_candidates(source, memo, graph=graph, domain_cap=None,
            include_candidates=False, seed_kinds=('reduction-input', 'coupled-compute'))
        first = p.close_layout_candidates(source, memo, graph=graph, domain_cap=None, initial=natural)
        feedback = [(('op2', 'operand', 1, '#new'), 'coordinate-feedback')]
        final = p.close_layout_candidates(source, memo, graph=graph, domain_cap=None,
            initial=first, additional_requests=feedback)
        cold = p.close_layout_candidates(source, p.InferenceMemo(infer_mock(source)),
            domain_cap=None, additional_requests=feedback)
        self.assertEqual(domains(final), domains(cold))
        self.assertEqual(relations(final), relations(cold))
        self.assertEqual(final.attempted_requests, cold.attempted_requests)
        calls = memo.native_calls
        repeated = p.close_layout_candidates(source, memo, graph=graph, domain_cap=None,
            initial=final, additional_requests=feedback)
        self.assertEqual(domains(repeated), domains(final))
        self.assertEqual(relations(repeated), relations(final))
        self.assertEqual(memo.native_calls, calls)

    def test_cannot_resume_a_truncated_or_foreign_snapshot(self):
        source = catalog()
        memo = p.InferenceMemo(infer_mock(source))
        truncated = p.close_layout_candidates(source, memo, domain_cap=None, request_cap=1)
        self.assertTrue(truncated.truncated)
        with self.assertRaises(p.ContractError):
            p.close_layout_candidates(source, memo, domain_cap=None, initial=truncated)
        complete = p.close_layout_candidates(source, memo, domain_cap=None)
        with self.assertRaises(p.ContractError):
            p.close_layout_candidates(copy.deepcopy(source), memo, domain_cap=None, initial=complete)

    def test_field_links_have_order_independent_transitive_components(self):
        source = catalog()
        source['layout_links'] = [('a', 'b'), ('c', 'd'), ('b', 'c')]
        graph = p.GraphIndex(source)
        self.assertEqual(graph.linked_fields['a'], frozenset(('a', 'b', 'c', 'd')))
        source['layout_links'].reverse()
        other = p.GraphIndex(source)
        self.assertEqual(graph.linked_fields, other.linked_fields)


class NativeRequestCertificateTests(unittest.TestCase):
    def test_reuses_certified_loop_field_but_queries_other_field(self):
        calls = []
        def infer(operation, side, index, encoding):
            calls.append((operation, side, index, encoding))
            field = index - 3 if side == 'operand' else index
            operands = [None, None, None, '#base', '#base']
            results = ['#base', '#base']
            operands[3 + field] = results[field] = encoding
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                'configurations': [{'id': 'loop', 'operands': operands, 'results': results}],
                'equivalent_requests': [
                    ['loop', 'operand', 3 + field, encoding],
                    ['loop', 'result', field, encoding],
                    ['loop', 'iter_arg', field, encoding]]}
        memo = p.InferenceMemo(infer)
        changed = memo.infer('loop', 'operand', 3, '#selected')
        self.assertIs(memo.infer('loop', 'result', 0, '#selected'), changed)
        self.assertEqual(len(calls), 1)
        # The other result is present as a baseline default in the same native
        # response, but is not certified to reproduce that selected field.
        untouched = memo.infer('loop', 'result', 1, '#base')
        self.assertEqual(len(calls), 2)
        self.assertEqual(untouched['configurations'][0]['results'], ['#base', '#base'])
        self.assertEqual(changed['configurations'][0]['results'], ['#selected', '#base'])

    def test_rejects_a_certificate_contradicting_native_failure(self):
        def infer(operation, side, index, encoding):
            if side == 'operand': raise ValueError('Not an equivalent request')
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                'configurations': [{'id': operation, 'operands': [encoding], 'results': [encoding]}],
                'equivalent_requests': [[operation, 'operand', 0, encoding]]}
        memo = p.InferenceMemo(infer)
        self.assertIsNone(memo.infer('op', 'operand', 0, '#new'))
        with self.assertRaises(p.ContractError): memo.infer('op', 'result', 0, '#new')

    def test_no_certificate_does_not_guess_other_port_equivalence(self):
        calls = []
        def infer(*request):
            calls.append(request)
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                'configurations': [{'id': 'op', 'operands': ['#new'], 'results': ['#new']}]}
        memo = p.InferenceMemo(infer)
        memo.infer('op', 'operand', 0, '#new')
        memo.infer('op', 'result', 0, '#new')
        self.assertEqual(len(calls), 2)


if __name__ == '__main__':
    unittest.main()

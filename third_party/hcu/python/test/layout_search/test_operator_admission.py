"""Regression cases for static admission of verified single-call edits."""
from dataclasses import replace
import importlib
import itertools
from types import SimpleNamespace
import unittest

from _support import PACKAGE_NAME, load_package

load_package()
admission = importlib.import_module(PACKAGE_NAME + '.operator_admission')
candidates = importlib.import_module(PACKAGE_NAME + '.candidates')
contracts = importlib.import_module(PACKAGE_NAME + '.contracts')
intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
trials = importlib.import_module(PACKAGE_NAME + '.operator_trials')


def variant(name, waves=4, *, mode='identity', late=False, tag='test', argument='#base'):
    plan = contracts.KernelPlan('kernel', tag, contracts.Topology(waves),
                                (contracts.PortChoice('op0', (), ('#data',)),), ('op0',),
                                block_argument_encodings=(('arg0', argument),))
    return candidates.CandidateVariant(plan, {}, None, {'num_warps': waves}, name,
                                       structural_mode=mode, late_pipeline=late,
                                       native_verification={'final_layout_verified': True})


def deferred(rows, *, original=4, aliases=None, actions=None, snapshots=None):
    return admission.deferred_singletons(rows, original, aliases or {}, actions or {},
                                         lambda: None, shared_snapshots=snapshots)


class OperatorAdmissionTests(unittest.TestCase):
    def test_large_pool_dispatch_preserves_every_mapping_and_baseline(self):
        base = variant('original-pipeline', tag='base')
        variants = {base.plan.id: base}
        calls = (SimpleNamespace(id='c', grid=(1, 1, 1)),)
        baseline = contracts.OperatorPlan('graph', (('c', base.plan.id),))
        composed = {(): baseline}
        for i in range(801):
            v = variant('memory:thread-grain', tag=str(i), waves=4 if i < 800 else 8)
            variants[v.plan.id] = v
            pins = (('c', v.plan.id),)
            composed[pins] = contracts.OperatorPlan('graph', pins)
        edits = {key: candidates.describe(variant) for key, variant in variants.items()}
        ordered = trials.scoring_order(composed, edits)
        self.assertEqual(ordered[0], baseline)
        self.assertEqual(set(ordered), set(composed.values()))
        self.assertIn(composed[pins], ordered[:3])

    def test_repeated_interface_needs_exact_control_and_preserves_other_recipes(self):
        mode = 'shared-linear@op5'
        name = 'matrix:reader-driven-packing'
        a = variant(name, mode=mode, late=True, argument='a')
        b = variant(name, mode=mode, late=True, argument='b')
        controls = [variant(name, late=True, argument=arg, tag='identity') for arg in ('a', 'b')]

        class Snapshot:
            multistage = True
            interfaces = {(id(a.specification), 'op5'): (('reader',), False, (1, 2)),
                          (id(b.specification), 'op5'): (('reader',), False, (2, 5))}

        snapshot = Snapshot()
        snapshots = {(4, mode): snapshot}
        rows = [a, b, *controls]
        expected = {b.plan.id: 'shared:repeated-interface'}
        self.assertEqual(deferred(rows, snapshots=snapshots), expected)
        self.assertEqual(deferred(reversed(rows), snapshots=snapshots), expected)
        self.assertFalse(deferred(rows[:-1], snapshots=snapshots))
        self.assertFalse(deferred(rows, snapshots=snapshots, aliases={b.plan.id: {'natural:natural-anchor'}}))
        snapshot.interfaces[id(b.specification), 'op5'] = (('other',), False, (2, 5))
        self.assertFalse(deferred(rows, snapshots=snapshots))
        snapshot.interfaces[id(b.specification), 'op5'] = (('other',), True, (2, 5))
        self.assertEqual(deferred(rows, snapshots=snapshots), {b.plan.id: 'shared:replicated-matrix'})
        self.assertFalse(deferred(rows[:-1], snapshots=snapshots))
        self.assertFalse(deferred([a, replace(b, native_verification=None), *controls], snapshots=snapshots))

    def test_speculative_shared_trial_requires_the_descriptor_and_verified_late_controls(self):
        mode = 'shared-padded@op5'
        descriptor = variant('planning-baseline:' + mode, mode=mode, late=True)
        a, b = [variant('matrix:reader-driven-packing', mode=mode, late=True, argument=arg)
                for arg in ('a', 'b')]
        originals = [variant('matrix:reader-driven-packing', late=True, argument=arg)
                     for arg in ('a', 'b')]

        class Snapshot:
            space = SimpleNamespace(baseline=descriptor.specification, original_wave=4)
            multistage = False
            interfaces = {(id(a.specification), 'op5'): (('writer',), False, (2, 2)),
                          (id(b.specification), 'op5'): (('writer',), False, (1, 3))}

        def trials(rows, references):
            pending = {v.plan.id: v for v in rows}
            controls = admission.identity_controls(references, 4, {}, lambda: None)
            return list(admission.shared_trials(pending, {}, Snapshot(), controls, lambda: None))

        rows = [a, b, descriptor]
        self.assertEqual(trials(rows, originals),
                         [('shared:repeated-interface', {descriptor.plan.id, b.plan.id}, {a.plan.id})])
        self.assertFalse(trials([a, b], originals))
        self.assertFalse(trials(rows, originals[:1]))
        self.assertFalse(trials(rows, [originals[0], replace(originals[1], native_verification=None)]))

    def test_recipe_name_and_wave_ratio_cannot_veto_a_valid_edit(self):
        for family in ('wave:split-m', 'wave:split-n', 'record:shared-atomic-interface',
                       'propagated:coherent:input:structured:compute-io-direction'):
            with self.subTest(family=family):
                control = variant(family, 16, late=True, tag='late')
                row = variant(family, 16, late=True, mode='shared-linear@op3')
                self.assertFalse(deferred([control, row], original=1))

    def test_dense_cover_keeps_each_port_and_ignores_arrival_order(self):
        rows = []
        actions = {}
        edges = {}
        name = 'handoff:producer-consumer'
        for left, right in itertools.product(range(9), range(9)):
            row = variant(name, tag=f'{left}-{right}')
            pins = ((f'op{left}', 'result', 0, '#x'), (f'op{right + 9}', 'operand', 1, '#x'))
            action = intents.TemplateIntent(intents.VariantKey(intents.TemplateKind.STRUCTURAL, name),
                                            intents.BoundaryContract(pins=pins))
            actions[row.plan.id] = {action}
            edges[row.plan.id] = left, right
            rows.append(row)
        skipped = deferred(rows, actions=actions)
        self.assertEqual(skipped, deferred(reversed(rows), actions=actions))
        self.assertEqual(len(skipped), 72)
        kept = [edge for key, edge in edges.items() if key not in skipped]
        for side in (0, 1):
            self.assertEqual({edge[side] for edge in kept}, set(range(9)))
        graph = SimpleNamespace(catalog={}, port=lambda *port: {'shape': [64]})
        pending = {r.plan.id: r for r in rows}
        (required, optional), = admission.handoff_trials(pending, {}, actions, graph, lambda: None)
        self.assertEqual(optional, set(skipped))
        self.assertEqual(required, set(pending) - optional)
        protected = next(iter(skipped))
        self.assertNotIn(protected, deferred(rows, actions=actions, aliases={protected: {'memory:ordered-lane'}}))
        # 8 x 8 lies exactly on the threshold. Distinct snapshots cannot be pooled.
        boundary = [row for row in rows if max(edges[row.plan.id]) < 8]
        self.assertFalse(deferred(boundary, actions=actions))
        mixed = [replace(row, late_pipeline=True) if row not in boundary else row for row in rows]
        self.assertFalse(deferred(mixed, actions=actions))

    def test_irregular_graph_covers_unmatched_endpoints(self):
        left = [(f'op{i}', 'result', 0) for i in range(4)]
        right = [('op4', 'operand', i) for i in range(3)]
        edges = {(left[i], right[j]) for i, j in ((0, 0), (0, 1), (1, 0), (2, 1), (3, 2))}
        cover = admission._edge_cover(edges, lambda: None)
        self.assertLessEqual(cover, edges)
        self.assertEqual(len(cover), 4)
        self.assertEqual({a for a, _ in cover}, set(left))
        self.assertEqual({b for _, b in cover}, set(right))

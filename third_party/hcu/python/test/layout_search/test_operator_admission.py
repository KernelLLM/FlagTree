"""Regression cases for static admission of verified single-call edits."""
from dataclasses import replace
import importlib
import itertools
import unittest

from _support import PACKAGE_NAME, load_package

load_package()
admission = importlib.import_module(PACKAGE_NAME + '.operator_admission')
candidates = importlib.import_module(PACKAGE_NAME + '.candidates')
contracts = importlib.import_module(PACKAGE_NAME + '.contracts')
intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')


def variant(name, waves=4, *, mode='identity', late=False, tag='test', argument='#base'):
    plan = contracts.KernelPlan('kernel', tag, contracts.Topology(waves),
                                (contracts.PortChoice('op0', (), ('#data',)),), ('op0',),
                                block_argument_encodings=(('arg0', argument),))
    return candidates.CandidateVariant(plan, {}, None, {'num_warps': waves}, name,
                                       structural_mode=mode, late_pipeline=late,
                                       native_verification={'final_layout_verified': True})


def projected(base, mode, descriptors):
    route = dict(mode=mode, descriptors=descriptors)
    views = (('dot-supply', mode), *sorted(descriptors.items()))
    return replace(base, family='dot-supply:' + mode, specification=dict(dot_supply=route),
                   plan=replace(base.plan, view_choices=views))


def deferred(rows, *, original=4, aliases=None, actions=None, dense=True):
    return admission.deferred_singletons(rows, original, aliases or {}, actions or {},
                                         lambda: None, reduce_dense_handoffs=dense)


class OperatorAdmissionTests(unittest.TestCase):
    def test_projected_route_inherits_the_tensor_recipe(self):
        for family, waves, omit in (('wave:split-m', 4, True), ('wave:split-n', 4, False),
                                    ('wave:balanced-mn', 4, True), ('wave:split-n', 8, True)):
            with self.subTest(family=family, waves=waves):
                base = variant(family, waves)
                route = projected(base, 'shared-no-phase@supply0', {'supply0': '#plain'})
                labels = {route.family, family + ':matrix-field:' + route.family}
                aliases = {route.plan.id: labels}
                self.assertEqual(bool(deferred([route], aliases=aliases)), omit)
                labels.add('natural:natural-anchor:' + route.family)
                self.assertFalse(deferred([route], aliases=aliases))

    def test_single_region_control_must_be_unprojected_and_from_the_same_snapshot(self):
        base = variant('matrix:reader-driven-packing', 8, mode='matrix-kpack')
        first = projected(base, 'factory', {'supply0': '#old'})
        second = projected(base, 'shared-no-phase@supply0', {'supply0': '#new', 'supply1': '#old'})
        aliases = {v.plan.id: {v.family, base.family + ':' + v.family} for v in (first, second)}
        self.assertFalse(deferred([first, second], original=1, aliases=aliases))
        self.assertEqual(set(deferred([first, second, base], original=1, aliases=aliases)), set(aliases))
        for other in (replace(base, structural_mode='identity'),
                      replace(base, plan=replace(base.plan, compilation_identity='different')),
                      replace(base, plan=replace(base.plan, catalog_id='different')),
                      replace(base, native_verification=None)):
            self.assertFalse(deferred([first, second, other], original=1, aliases=aliases))
        aliases[first.plan.id].add('planning-baseline:matrix-kpack:' + first.family)
        aliases[second.plan.id].add('natural:natural-anchor')
        self.assertFalse(deferred([first, second, base], original=1, aliases=aliases))

    def test_local_rules_and_aliases(self):
        for family, waves, shared, omit in (
                ('propagated:coherent:root:structured:compute-io-direction', 4, False, True),
                ('post-pipeline:propagated:coherent:root:structured:compute-transport', 4, False, False),
                ('record:shared-atomic-interface', 4, False, False),
                ('record:shared-atomic-interface', 8, False, True),
                ('propagated:root:structured:atomic-region', 8, False, False),
                ('wave:split-m', 16, False, True), ('wave:split-m', 8, False, False),
                ('wave:split-m', 2, True, True), ('wave:split-n', 8, False, True),
                ('wave:split-n', 4, True, False), ('wave:balanced-mn', 16, False, False),
                ('wave:balanced-mn', 4, True, True)):
            with self.subTest(family=family, waves=waves, shared=shared):
                mode = 'shared-linear@op5' if shared else 'identity'
                label = family + ':' + mode if shared else family
                row = variant(label, waves, mode=mode, late=shared)
                self.assertEqual(bool(deferred([row])), omit)
                aliases = {row.plan.id: {label, 'natural:natural-anchor'}}
                self.assertFalse(deferred([row], aliases=aliases))

    def test_distant_lds_needs_a_retained_unique_late_control(self):
        shared = variant('matrix:reader-driven-packing:shared-padded@op4', 1,
                         mode='shared-padded@op4', late=True)
        base = variant('matrix:reader-driven-packing', 1, late=True, tag='late')
        self.assertEqual(deferred([shared, base], original=8), {shared.plan.id:'shared:distant-topology'})
        self.assertFalse(deferred([base, shared], original=4))
        self.assertFalse(deferred([shared], original=8))
        self.assertFalse(deferred([shared, base, replace(base, plan=replace(base.plan, catalog_id='other'))],
                                  original=8))
        for other in (replace(base, late_pipeline=False), replace(base, native_verification=None),
                      variant('matrix:reader-driven-packing', 1, late=True, argument='#different')):
            self.assertFalse(deferred([shared, other], original=8))
        descriptor = replace(shared, family='planning-baseline:shared-padded@op4')
        self.assertFalse(deferred([descriptor, base], original=8))
        upward = [replace(row, plan=replace(row.plan, topology=contracts.Topology(16))) for row in (base, shared)]
        self.assertEqual(set(deferred(upward, original=2)), {upward[1].plan.id})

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
        self.assertFalse(deferred(rows, actions=actions, dense=False))
        protected = next(iter(skipped))
        self.assertNotIn(protected, deferred(rows, actions=actions, aliases={protected: {'memory:ordered-lane'}}))
        # 8 x 8 lies exactly on the threshold. Distinct snapshots cannot be pooled.
        boundary = [row for row in rows if max(edges[row.plan.id]) < 8]
        self.assertFalse(deferred(boundary, actions=actions))
        mixed = [replace(row, late_pipeline=True) if row not in boundary else row for row in rows]
        self.assertFalse(deferred(mixed, actions=actions))
        # Identical mode names can represent different sealed projection masks.
        routes, route_actions, aliases = [], {}, {}
        for row in rows:
            descriptors = {'supply0': '#a'}
            if row not in boundary:
                descriptors['supply1'] = '#b'
            route = projected(row, 'shared-no-phase@supply0', descriptors)
            routes.append(route)
            route_actions[route.plan.id] = actions[row.plan.id]
            aliases[route.plan.id] = {route.family, name + ':' + route.family}
        self.assertFalse(deferred(routes, actions=route_actions, aliases=aliases))


    def test_distant_descriptor_and_dense_cover_respect_each_others_controls(self):
        variants, actions, shared_ids = [], {}, set()
        name = 'handoff:producer-consumer'
        for left, right in itertools.product(range(9), range(9)):
            pins = ((f'op{left}', 'result', 0, '#x'), (f'op{right + 9}', 'operand', 1, '#x'))
            action = intents.TemplateIntent(intents.VariantKey(intents.TemplateKind.STRUCTURAL, name),
                                            intents.BoundaryContract(pins=pins))
            for mode in ('identity', 'shared-linear@op20'):
                row = variant(name, 1, late=True, mode=mode, tag=f'{mode}-{left}-{right}',
                              argument=f'#arg-{left}-{right}')
                variants.append(row)
                actions[row.plan.id] = {action}
                if mode != 'identity':
                    shared_ids.add(row.plan.id)
        skipped = deferred(variants, original=8, actions=actions)
        self.assertEqual(len(skipped), 144)
        self.assertEqual(len(shared_ids - skipped.keys()), 9)
        # A separate shared recipe with a deferred identity cannot use it as a control.
        removed = next(v for v in variants if v.plan.id in skipped and v.structural_mode == 'identity')
        sibling = replace(removed, plan=replace(removed.plan, catalog_id='independent'),
                          family='matrix:reader-driven-packing', structural_mode='shared-padded@op20')
        self.assertNotIn(sibling.plan.id, deferred([*variants, sibling], original=8, actions=actions))

    def test_irregular_graph_covers_unmatched_endpoints(self):
        left = [(f'op{i}', 'result', 0) for i in range(4)]
        right = [('op4', 'operand', i) for i in range(3)]
        edges = {(left[i], right[j]) for i, j in ((0, 0), (0, 1), (1, 0), (2, 1), (3, 2))}
        cover = admission._edge_cover(edges, lambda: None)
        self.assertLessEqual(cover, edges)
        self.assertEqual(len(cover), 4)
        self.assertEqual({a for a, _ in cover}, set(left))
        self.assertEqual({b for _, b in cover}, set(right))

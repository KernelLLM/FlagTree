import unittest

from triton.backends.hcu.layout_default_source_cost import _synchronous_local_only, price_normal_regions
from triton.backends.hcu.layout_transport_estimate import scoped_transport


PROFILE = dict(caps=dict(wave_size=64, compute_units=2), partitions=4, matrix_ns=1.,
               parameters=dict(shared_bandwidth=100., barrier_latency=7., local_compute_rate=10.,
                               wave_exchange_bandwidth=10., global_batch_interval=1., global_bandwidth=10.),
               lds={('read', 2, 1): dict(issue_ns=2., completion_ns=5.),
                    ('write', 2, 1): dict(issue_ns=2., completion_ns=5.)})


def packet(number, read=False, region='root', **extra):
    return dict(transport_kind='explicit-local', operation_name='ttg.local_load' if read else 'ttg.local_store',
                available=True, read=read, operation=number, frequency=dict(control_region=region),
                physical_waves=2, relative_mapping=[dict(dimension='lane')],
                vector_bits=16, vector_groups=1, logical_bank_rounds=1) | extra


def closure(*packets):
    return dict(operations=list(packets), conversion_routes=[])


def arm(*packets, **kwargs):
    return dict(width=2, normal_shared_bytes=1024, resident_cta_limit=1, grid_ctas=4,
                dot_regions={}, physical_regions={}, memory_regions={},
                synchronous_local_only=True, closure=closure(*packets)) | kwargs


class ExplicitLdsIntervalsTest(unittest.TestCase):
    def test_legacy_pairing_failure_and_separate_invocation_bounds(self):
        graph = closure(packet(1), packet(2, True, region='loop'))
        with self.assertRaisesRegex(ValueError, 'unbound dependency'):
            scoped_transport(graph, PROFILE, 2, 1024)
        stages = scoped_transport(graph, PROFILE, 2, 1024, allow_explicit_intervals=True)
        self.assertEqual(set(stages), {'root', 'loop'})
        for region in stages.values():
            phase, = region
            lo, hi = phase['bounds']
            self.assertEqual(lo['issue_ns'], hi['issue_ns'])
            self.assertGreater(hi['dependency_ns'], lo['dependency_ns'])
            self.assertEqual(phase['possible_membar_sites'], 1)

    def test_missing_tariff_incomplete_pair_and_duplicate_rejected(self):
        for graph, reason in (
            (closure(packet(1, logical_bank_rounds=16)), 'unpriced LDS class'),
            (closure(packet(1, dependency_group=7)), 'unbound dependency'),
            (closure(packet(1), packet(1)), 'duplicate'),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                scoped_transport(graph, PROFILE, 2, 1024, allow_explicit_intervals=True)

    def test_ordering_uncertainty_keeps_separate_endpoints_in_each_scenario(self):
        candidate = arm(packet(1), packet(2, True, region='loop'))
        for overlap in ('issue-ready', 'serial-ready'):
            values = price_normal_regions(candidate, PROFILE, 1, 'nominal', overlap)
            self.assertEqual(set(values), {'root', 'loop'})
            for low, high in values.values():
                self.assertLess(low, high)

    def test_untabled_cross_wave_reduce_and_async_cannot_be_imputed(self):
        with self.assertRaisesRegex(ValueError, 'unpriced cross-wave reduction LDS'):
            candidate = arm(packet(1), physical_regions={'loop': {'cross_wave_reduce_invocations': 1}})
            price_normal_regions(candidate, PROFILE, 1, 'nominal', 'issue-ready')

        class Module:
            def walk(self, apply):
                for name in ('tt.reduce', 'ttg.async_wait'):
                    class Op:
                        def get_name(self):
                            return name
                    apply(Op())

        self.assertFalse(_synchronous_local_only(Module()))


if __name__ == '__main__':
    unittest.main()

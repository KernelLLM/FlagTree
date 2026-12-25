"""Physical admission boundaries for the production HCU policy."""
from dataclasses import replace
from importlib import import_module

import pytest

from _support import PACKAGE_NAME
from test_trial_frontier import edit, geometry, plane, probes

enc = import_module(PACKAGE_NAME + '.layout_encodings')
engine = import_module(PACKAGE_NAME + '.compiler')


@pytest.mark.parametrize("lane,warp,expected", [
    (((0, 1), (0, 2)), ((0, 4),), (4, 2)),
    (((1, 1), (0, 2)), ((0, 4),), None),
    (((0, 1), (0, 1)), ((0, 4),), None),
    (((0, 1), (0, 2)), (), None),
])
def test_separable_linear_bits(lane, warp, expected):
    site = plane(shape=(8, 8), role='reduce-input').site
    layout = enc.linear_encoding(enc.LinearSpec(((0, 0),), lane, warp, ()))
    binding = geometry.Binding(site, layout)
    assert binding.reduction_groups == expected
    assert binding.replicas == 2


def test_short_local_and_full_handoff():
    base = plane(4, (4, 1), (8, 256))
    changed = probes._blocked((1, 2), (1, 64), (4, 1), (1, 0))
    read = geometry.Binding(replace(base.site, contiguous=16, region=('r',)), changed)
    write = replace(read, site=replace(read.site, role='store-value'))

    def plan(*ports):
        return edit(geometry.Geometry(ports, (), (), ()))

    assert plan(read, write).packet_local
    assert not plan(read, write).packet_handoff
    read = replace(read, site=replace(read.site, contiguous=256))
    write = replace(write, site=replace(write.site, contiguous=256))
    assert plan(read, write).packet_handoff
    assert not plan(read).packet_handoff
    assert not plan(read, replace(write, site=replace(write.site, region=('s',)))).packet_handoff


@pytest.mark.parametrize("registers,pressure", [(512, None), (544, "register-footprint")])
def test_pressure_is_strict(registers, pressure):
    payload = plane(4, (4, 1), (8, 256))
    candidate = replace(edit(geometry.Geometry((payload,), (), (), (1,))), original_waves=2)
    candidate.__dict__['costs'] = (1, (1,), (1,), registers)
    assert candidate.transfer_pressure == pressure


@pytest.mark.parametrize("registers,reason", [(1216, None), (1248, "tile-residency")])
def test_residency_does_not_decide_legality(registers, reason):
    payload = plane(4, (4, 1), (8, 256))
    control = edit(geometry.Geometry((payload,), (), (), ()))
    candidate = replace(control, geometry=replace(
        control.geometry, boundaries=(('a', 'b', 'wave', 8 * 256 * 16),)))
    control.__dict__['costs'] = (1, (1,), (0,), 256)
    candidate.__dict__['costs'] = (2, (1,), (1,), registers)
    assert candidate.control_pressure(control) == reason


@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('size', [65536, 65537])
def test_llvm_lds_allocation_limit(cached, size):
    class Cache:
        def resolve(self, name, inputs, compute):
            if cached:
                import json
                from _hcu_layout_search_under_test.contracts import canonical_value
                return {'output': b'llvm', 'metadata.json': json.dumps(canonical_value({'shared': size})).encode()}, True
            return compute(), False

    metadata = {'shared': size}

    def lower():
        return engine.cached_codegen_stage(Cache(), 'version', 'llvm', 'ir', metadata, lambda: 'llvm')

    if size > 65536:
        with pytest.raises(engine.LDSCapacityError):
            lower()
    else:
        assert lower() == 'llvm'


def test_pressure_requires_strict_multi_resource_dominance():
    from types import SimpleNamespace
    from test_trial_frontier import policy

    trials = policy.TrialPolicy()
    def case(resources, pressure=None):
        return SimpleNamespace(transfer_resources=resources, transfer_pressure=pressure, rank=0)

    trials.edits = {
        'anchor': case((1, 2, 2, -32)),
        'equal': case((1, 2, 2, -32), 'register-footprint'),
        'tradeoff': case((1, 1, 3, -32), 'register-footprint'),
        'wider': case((2, 2, 2, -64), 'register-footprint'),
        'ordinary': case((2, 2, 2, -32)),
        'dominated': case((2, 2, 2, -32), 'register-footprint'),
    }
    rows = list(trials._transfer_trials(trials.edits, lambda: None))
    assert rows == [('region:register-footprint', {'anchor'}, {'dominated'})]


def test_cross_wave_and_replication_must_belong_to_one_reduction():
    payload = plane(4, (4, 1), (8, 256))
    control = edit(geometry.Geometry((payload,), (), (), ()))
    control.__dict__['costs'] = (1, (1,), (0,), 128)
    replicated = plane(4, (1, 4), (4, 256), 'reduce-input')
    cross = plane(4, (1, 4), (4, 1024), 'reduce-input')
    both = plane(4, (1, 4), (4, 512), 'reduce-input')
    def pressure(reductions):
        row = replace(control, geometry=replace(control.geometry, reductions=reductions,
                      boundaries=(('a', 'b', 'wave', 8 * 256 * 16),)))
        row.__dict__['costs'] = (2, (1,), (1,), 512)
        return row.control_pressure(control)
    assert pressure((replicated, cross)) is None
    assert pressure((both,)) == 'replicated-reduction'


def test_cross_wave_and_replicated_payload_pressure():
    payload = plane(4, (4, 1), (8, 256))
    reduction = plane(4, (1, 4), (4, 1024), 'reduce-input')
    row = replace(edit(geometry.Geometry((payload,), (reduction,), (), (1,))), original_waves=2)
    assert row.transfer_pressure == 'inter-wave-reduction'
    replicated = replace(payload, encoding=probes._blocked((1, 4), (1, 64), (1, 4), (1, 0)))
    assert edit(geometry.Geometry((replicated,), (), (), ())).transfer_pressure == 'replicated-payload'

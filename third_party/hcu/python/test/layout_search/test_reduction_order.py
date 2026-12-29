"""Reduction order is local to active lanes and separate from state row ownership."""
import importlib
from types import SimpleNamespace

from _support import PACKAGE_NAME, load_package

load_package()
order = importlib.import_module(PACKAGE_NAME + '.reduction_order')
encoding = importlib.import_module(PACKAGE_NAME + '.layout_encodings')


def test_alias_evidence_is_per_specialization_and_not_per_tensor_name():
    tensors = [SimpleNamespace(name=name, storage=storage) for name, storage in
               [('input', 'a'), ('other', 'b'), ('state', 'c'), ('output_view', 'c')]]

    def call(site, names):
        return SimpleNamespace(id=site, arguments=[SimpleNamespace(index=i, tensor=n) for i, n in enumerate(names)])

    graph = SimpleNamespace(tensors=tensors, calls=[call('a', ('state', 'input', 'output_view')),
                                                    call('b', ('input', 'other', 'state')),
                                                    call('c', ('input', 'input', 'state'))])
    sources = {name: SimpleNamespace(id=value) for name, value in [('a', 'v'), ('b', 'v'), ('c', 'w')]}
    assert order.storage_aliases(graph, sources) == {'v': [(0, 2)], 'w': [(0, 1)]}


def test_state_requires_a_read_of_the_stored_value(monkeypatch):
    ports = [(1, 'load-value', None, {}), (2, 'store-value', None, {'source_roots': [1]})]
    monkeypatch.setattr(order, 'access_ports', lambda _: iter(ports))
    assert order._feedback({}, [(1, 2)])
    assert not order._feedback({}, [])
    ports[-1][-1]['source_roots'] = [0]
    assert not order._feedback({}, [(1, 2)])
    ports.reverse()
    assert not order._feedback({}, [(1, 2)])


def test_forwarded_ports_use_schedule_storage_and_all_shared_occurrences():
    def call(name, *tensors):
        return SimpleNamespace(id=name, arguments=[
            SimpleNamespace(index=i, tensor=t) for i, t in enumerate(tensors)])

    graph = SimpleNamespace(
        tensors=[SimpleNamespace(name=k, storage=v) for k, v in
                 [('a', 'x'), ('b', 'y'), ('view', 'x'), ('q', '*')]],
        calls=[call('c', 'view', 'q'), call('b', 'b', 'view'), call('a', 'a', 'q')],
        schedule=['a', 'host', 'b', 'c'])
    sources = {k: SimpleNamespace(id=v) for k, v in [('a', 'p'), ('b', 'p'), ('c', 's')]}
    assert order.forwarded_arguments(graph, sources) == {'p': [0, 1]}


def test_rows_can_move_without_changing_the_horizontal_sum():
    original = encoding.BlockedSpec((1, 2), (2, 32), (4, 1), (1, 0))
    next_layout = encoding.parse_blocked(order._retarget(original, 1, 2))
    assert next_layout.warps_per_cta == (2, 1)
    assert next_layout.size_per_thread == original.size_per_thread
    assert next_layout.threads_per_warp == original.threads_per_warp
    assert next_layout.order == original.order
    assert order._retarget(original, 0, 2) is None


def test_scalar_sum_reuses_whole_wave_in_each_replica():
    original = encoding.BlockedSpec((1,), (64,), (1,), (0,))
    other = encoding.parse_slice(order._retarget(original, 0, 4))
    assert other.dim == 0 and other.parent.warps_per_cta == (4, 1)
    assert other.parent.threads_per_warp == (1, 64)


def test_only_reorderable_scalar_views_pass_through_the_register_order():
    operand = dict(value_id='slice', shape=[128])
    reduction = dict(operands=[operand])
    view = dict(name='tt.reshape', attributes={'allow_reorder': 'unit'}, operands=[dict(shape=[128])])
    definitions = {'slice': view}
    assert order._register_view(reduction, definitions) is view
    operand['shape'] = [64]
    assert order._register_view(reduction, definitions) is None
    operand['shape'] = [128]
    view['attributes'] = {}
    assert order._register_view(reduction, definitions) is None


def test_only_the_published_narrow_row_depends_on_its_sum(monkeypatch):
    def tensor(name):
        return dict(tensor=True, value_id=name, encoding='layout')
    ops = [
        dict(id='reduce', name='tt.reduce', kind='reduction-input',
             operands=[tensor('input')], results=[tensor('row')]),
        dict(id='broadcast', name='tt.broadcast', kind='transfer', operands=[tensor('row')],
             results=[tensor('expanded')]),
        dict(id='out', name='arith.truncf', kind='transfer', operands=[tensor('expanded')],
             results=[tensor('small')]),
    ]
    key = ((4, 256), 1, 'f32')
    port = dict(tensor('small'), shape=[4, 256], element_type='bf16')
    monkeypatch.setattr(order, '_sums', lambda _: [(ops[0], key)])
    monkeypatch.setattr(order, 'access_ports', lambda _: [(0, 'store-value', (), port)])
    catalog = {'operations': ops}
    assert order._sensitive_sums(catalog, [], []) == {'reduce': key}
    for value, shape, dtype in [('other', [4, 256], 'bf16'),
                                ('small', [4, 256], 'f32'), ('row', [4], 'bf16')]:
        port.update(value_id=value, shape=shape, element_type=dtype)
        assert not order._sensitive_sums(catalog, [], [])

"""Shared SSA tails must retain only candidates justified by their consumers."""
import json
import os

import pytest


pytestmark = pytest.mark.skipif(os.environ.get('HCU_LAYOUT_NATIVE_TESTS') != '1',
                                reason='requires the matching HCU native build')


def shared_tail(sink, *, loads=8, depth=24):
    rank_one = sink in ('scan', 'impure-scan')
    shape = '512' if rank_one else '16x64'
    sizes, lanes, warps, order = ('1', '64', '4', '0') if rank_one else ('1, 1', '4, 16', '4, 1', '1, 0')
    value = f'tensor<{shape}xf32, #a>'
    pointer = f'tensor<{shape}x!tt.ptr<f32>, #a>'
    body = [f'%p = tt.splat %source : !tt.ptr<f32> -> {pointer}']
    body.extend(f'%load{i} = tt.load %p : {pointer}' for i in range(loads))
    body.append(f'%unrelated = tt.load %p : {pointer}')
    tail = '%load0'
    for i in range(1, loads):
        body.append(f'%join{i} = arith.addf {tail}, %load{i} : {value}')
        tail = f'%join{i}'
    for i in range(depth):
        body.append(f'%tail{i} = arith.addf {tail}, {tail} : {value}')
        tail = f'%tail{i}'
    if sink.startswith('impure-'):
        body.append(f'%impure = tt.elementwise_inline_asm "" '
                    f'{{constraints = "=r,r", packed_element = 1 : i32, pure = false}} '
                    f'{tail} : {value} -> {value}')
        tail = '%impure'
    if sink == 'opaque-transpose':
        indices = f'tensor<{shape}xi32, #a>'
        body.extend([f'%idx = arith.constant dense<0> : {indices}',
                     f'%opaque = tt.gather {tail}[%idx] {{axis = 0 : i32}} : ({value}, {indices}) -> {value}'])
        tail = '%opaque'
    if sink.endswith('transpose'):
        body.append(f'%result = tt.trans {tail} {{order = array<i32: 1, 0>}} : {value} -> tensor<64x16xf32, #b>')
    elif rank_one:
        body.append(f'''%result = "tt.scan"({tail}) <{{axis = 0 : i32, reverse = false}}> ({{
          ^bb0(%left: f32, %right: f32):
            %sum = arith.addf %left, %right : f32
            tt.scan.return %sum : f32
          }}) : ({value}) -> {value}''')
    elif sink == 'store':
        body.append(f'tt.store %p, {tail} : {pointer}')
    body.append('tt.return')
    return f'''#a = #ttg.blocked<{{sizePerThread = [{sizes}], threadsPerWarp = [{lanes}],
                                   warpsPerCTA = [{warps}], order = [{order}]}}>
    #b = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [16, 4], warpsPerCTA = [1, 4], order = [0, 1]}}>
    module attributes {{"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                       "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32}} {{
      tt.func public @kernel(%source: !tt.ptr<f32>) {{
        {chr(10).join(body)}
      }}
    }}'''


def load_catalog(path):
    from triton._C.libtriton import hcu, ir
    context = ir.context()
    ir.load_dialects(context)
    hcu.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    assert module.verify()
    return json.loads(hcu.layout.analyze(module, 0))


@pytest.mark.parametrize('sink, prefix, present', [
    ('transpose', 'memory-register-order-', True),
    ('impure-transpose', 'memory-register-order-', True),
    ('opaque-transpose', 'memory-register-order-', False),
    ('none', 'memory-register-order-', False),
    ('scan', 'metadata-collective-transport-', True),
    ('impure-scan', 'metadata-collective-transport-', False),
])
def test_shared_tail_consumer_evidence(tmp_path, sink, prefix, present):
    path = tmp_path / 'source.ttgir'
    path.write_text(shared_tail(sink))
    ports = [op['results'][0] for op in load_catalog(path)['operations'] if op['name'] == 'tt.load']
    assert len(ports) == 9
    assert [any(seed['family'].startswith(prefix) for seed in port['candidates']) for port in ports] == [present] * 8 + [False]

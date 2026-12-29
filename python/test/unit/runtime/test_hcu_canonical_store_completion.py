"""Exercise the production event scorer with small, synthetic Wave64 stores."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from triton.backends.compiler import GPUTarget


@pytest.fixture
def score_store(tmp_path):
    hcu = pytest.importorskip('triton._C.libtriton.hcu')
    from triton._C.libtriton import ir
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_analytic import model_version_for
    from triton.backends.hcu.layout_unified_scoring import STAGE

    fixture_path = (Path(__file__).resolve().parents[4] /
                    'op_microbench/layout_wave/profiles/gfx936-20261203-full/nominal.json')
    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(ctx)

    def run(waves, elements, cases):
        module = tmp_path / 'store.ttgir'
        module.write_text(f'''
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64],
  warpsPerCTA = [{waves}], order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
  ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @store(%out: !tt.ptr<f32> {{tt.divisibility = 16 : i32}}) {{
    %offset = tt.make_range {{end = {elements} : i32, start = 0 : i32}} : tensor<{elements}xi32, #blocked>
    %value = arith.constant dense<1.0> : tensor<{elements}xf32, #blocked>
    %active = arith.constant dense<true> : tensor<{elements}xi1, #blocked>
    hcug.buffer_store %value, %out[%offset], %active : tensor<{elements}xf32, #blocked>
    tt.return
  }}
}}
''', encoding='utf-8')
        binding = json.dumps(dict(schema='hcu-layout-execution-context-v1',
                                  origin='jit.bound_args+grid', grid=[1, 1, 1], launch_arity=3,
                                  arguments=[dict(index=0, kind='pointer', path=[0],
                                                  tensor=dict(element_bytes=4, shape=[elements], strides=[1]))]))
        profile = json.loads(fixture_path.read_bytes())
        profile['buffer_concurrency'] = dict(source='synthetic-endpoints', cases=cases)
        payload = json.dumps(profile)
        result = json.loads(hcu.score_early_layout(ir.parse_mlir_module(str(module), ctx), binding,
                            STAGE, payload, [1, 1, 1], True, include_trace=True))
        assert result['score_available'], result.get('reason', result)
        assert result['profile_payload_sha256'] == sha256(payload.encode()).hexdigest()
        assert result['model_version'] == model_version_for(payload)
        return result

    return run


def endpoint(wave_basis, role, *, completion, issue=5, ctas=1, phase=0):
    return dict(direction='store', lane_bytes=4, packets=1, waves_per_cta=1 << len(wave_basis),
                active_ctas_per_cu=ctas, lane_pattern='canonical-store' if wave_basis else 'full',
                packet_order='address-basis', packets_per_stripe=1, wave_role=role,
                address_basis=dict(lane_basis_bytes=[4, 8, 16, 32, 64, 128],
                                   wave_basis_bytes=wave_basis, packet_basis_bytes=[], origin_phase_bytes=phase),
                issue_ns=issue, completion_ns=completion)


def store_tasks(result):
    return {row['label']: row for row in result['service_graph']['tasks']
            if row['label'].endswith(':hcug.buffer_store')}


def test_hcu_owner_completion_uses_exact_reference_and_keeps_issue(score_store):
    owner = endpoint([0], 'owner', completion=20)
    masked = endpoint([0], 'masked', completion=23, issue=9)
    original = score_store(2, 64, [owner, masked])
    measured = endpoint([], 'all', completion=30, issue=8)
    result = score_store(2, 64, [masked, measured, owner])
    changed, = [row for row in result['buffer_concurrency']['batches']
                if 'canonical_owner_completion_floor' in row]
    assert changed['wave_role'] == 'owner'
    report = changed['canonical_owner_completion_floor']
    assert report['nominal_completion_ns'] == 20 and report['effective_completion_ns'] == 30
    assert report['reference_key']['waves_per_cta'] == 1
    assert report['issue_ns'] == 5
    baseline_tasks, adjusted_tasks = store_tasks(original), store_tasks(result)
    owner_key, = [key for key in adjusted_tasks if ':w0:' in key]
    assert adjusted_tasks[owner_key]['latency_ns'] == 30
    adjusted_tasks[owner_key]['latency_ns'] = 20
    assert adjusted_tasks == baseline_tasks


@pytest.mark.parametrize('reference', [
    None,
    endpoint([], 'all', completion=30, ctas=2),
    endpoint([], 'all', completion=30, phase=4),
    endpoint([], 'all', completion=20),
    endpoint([], 'all', completion=19),
])
def test_hcu_owner_completion_requires_higher_exact_reference(score_store, reference):
    cases = [endpoint([0], 'owner', completion=20), endpoint([0], 'masked', completion=23)]
    if reference is not None:
        cases.append(reference)
    result = score_store(2, 64, cases)
    assert not any('canonical_owner_completion_floor' in row
                   for row in result['buffer_concurrency']['batches'])
    assert sorted(task['latency_ns'] for task in store_tasks(result).values()) == [20, 23]


def test_hcu_owner_completion_preserves_multiple_useful_waves(score_store):
    result = score_store(4, 128, [endpoint([256, 0], 'owner', completion=20),
                                endpoint([256, 0], 'masked', completion=23),
                                endpoint([], 'all', completion=30)])
    assert not any('canonical_owner_completion_floor' in row
                   for row in result['buffer_concurrency']['batches'])
    assert sorted(task['latency_ns'] for task in store_tasks(result).values()) == [20, 20, 23, 23]

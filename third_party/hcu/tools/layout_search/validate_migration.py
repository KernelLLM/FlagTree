"""Compare independent official builds and exercise the public layout API on gfx936."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _point(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, i < n, 0.)
    tl.store(y + i, v * 2 + 1, i < n)


@triton.jit
def _reduce(x, y, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    v = tl.load(x + row * BLOCK + tl.arange(0, BLOCK))
    tl.store(y + row, tl.sum(v, 0))


@triton.jit
def _matrix(x, y, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    a = tl.load(x + i[:, None] * BLOCK + i[None, :])
    b = tl.load(x + i[None, :] * BLOCK + i[:, None])
    d = tl.dot(a, b)
    tl.store(y + i[:, None] * BLOCK + i[None, :], d)


def point(x, y):
    return _point[(triton.cdiv(x.numel(), 256),)](x, y, x.numel(), BLOCK=256)


def reduce(x, y):
    return _reduce[(x.shape[0],)](x, y, BLOCK=256)


def matrix(x, y):
    return _matrix[(1,)](x, y, BLOCK=32)


def run(case, output, mode):
    torch.manual_seed(42)
    if case == 'point':
        x = torch.randn(4095, device='cuda')
        ref = x * 2 + 1
    elif case == 'reduce':
        x = torch.randn((128, 256), device='cuda')
        ref = x.sum(1)
    else:
        x = torch.randn((32, 32), device='cuda', dtype=torch.float16)
        ref = x.float() @ x.float().T
    function = globals()[case]
    args = dict(x=x, y=torch.zeros_like(ref))
    tol = dict(rtol=1.e-4, atol=1.e-4) if case != 'point' else dict(rtol=0, atol=0)
    output.mkdir(parents=True)
    kernel = function(**args)
    torch.testing.assert_close(args['y'], ref, **tol)
    assert 'cost_model_ttgir' not in sys.modules
    assert 'triton.backends.hcu.layout_search' not in sys.modules
    artifacts = {}
    for stage in ('ttir', 'ttgir', 'llir', 'amdgcn', 'hsaco'):
        data = kernel.asm[stage]
        if isinstance(data, str):
            data = data.encode()
        (output / ('official.' + stage)).write_bytes(data)
        artifacts[stage] = hashlib.sha256(data).hexdigest()
    (output / 'official.json').write_text(json.dumps(dict(
        artifacts=artifacts, metadata=kernel.metadata._asdict(), registers=kernel.n_regs,
        spills=kernel.n_spills, compiler=triton.__file__), default=str, indent=2))
    # Reuse the exact specialization and check that a hot lookup does not
    # enter search outside an explicit region.
    args['y'].zero_()
    assert function(**args) is kernel
    torch.testing.assert_close(args['y'], ref, **tol)
    assert 'cost_model_ttgir' not in sys.modules
    if mode == 'official':
        return
    from triton.backends.hcu.layout_search import prepare_operator
    from triton.backends.hcu.layout_search.benchmark import BenchmarkConfig, BenchmarkFixture
    from triton.backends.hcu.layout_search.candidates import CandidateLimits
    private = {name: tensor.clone() for name, tensor in args.items()}
    private['y'].zero_()
    fixture = BenchmarkFixture(private, {'y': private['y']}, tolerances={'y': tol})
    prepared = prepare_operator(function, args, output / 'prepared', limits=CandidateLimits(wall_time_seconds=600),
                                benchmark=BenchmarkConfig(10, 80), benchmark_fixture=fixture)
    args['y'].zero_()
    prepared(**args)
    torch.testing.assert_close(args['y'], ref, **tol)
    print('choice', prepared.bundle.choice, flush=True)
    print('report', prepared.bundle.report_path, flush=True)
    report = json.loads(prepared.bundle.report_path.read_text())
    assert report['candidate_pool']['complete'], report.get('diagnostics')
    assert report['model_selection']['status'] == 'selected', report['model_selection']
    assert report['scored_ttgir_sha256']
    assert report['benchmark']['status'] == 'measured' or report['benchmark']['reason'] == 'identical_executables'
    from triton.backends.hcu.layout_search import save_prepared_operator, load_prepared_operator_isolated
    save_prepared_operator(prepared)
    replay = load_prepared_operator_isolated(function, args, output / 'prepared', validation_inputs=private)
    args['y'].zero_()
    replay(**args)
    torch.testing.assert_close(args['y'], ref, **tol)
    print('verified reload', replay.bundle.choice, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', choices=['point', 'reduce', 'matrix'])
    parser.add_argument('output', type=Path)
    parser.add_argument('--mode', choices=['official', 'search'], default='official')
    run(**vars(parser.parse_args()))

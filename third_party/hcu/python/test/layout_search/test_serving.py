"""Single-launch cache identities and lossless argument capture."""
from enum import IntEnum
import os
from types import SimpleNamespace

import pytest
import torch
import triton.language as tl
from triton.backends.hcu.layout_search import serving
from triton.runtime._layout_region import _matches


class Format(IntEnum):
    DEFAULT = 0


def test_snapshot_preserves_views_and_constexpr_types(tmp_path):
    param = torch.nn.Parameter(torch.arange(32, dtype=torch.float32))
    param.local_loader = lambda: None
    values = dict(x=param, duplicate=param, y=param[1::3], fmt=Format.DEFAULT, ty=tl.float32)
    sample = tmp_path / 'record.pt'
    kernel = SimpleNamespace(hash='test')
    serving._capture(sample, 'kernels.sample', kernel, (1,), values, {})
    serving._capture(sample, 'kernels.repeated', kernel, (1,), {}, {})
    record = torch.load(sample, weights_only=True)
    jit = SimpleNamespace(arg_names=list(values), constexprs=[3, 4], fn=lambda: None)
    args = serving.captured_arguments(jit, record)
    assert record['name'] == 'kernels.sample'
    assert args['fmt'] is Format.DEFAULT and args['ty'] == tl.float32
    assert type(args['x']) is torch.Tensor and args['x'] is args['duplicate']
    assert args['y'].untyped_storage().data_ptr() == args['x'].untyped_storage().data_ptr()
    assert args['y'].storage_offset() == 1 and args['y'].stride() == (3,)
    jit.constexprs = [4]
    with pytest.raises(ValueError):
        serving.captured_arguments(jit, record)


def test_typed_filters_and_scalar_signatures():
    values = dict(x=torch.empty((8, 16)), flag=True)
    assert _matches(values, {'flag': [True], 'x.shape.1': [16]})
    for selector in ('x.shape.-1', 'x.shape.2', 'missing', 'flag'):
        assert not _matches(values, {selector: [1]})
    signatures = [serving._signature(dict(k=v), 0, (1,)) for v in (0, False, Format.DEFAULT, -0., 0.)]
    assert len(set(signatures)) == len(signatures)


@pytest.mark.skipif(os.getenv('HCU_LAYOUT_GPU_TESTS') != '1', reason='requires an HCU')
def test_replay_cache_requires_identical_storage_relationships():
    device = torch.cuda.current_device()
    a = torch.empty(32, device='cuda')
    b = torch.empty_like(a)

    def key(x, y, grid=(1,)):
        return serving._signature(dict(x=x, y=y), device, grid)

    assert key(a, a) == key(b, b)
    assert len({key(a, a), key(a, b), key(a, a[:]), key(a, a[1:]), key(a, a, (2,))}) == 5

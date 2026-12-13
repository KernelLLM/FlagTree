"""Complete single-call TopK fixtures from the archived original host contracts.

This validation adapter does not propose layouts. Prefill preserves relative
indices and the original exact selected-value check; decode preserves its
original 1e-5 selected-value tolerance. Both preserve input storage and in-place
int32 output identity, and perform no performance timing.
"""
import torch


def make(case):
    if case['kind'] == 'prefill':
        rows, vocab, topk = case['rows'], case['vocab'], case['k']
        stride = case.get('stride', 1)
        generator = torch.Generator(device='cuda').manual_seed(case['seed'])
        storage = torch.randn((rows, vocab * stride), device='cuda', dtype=torch.float32,
                              generator=generator)
        values = storage[:, ::stride]
        values += torch.arange(vocab, device='cuda', dtype=torch.float32)[None, :] * 2 ** -20
        starts = torch.arange(rows, device='cuda', dtype=torch.int32) * 7 + 13 \
            if case.get('start_mode') == 'offset' else torch.full(
                (rows,), case.get('start', 0), device='cuda', dtype=torch.int32)
        ends = torch.full((rows,), case['end'], device='cuda', dtype=torch.int32)
        expected = [torch.topk(values[row, int(starts[row]):int(ends[row])], topk,
                              sorted=True).values for row in range(rows)]
    elif case['kind'] == 'decode':
        rows, vocab, topk = 1, case['vocab'], case['top_k']
        torch.manual_seed(case['seed'])
        storage = torch.randn((rows, vocab), device='cuda', dtype=torch.float32)
        values = storage
        starts = torch.zeros((rows,), device='cuda', dtype=torch.int32)
        ends = torch.tensor([case['seq_len']], device='cuda', dtype=torch.int32)
        expected = [torch.topk(values[0, :case['seq_len']], topk, sorted=True).values]
    else:
        raise ValueError('Unsupported archived TopK host contract')
    output = torch.full((rows, topk), -999 if case['kind'] == 'prefill' else -1,
                        device='cuda', dtype=torch.int32)
    return dict(storage=storage, values=values, starts=starts, ends=ends,
                output=output, expected=expected, output_pointer=output.data_ptr())


def calls(data, case):
    values = dict(logits_ptr=data['values'], out_indices_ptr=data['output'],
                  stride0=data['values'].stride(0), stride1=data['values'].stride(1),
                  vocab_size=case['vocab'])
    if case['kind'] == 'prefill':
        values.update(row_starts=data['starts'], row_ends=data['ends'])
        rows = case['rows']
    else:
        values.update(seq_lens_ptr=data['ends'], next_n=1,
                      out_logits_ptr=None, indices_ptr=None)
        rows = 1
    return [dict(id='call0', values=values, grid=(rows,),
                 launch=dict(num_warps=16, num_stages=2, waves_per_eu=1))]


def fixed_effects(data, case):
    return [dict(id='initialize-indices', semantic='original host initializes the in-place int32 indices',
                 writes=(data['output'],))]


def readonly(data, case):
    result = dict(input_storage=data['storage'], row_ends_or_sequence_lengths=data['ends'])
    if case['kind'] == 'prefill':
        result['row_starts'] = data['starts']
    return result


def selected_values(data):
    return torch.stack([data['values'][row, data['starts'][row] + data['output'][row].long()]
                        .sort(descending=True).values for row in range(data['output'].shape[0])])


def intermediates(data, case):
    return dict(selected_values=selected_values(data))


def compare_intermediates(actual, original):
    # Prefill additionally passes an exact independent oracle in check().
    torch.testing.assert_close(actual['selected_values'], original['selected_values'], atol=1e-5, rtol=1e-5)


def check(data, case):
    output = data['output']
    topk = case['k'] if case['kind'] == 'prefill' else case['top_k']
    assert output.dtype == torch.int32 and output.data_ptr() == data['output_pointer']
    for row in range(output.shape[0]):
        limit = int(data['ends'][row] - data['starts'][row])
        assert bool(((output[row] >= 0) & (output[row] < limit)).all())
        assert output[row].unique().numel() == topk
    selected = selected_values(data)
    expected = torch.stack(data['expected'])
    tolerance = 0 if case['kind'] == 'prefill' else 1e-5
    torch.testing.assert_close(selected, expected, atol=tolerance, rtol=tolerance)
    return dict(full_output_checked=True, relative_index_bounds=True, unique_indices=True,
                inplace_int32_output=True, selected_values_max_abs=float((selected - expected).abs().max()),
                tolerance=dict(atol=tolerance, rtol=tolerance))

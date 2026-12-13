#!/usr/bin/env python3
"""Native TTIR packing proof/verification checks; no GPU or performance claim."""
import argparse
import json
from pathlib import Path


def source(fields, *, volatile=False, early_use=False, intervening_write=False, duplicate_store=False,
           mixed_store_mask=False, first_store_unmasked=False, range_start=0,
           large_offsets=False, distinct_mask_other=False):
    extent = 64
    lines = [f'''module {{
  tt.func public @fields(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>, %n: i32) {{
    %range = tt.make_range {{start = {range_start} : i32, end = {range_start+extent} : i32}} : tensor<{extent}xi32>
    %stride = arith.constant dense<{fields}> : tensor<{extent}xi32>
    %offset = arith.muli %range, %stride : tensor<{extent}xi32>
    %base = tt.splat %input : !tt.ptr<f32> -> tensor<{extent}x!tt.ptr<f32>>
    %dest = tt.splat %output : !tt.ptr<f32> -> tensor<{extent}x!tt.ptr<f32>>
    %limit = tt.splat %n : i32 -> tensor<{extent}xi32>
    %mask = arith.cmpi slt, %range, %limit : tensor<{extent}xi32>
    %zero = arith.constant dense<0.0> : tensor<{extent}xf32>''']
    for f in range(fields):
        lines += [f'    %f{f} = arith.constant dense<{f}> : tensor<{extent}xi32>',
                  f'    %i{f} = arith.addi %offset, %f{f} : tensor<{extent}xi32>',
                  f'    %p{f} = tt.addptr %base, %i{f} : tensor<{extent}x!tt.ptr<f32>>, tensor<{extent}xi32>']
        pointer, mask, other = '%p'+str(f), '%mask', '%zero'
        if large_offsets:
            lines += [f'    %huge{f} = arith.constant dense<9223372036854775807> : tensor<{extent}xi64>',
                      f'    %one{f} = arith.constant dense<1> : tensor<{extent}xi64>',
                      f'    %far{f} = tt.addptr %p{f}, %huge{f} : tensor<{extent}x!tt.ptr<f32>>, tensor<{extent}xi64>',
                      f'    %over{f} = tt.addptr %far{f}, %one{f} : tensor<{extent}x!tt.ptr<f32>>, tensor<{extent}xi64>']
            pointer = '%over'+str(f)
        if distinct_mask_other:
            lines += [f'    %bound{f} = arith.subi %limit, %f{f} : tensor<{extent}xi32>',
                      f'    %mask{f} = arith.cmpi slt, %range, %bound{f} : tensor<{extent}xi32>',
                      f'    %other{f} = arith.constant dense<{f+1}.0> : tensor<{extent}xf32>']
            mask, other = '%mask'+str(f), '%other'+str(f)
        lines += [f'    %v{f} = tt.load {pointer}, {mask}, {other}' +
                  (' {isVolatile = true}' if volatile else '') + f' : tensor<{extent}x!tt.ptr<f32>>']
        if f == 0 and early_use:
            lines += [f'    %early = arith.addf %v0, %zero : tensor<{extent}xf32>']
        if f == 0 and intervening_write:
            lines += [f'    tt.store %p0, %v0, %mask : tensor<{extent}x!tt.ptr<f32>>']
    for f in range(fields):
        offset = 0 if duplicate_store else f
        value = '%early' if early_use and f == 0 else '%v' + str(f)
        mask = '' if mixed_store_mask and (f == (0 if first_store_unmasked else 1)) else ', %mask'
        lines += [f'    %q{f} = tt.addptr %dest, %i{offset} : tensor<{extent}x!tt.ptr<f32>>, tensor<{extent}xi32>',
                  f'    tt.store %q{f}, {value}{mask} : tensor<{extent}x!tt.ptr<f32>>']
    return '\n'.join(lines + ['    tt.return', '  }', '}']) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from triton._C.libtriton import ir, hcu
    ctx = ir.context(); ir.load_dialects(ctx); hcu.load_dialects(ctx)
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    cases = [('four', 4, 'all', {}, 2), ('sixteen', 16, 'all', {}, 2),
             ('inputs', 16, 'inputs', {}, 1), ('outputs', 16, 'outputs', {}, 1),
             ('volatile', 4, 'inputs', {'volatile': True}, 0),
             ('early-use', 4, 'inputs', {'early_use': True}, 0),
             ('write-boundary', 4, 'inputs', {'intervening_write': True}, 0),
             ('duplicate-store', 4, 'outputs', {'duplicate_store': True}, 0),
             ('masked-first', 4, 'outputs', {'mixed_store_mask': True}, 0),
             ('unmasked-first', 4, 'outputs', {'mixed_store_mask': True, 'first_store_unmasked': True}, 0),
             ('large-offset', 4, 'inputs', {'large_offsets': True}, 0),
             ('negative-range', 4, 'all', {'range_start': -16}, 2),
             ('different-mask-other', 4, 'all', {'distinct_mask_other': True}, 2)]
    for name, fields, mode, controls, expected in cases:
        path = args.output / (name + '.ttir')
        path.write_text(source(fields, **controls))
        original = ir.parse_mlir_module(str(path), ctx); original.context = ctx
        assert original.verify(), name
        before = original.str()
        print(json.dumps({'case': name, 'phase': 'pack'}), flush=True)
        transformed, raw = hcu.layout.pack_static_fields(original, mode)
        transformed.context = ctx
        proof = json.loads(raw)
        assert original.str() == before, 'Packing mutated its source'
        assert transformed.verify(), name
        print(json.dumps({'case': name, 'phase': 'verified', 'groups': len(proof['groups'])}), flush=True)
        assert len(proof['groups']) == expected, (name, proof)
        assert all(not g['argument_noalias_assumed'] for g in proof['groups'])
        assert all(g['field_count'] == fields for g in proof['groups'])
        (args.output / (name + '-packed.ttir')).write_text(transformed.str())
        (args.output / (name + '-proof.json')).write_text(json.dumps(proof, indent=2) + '\n')
        records.append({'case': name, 'groups': expected, 'native_verified': True,
                        'gpu_correctness_checked': False})
    (args.output / 'results.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(records))


if __name__ == '__main__':
    main()

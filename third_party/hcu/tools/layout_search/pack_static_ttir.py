#!/usr/bin/env python3
"""Materialize one proven static-field TTIR variant, without GPU/model calls."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--mode', required=True, choices=('inputs', 'outputs', 'all'))
    args = parser.parse_args()
    from triton._C.libtriton import ir, hcu
    from triton._C import libtriton
    context = ir.context(); ir.load_dialects(context); hcu.load_dialects(context)
    original = ir.parse_mlir_module(str(args.input), context); original.context = context
    if not original.verify(): raise ValueError('Source TTIR failed verification')
    transformed, raw = hcu.layout.pack_static_fields(original, args.mode)
    transformed.context = context
    if not transformed.verify(): raise ValueError('Packed TTIR failed verification')
    proof = json.loads(raw)
    args.output.mkdir(parents=True, exist_ok=False)
    destination = args.output / 'transformed.ttir'
    destination.write_text(transformed.str())
    proof.update(source_ttir_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                 transformed_ttir_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                 native_sha256=hashlib.sha256(Path(libtriton.__file__).read_bytes()).hexdigest())
    (args.output / 'structural-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps({'mode': args.mode, 'groups': len(proof['groups']),
                      'rejected': proof['rejected'], 'gpu_execution': False, 'model_called': False}))


if __name__ == '__main__':
    main()

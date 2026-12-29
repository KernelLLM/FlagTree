"""Offline preparation of single-launch samples captured by HCU layout search."""
import argparse
import fcntl
from importlib import import_module
import json
from pathlib import Path
import subprocess
import sys


def resolve_jit(record):
    import triton
    module, name = record['name'].rsplit('.', 1)
    jit = getattr(import_module(module), name)
    # Some frameworks retain compiled kernels behind a KernelInterface.
    seen = set()
    while isinstance(jit, triton.KernelInterface) and not isinstance(jit, triton.JITFunction):
        if id(jit) in seen:
            raise TypeError(f'Cyclic kernel wrapper for {name}')
        seen.add(id(jit))
        jit = getattr(jit, 'fn', None)
    if not isinstance(jit, triton.JITFunction):
        raise TypeError(f'{name} is not a JIT function')
    return jit


def load_sample(sample):
    import torch
    import triton
    from triton.backends.hcu.layout_search import serving
    from triton._common_ir import ENABLED

    if ENABLED or not triton.knobs.enable_layout_tuning:
        raise RuntimeError('Set FLAGTREE_COMMON_IR=0 and TRITON_HCU_ENABLE_LAYOUT_TUNING=1')
    record = torch.load(sample, weights_only=True, map_location='cuda:0')
    jit = resolve_jit(record)
    grid, options = record['grid'], record['options']
    arguments = serving.captured_arguments(jit, record)
    kernel = jit.run(grid=grid, warmup=True, **arguments, **options)
    key = serving.launch_key(jit, kernel, arguments, grid, options)
    if record['compile_hash'] != kernel.hash or key != sample.stem:
        raise ValueError('Captured specialization or input layout has changed')
    return jit, kernel, grid, arguments, options


def prepare(sample, root):
    from triton.backends.hcu.layout_search import serving
    from triton.backends.hcu.layout_search.automatic import _prepare
    jit, _, grid, arguments, options = load_sample(sample)
    key = sample.stem
    operation, inputs = serving.single_launch(jit, grid, arguments, options)
    with (root / (key + '.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepared = _prepare(operation, inputs, root, key, workers=(None, None))
    print(f'{jit.module}.{jit.__name__}', key, prepared.bundle.choice)
    if not (root / key / 'prepared.json').is_file():
        raise RuntimeError('Launch preparation did not publish a deployment')
    print((root / key / 'search/report.json').read_text())


def replacements(root):
    for manifest in sorted(root.glob('*/prepared.json')):
        record = json.loads(manifest.read_text())
        if record['deployment'] != 'bound_calls':
            continue
        artifact = record['artifacts']['call0']
        if artifact == 'frontend/call0/official':
            continue
        yield manifest.parent, artifact


def export_index(cache, destination):
    """Publish only after isolated reload has passed for every replacement."""
    from triton.backends.hcu.layout_search import replay
    root = cache / 'prepared'
    entries = []
    for directory, _ in replacements(root):
        sample = cache / 'samples' / (directory.name + '.pt')
        entries.append(replay.export_entry(root, *load_sample(sample)))
    replay.write_index(destination, entries)
    print(f'Published {len(entries)} verified replacements to {destination}')


def active_rules(root, rules):
    """Skip signature checks for kernel families with only official deployments."""
    names = set()
    for directory, artifact in replacements(root):
        metadata = (directory / artifact / 'compiler-metadata.json').resolve()
        if not metadata.is_relative_to(directory.resolve()):
            raise ValueError(f'Unexpected artifact path in {directory}')
        names.add(json.loads(metadata.read_text())['name'])
    return {key: filters for key, filters in rules.items() if key.rsplit('.', 1)[-1] in names}


def main():
    from triton import knobs
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--sample', type=Path)
    action.add_argument('--index', type=Path, help='Export verified single-launch replacements for replay')
    action.add_argument('--active', type=Path, help='Print the deployable subset of a filters JSON file')
    args = parser.parse_args()
    cache = Path(knobs.cache.dir) / 'hcu-launches'
    root = cache / 'prepared'
    if args.index:
        export_index(cache, args.index)
        return 0
    if args.active:
        print(json.dumps(active_rules(root, json.loads(args.active.read_text())), indent=2))
        return 0
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.sample:
        prepare(args.sample, root)
        return 0
    samples = sorted((cache / 'samples').glob('*.pt'), key=lambda p: p.stat().st_size)
    if not samples:
        parser.error(f'No samples in {cache}')
    logs = cache / 'logs'
    logs.mkdir(mode=0o700, exist_ok=True)
    failed = False
    for sample in samples:
        with (logs / (sample.stem + '.log')).open('w') as log:
            result = subprocess.run([sys.executable, '-u', __file__, '--sample', str(sample)],
                                    stdout=log, stderr=subprocess.STDOUT)
        (logs / (sample.stem + '.rc')).write_text(f'{result.returncode}\n')
        print(sample.stem, result.returncode, flush=True)
        failed |= result.returncode != 0
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())

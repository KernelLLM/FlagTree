#!/usr/bin/env python3
"""Copy the TTGIR runtime and independent calibration, never operator timings."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--upstream-commit',required=True)
    parser.add_argument('--replace',action='store_true',help='Replace only an existing recognized model bundle')
    a=parser.parse_args();source=a.source.resolve();dest=a.destination.resolve()
    if dest.exists() and (not a.replace or not (dest/'UPSTREAM_MANIFEST.json').is_file()):
        raise SystemExit('Existing destination requires --replace and an upstream manifest')
    config_path = Path('configs/ttgir-ranking-v1.json')
    config = json.loads((source/config_path).read_text())
    calibration_path = Path(config['prediction']['calibration_root'])
    if config['schema'] != 'ttgir-config.v1' or calibration_path.is_absolute() or '..' in calibration_path.parts:
        raise ValueError('Expected a checkout-relative TTGIR calibration root')
    if not a.calibration.is_dir():
        raise SystemExit('Missing independent calibration directory')
    dest.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix='.ttgir-model-',dir=dest.parent));records=[]
    def copy(src,relative):
        target=staging/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(src,target);records.append({'path':str(relative),'sha256':digest(src),'bytes':src.stat().st_size})
    try:
        for subtree in ('src/cost_model_ttgir','data/prepared/reference'):
            for path in sorted((source/subtree).rglob('*')):
                if path.is_symlink():raise ValueError('Runtime closure cannot contain symlinks')
                if path.is_file() and '__pycache__' not in path.parts and path.suffix!='.pyc':copy(path,path.relative_to(source))
        for name in (Path('pyproject.toml'), Path('README.md'), config_path):
            copy(source/name, name)
        for path in sorted(a.calibration.rglob('*')):
            if path.is_symlink():
                raise ValueError('Calibration closure cannot contain symlinks')
            if path.is_file():
                copy(path, calibration_path/path.relative_to(a.calibration))
        manifest={'schema':'hcu-layout-model-upstream.v1','upstream_commit':a.upstream_commit,
            'source_version':'ttgir-ranking-v1','source_kind':'direct-source-and-independent-calibration-copy',
            'target':{'arch':'gfx936','wave_size':64},'operator_timing_assets_copied':False,
            'license_status':'preserve upstream provenance; no new distribution license',
            'files':records}
        (staging/'UPSTREAM_MANIFEST.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
        if dest.exists():
            backup=Path(tempfile.mkdtemp(prefix='hcu-previous-model-'))/'bundle';dest.rename(backup)
            print('previous_bundle='+str(backup))
        staging.rename(dest)
    finally:
        if staging.exists():shutil.rmtree(staging)
    print(json.dumps({'files':len(records),'bytes':sum(x['bytes'] for x in records),'destination':str(dest)}))

if __name__=='__main__':main()

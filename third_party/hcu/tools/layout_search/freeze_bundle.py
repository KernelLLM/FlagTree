#!/usr/bin/env python3
"""Record the installed model closure after reviewed private patches."""
import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('bundle', type=Path)
args = parser.parse_args()
root = args.bundle.resolve()
upstream = json.loads((root / 'UPSTREAM_MANIFEST.json').read_text())
original = {row['path']: row['sha256'] for row in upstream['files']}
files, patches = [], []
for path in sorted(root.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc' or path.name == 'BUNDLE_MANIFEST.json':
        continue
    rel = path.relative_to(root).as_posix()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    files.append({'path': rel, 'sha256': sha, 'bytes': path.stat().st_size})
    if rel not in original or original[rel] != sha:
        patches.append({'path': rel, 'upstream_sha256': original.get(rel), 'bundled_sha256': sha})
result = {'schema': 'hcu-layout-model-bundle.v1', 'target': upstream['target'],
          'upstream_commit': upstream['upstream_commit'], 'files': files, 'patches': patches}
(root / 'BUNDLE_MANIFEST.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
print(json.dumps({'files': len(files), 'patches': len(patches), 'bytes': sum(x['bytes'] for x in files)}))

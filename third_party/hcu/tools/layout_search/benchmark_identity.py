#!/usr/bin/env python3
"""Read-only verification of a deployed upstream source/native receipt (no Git needed)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--native-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();record=json.loads(a.manifest.read_text());mismatches=[]
    for row in record['files']:
        path=a.source/row['path']
        try:
            actual=hashlib.sha256(os.fsencode(os.readlink(path))).hexdigest() if row['kind']=='symlink' else digest(path)
            if actual!=row['sha256'] or bool(path.lstat().st_mode&0o111)!=row['executable']:mismatches.append(row['path'])
        except OSError as error:mismatches.append({'path':row['path'],'error':str(error)})
    import triton
    from triton._C import libtriton
    native=digest(libtriton.__file__);expected=a.native_receipt.read_text().split()[0]
    result={'commit':record['commit'],'source_fingerprint':record['fingerprint'],'source_files':len(record['files']),
        'source_mismatches':mismatches,'native_sha256':native,'expected_native_sha256':expected,
        'native_matches':native==expected,'python':sys.executable,'triton_path':triton.__file__,'native_path':libtriton.__file__}
    result['passed']=not mismatches and native==expected
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='source_mismatches'}));return 0 if result['passed'] else 1

if __name__=='__main__':raise SystemExit(main())

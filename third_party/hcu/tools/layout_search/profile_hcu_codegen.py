#!/usr/bin/env python3
"""Profile unchanged gfx936 O3 code generation and verify byte-identical ISA."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    from triton.backends.hcu.layout_search.runtime import read_verified_variant
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.compiler import GPUTarget
    artifact=read_verified_variant(a.artifact);backend=HIPBackend(GPUTarget('hip','gfx936',64));options=backend.parse_options(dict(artifact.metadata))
    flags=[]
    if options.schedule_hint=='attention':flags.append('sink-insts-to-avoid-spills')
    command=[backend.path_to_rocm_clang()]+backend._get_clang_args(artifact.metadata,options)+flags+['-x','ir',str(a.artifact/'kernel.llir'),'-S','-o',str(a.output/'kernel.amdgcn'),'-ftime-report','-mllvm=-time-passes']
    start=time.monotonic()
    with (a.output/'clang-profile.log').open('wb') as log:status=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT).returncode
    (a.output/'exit-code').write_text(str(status)+'\n')
    result={'exit_code':status,'elapsed_seconds':time.monotonic()-start,'command':command,'input':str(a.artifact),
        'same_assembly':status==0 and (a.artifact/'kernel.amdgcn').read_bytes()==(a.output/'kernel.amdgcn').read_bytes()}
    (a.output/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='command'}))
    raise SystemExit(status or (0 if result['same_assembly'] else 1))


if __name__=='__main__':main()

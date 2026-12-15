"""Lossless file-backed score evidence; selection retains only source score fields."""
from __future__ import annotations
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path

PAYLOAD_FIELDS=frozenset(('stages','evidence_gaps','opened_files'))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def _write_record(path, record):
    """C JSON encoding + bounded UTF-8 writes, not millions of tiny writes."""
    temporary = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    try:
        with temporary.open('xb') as raw:
            with gzip.GzipFile(fileobj=raw,mode='wb',compresslevel=3,mtime=0) as compressed:
                encoder = json.JSONEncoder(sort_keys=True,separators=(',',':'))
                for text in encoder.iterencode(record, _one_shot=True):
                    for pos in range(0,len(text),1 << 18):
                        compressed.write(text[pos:pos+(1 << 18)].encode('utf8'))
        temporary.replace(path)
    finally:
        if temporary.exists(): temporary.unlink()


def _stage_reference(root, key, stage):
    if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):raise ValueError('Invalid stage identity')
    directory=root/'stages';directory.mkdir(mode=0o700,exist_ok=True)
    path=directory/(key+'.json.gz')
    with (directory/(key[:2]+'.lock')).open('ab') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        if not path.exists():
            _write_record(path,{'schema':'hcu-stage-score-evidence.v1','key':key,'record':stage})
        if path.is_symlink():raise ValueError('Symlink stage evidence')
        return {'schema':'hcu-stage-score-evidence.v1','key':key,'path':str(path.resolve()),
                'sha256':digest(path),'compressed_bytes':path.stat().st_size}


def save_score(root,*,candidate_id,request_hash,code_hash,config_hash,row,stage_keys=None):
    """Lossless stage-DAG evidence; bound to one TTGIR candidate."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    key=hashlib.sha256(json.dumps(candidate_id).encode()).hexdigest()
    path=root/(key+'.json.gz')
    if path.exists():raise ValueError('Immutable TTGIR candidate evidence already exists')
    schema='hcu-ttgir-score-evidence.v1'
    stored=row
    if stage_keys is not None:
        if len(stage_keys)!=len(row.get('stages',[])):raise ValueError('Incomplete stage evidence bindings')
        if all(key is not None for key in stage_keys):
            stored=dict(row,stages=[{'stage_reference':_stage_reference(root,key,stage)}
                                    for key,stage in zip(stage_keys,row.get('stages',[]))])
    record={'schema':schema,'candidate_id':candidate_id,
        'request_hash':request_hash,'code_hash':code_hash,'config_hash':config_hash,'record':stored}
    _write_record(path,record)
    summary={key:value for key,value in row.items() if key not in PAYLOAD_FIELDS}
    summary['compiler_evidence']={'schema':schema,'encoding':'json+gzip',
        'path':str(path.resolve()),'sha256':digest(path),'compressed_bytes':path.stat().st_size,
        'candidate_id':candidate_id,'request_hash':request_hash,'code_hash':code_hash,'config_hash':config_hash,
        'full_source_record_retained':True}
    return summary


def load_score(summary,*,candidate_id=None,request_hash=None):
    """Verify a reference and reconstruct the exact JSON-form source record."""
    reference=summary.get('compiler_evidence')
    if reference is None:return summary
    if reference.get('schema') != 'hcu-ttgir-score-evidence.v1' or reference.get('encoding')!='json+gzip':raise ValueError('Unknown score evidence format')
    path=Path(reference['path'])
    if path.is_symlink() or digest(path)!=reference['sha256']:raise ValueError('Score evidence changed')
    with gzip.open(path,'rt',encoding='utf8') as stream:record=json.load(stream)
    for key in ('schema','candidate_id','request_hash','code_hash','config_hash'):
        if record.get(key)!=reference.get(key):raise ValueError('Score evidence identity differs: '+key)
    for key,expected in (('candidate_id',candidate_id),('request_hash',request_hash)):
        if expected is not None and record[key]!=expected:raise ValueError('Foreign score evidence: '+key)
    full=record['record']
    if 'stages' in full:
        stages=[]
        for item in full['stages']:
            if set(item) != {'stage_reference'}:
                stages.append(item)
                continue
            ref=item['stage_reference'];stage_path=Path(ref['path'])
            if ref.get('schema')!='hcu-stage-score-evidence.v1' or stage_path.is_symlink() or digest(stage_path)!=ref['sha256']:
                raise ValueError('Stage score evidence changed')
            with gzip.open(stage_path,'rt',encoding='utf8') as stream:stage=json.load(stream)
            if stage.get('schema')!=ref['schema'] or stage.get('key')!=ref['key']:raise ValueError('Foreign stage evidence')
            stages.append(stage['record'])
        full=dict(full,stages=stages)
    for key,value in summary.items():
        if key!='compiler_evidence' and json.loads(json.dumps(value,sort_keys=True))!=full.get(key):raise ValueError('Score summary differs from source evidence: '+key)
    return full

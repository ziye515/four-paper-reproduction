#!/usr/bin/env python3
"""Resumable, SHA-256-verified small-chunk transfer over the Tailscale SSH link.

No training process is interrupted or restarted. Authentication scripts,
private/ and environment files are never included. Resumable chunks tolerate
a slow relay without restarting the snapshot.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import selectors
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time

from process_guard import terminate_tree

ROOT=Path(__file__).resolve().parents[1]
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=30','-o','ServerAliveInterval=10',
     '-o','ServerAliveCountMax=6','-o','IPQoS=none','-o','ControlPath=none','ziye-ubuntu']


def remote(code):
    p=subprocess.Popen([*SSH,'python3 -c '+shlex.quote(code)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:
        out,err=p.communicate(timeout=110)
    except subprocess.TimeoutExpired:
        survivors=terminate_tree(p.pid)
        p.communicate()
        raise RuntimeError(f'SSH transfer timeout; remaining local descendants={survivors}')
    if p.returncode:
        raise RuntimeError(err.decode(errors='replace')[-2000:])
    return out


def download_chunk(info,path,offset,count,seconds=110):
    """Persist received bytes immediately so a slow SSH timeout loses no prefix."""
    code=('import sys; f=open('+repr(info['path'])+',"rb"); f.seek('+str(offset)
          +'); sys.stdout.buffer.write(f.read('+str(count)+'))')
    child=subprocess.Popen([*SSH,'python3 -c '+shlex.quote(code)],stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE,start_new_session=True)
    selector=selectors.DefaultSelector()
    errors=bytearray()
    received=0
    for pipe in [child.stdout,child.stderr]:
        os.set_blocking(pipe.fileno(),False)
        selector.register(pipe,selectors.EVENT_READ)
    deadline=time.monotonic()+seconds
    closed_after_complete=False
    try:
        with path.open('ab',buffering=0) as target:
            while selector.get_map():
                remaining=deadline-time.monotonic()
                if remaining<=0:
                    raise TimeoutError(f'SSH download exceeded {seconds} seconds')
                for key,_ in selector.select(min(1.,remaining)):
                    block=os.read(key.fileobj.fileno(),65536)
                    if not block:
                        selector.unregister(key.fileobj)
                    elif key.fileobj is child.stdout:
                        if received+len(block)>count:
                            raise ValueError('SSH sent more snapshot bytes than requested')
                        target.write(block)
                        received+=len(block)
                    else:
                        errors.extend(block)
                        del errors[:-4000]
                if received==count:
                    break
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            if received!=count:raise
            survivors=terminate_tree(child.pid,grace=.3)
            child.wait()
            if survivors:raise RuntimeError(f'Completed transfer SSH survived cleanup: {survivors}')
            closed_after_complete=True
            print('Complete chunk received; closed lingering SSH session; remaining descendants=[]',flush=True)
        if (child.returncode and not closed_after_complete) or received!=count:
            raise RuntimeError(f'SSH exit={child.returncode}, received={received}/{count}: '
                               +errors.decode(errors='replace'))
    except BaseException:
        survivors=terminate_tree(child.pid)
        child.wait()
        print(f'Retained {received} new bytes for resume; remaining local descendants={survivors}',flush=True)
        raise
    finally:
        selector.close()
        child.stdout.close()
        child.stderr.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['metadata','data','arrays'])
    parser.add_argument('--chunk-bytes',type=int,default=65536)
    a=parser.parse_args()
    if not 65536<=a.chunk_bytes<=1048576:
        parser.error('chunk size must be between 64 KiB and 1 MiB')
    code=r'''
import hashlib,json,tarfile,time
from pathlib import Path
root=Path('/home/ziye/diffgen-reproduction')
kind=KIND
files=[]
if kind=='metadata':
    files += list((root/'data/processed').glob('*.manifest.json'))
    files += [p for p in (root/'evidence').iterdir() if p.suffix in ['.json','.txt','.patch'] and p.stat().st_size<300000]
    files += [p for p in (root/'results').rglob('*') if p.is_file() and p.suffix in ['.json','.csv'] and not any(s in p.parts for s in ['work','generation','descriptors']) and p.name not in ['generated.csv','input.csv','latencies.csv','mapped.csv','address-map.csv'] and not p.name.startswith('chunk-')]
    files += list((root/'logs').glob('*status.json')) + list((root/'logs').glob('*supervisor.log'))
    if (root/'RESULTS.md').exists(): files.append(root/'RESULTS.md')
elif kind=='data':
    files += list((root/'data/processed').glob('*.csv'))
    files += list((root/'data/raw').glob('*-first10000.*'))
elif kind=='arrays':
    files += list((root/'results/main').glob('*/*/*/*.npy'))
    files += list((root/'results/main').glob('*/*/generated.csv'))
if len(files)>1000 or sum(p.stat().st_size for p in files)>32*1024*1024:
    raise ValueError('snapshot exceeds 1000 files / 32 MiB uncompressed cap')
folder=root/'snapshots'
folder.mkdir(exist_ok=True)
path=folder/(kind+'-'+str(time.time_ns())+'.tgz')
with tarfile.open(path,'w:gz') as tar:
    for p in sorted(set(files)): tar.add(p,arcname=str(p.relative_to(root)),recursive=False)
content=path.read_bytes()
print(json.dumps({'path':str(path),'sha256':hashlib.sha256(content).hexdigest(),'size':len(content),'files':len(files)}))
'''.replace('kind=KIND','kind='+repr(a.kind))
    transfer_state=Path(tempfile.gettempdir())/f'diffgen-{a.kind}-transfer.json'
    info=None
    if transfer_state.exists():
        prior=json.loads(transfer_state.read_text())
        prior_path=Path(tempfile.gettempdir())/f'diffgen-{a.kind}-{prior["sha256"][:12]}.tgz.part'
        if prior_path.exists() and prior_path.stat().st_size<=prior['size']:
            info=prior
            print('Resuming immutable remote snapshot',flush=True)
    if info is None:
        info=json.loads(remote(code))
        transfer_state.write_text(json.dumps(info))
    print('Snapshot',info,flush=True)
    if info['size']>16*1024*1024:
        raise ValueError('compressed snapshot exceeds 16MiB')
    path=Path(tempfile.gettempdir())/f'diffgen-{a.kind}-{info["sha256"][:12]}.tgz.part'
    offset=path.stat().st_size if path.exists() else 0
    max_chunks=(info['size']+a.chunk_bytes-1)//a.chunk_bytes
    print(f'Maximum {max_chunks} transfer chunks, {info["size"]} bytes; <=110 seconds per SSH process.',flush=True)
    while offset<info['size']:
        count=min(a.chunk_bytes,info['size']-offset)
        download_chunk(info,path,offset,count)
        offset=path.stat().st_size
        print(f'Pulled {offset}/{info["size"]}',flush=True)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    if digest!=info['sha256']:
        raise ValueError('snapshot SHA256 mismatch')
    with tarfile.open(path,'r:gz') as tar:
        for member in tar:
            dest=(ROOT/member.name).resolve()
            if not dest.is_relative_to(ROOT) or not member.isfile() or 'private' in dest.parts:
                raise ValueError(f'unsafe snapshot member {member.name}')
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as source,dest.open('wb') as target:
                target.write(source.read())
    print(f'Verified and extracted {a.kind} snapshot SHA256={digest}',flush=True)
    transfer_state.unlink(missing_ok=True)


if __name__=='__main__': main()

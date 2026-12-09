#!/usr/bin/env python3
"""Bounded file-only O_DIRECT preflight on the two inventoried host disks."""
import json
import mmap
import os
import argparse
from pathlib import Path
import sys
import time
import uuid
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ssd-root',type=Path,default=Path('/mnt/c/Users/Public/DiffGen-reproduction-io'))
    parser.add_argument('--backend-root',type=Path,default=Path('/mnt/f/DiffGen-reproduction-io'))
    args=parser.parse_args()
    inventory=json.loads((ROOT/'evidence/storage-inventory.json').read_text())
    physical=inventory['windows']['physical_disks']
    assert any(d['DeviceId']=='0' and d['MediaType']=='SSD' for d in physical)
    parts=inventory['windows']['partitions']
    assert any(p['DiskNumber']==0 and p['DriveLetter']=='C' for p in parts)
    assert any(p['DiskNumber']==1 and p['DriveLetter']=='F' for p in parts)
    tag='preflight-'+uuid.uuid4().hex
    cases=[]
    for role,base in [('ssd',args.ssd_root),('usb_backend',args.backend_root)]:
        folder=base/tag
        path=folder/'owned-test-block.bin'
        result={'role':role,'path':str(path),'block_bytes':4096,'direct_io':False}
        fd=None
        created=False
        with mmap.mmap(-1,4096) as block:
            expected=(b'DiffGen file-only direct IO preflight\n'*128)[:4096].ljust(4096,b'\0')
            try:
                ancestor=base
                while not ancestor.exists():ancestor=ancestor.parent
                mounted=json.loads(subprocess.check_output(['findmnt','--json','--target',str(ancestor)],timeout=10))['filesystems'][0]
                expected_drive='C:' if role=='ssd' else 'F:'
                if mounted['source'].replace('\\','').upper()!=expected_drive:
                    raise RuntimeError(f'Expected host {expected_drive}, got {mounted["source"]}; refusing a mislabeled filesystem')
                result['mount_source']=mounted['source']
                folder.mkdir(parents=True,exist_ok=False)
                created=True
                fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_RDWR|os.O_DIRECT,0o600)
                block[:]=expected
                start=time.perf_counter()
                assert os.pwrite(fd,block,0)==4096
                os.fsync(fd)
                write_seconds=time.perf_counter()-start
                block[:]=b'\0'*4096
                start=time.perf_counter()
                assert os.preadv(fd,[block],0)==4096
                read_seconds=time.perf_counter()-start
                assert block[:]==expected
                result.update(direct_io=True,read_seconds=read_seconds,write_and_fsync_seconds=write_seconds)
            except (OSError,RuntimeError) as error:
                result.update(errno=getattr(error,'errno',None),error=str(error))
            finally:
                if fd is not None:os.close(fd)
                if created:
                    if path.exists():path.unlink()
                    folder.rmdir()
        cases.append(result)
    output={'cases':cases,'case_count':2,'total_read_write_bytes':16384,
            'all_direct_io_passed':all(c['direct_io'] for c in cases),
            'scope':'File operations only on confirmed C: SSD and F: USB external disk. O_DIRECT avoids the WSL page cache; host-side buffering still requires validation before labeling a physical-media latency result. USB rotation type is unconfirmed.'}
    save_json(ROOT/'evidence/direct-io-preflight.json',output)
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()

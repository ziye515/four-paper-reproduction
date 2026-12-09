#!/usr/bin/env python3
"""Six bounded file-I/O cases before any full latency campaign."""
import csv
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json
from process_guard import terminate_tree


def invoke(command,seconds=25):
    child=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True)
    try:out,err=child.communicate(timeout=seconds)
    except subprocess.TimeoutExpired:
        remaining=terminate_tree(child.pid);child.communicate()
        raise RuntimeError(f'IO verification worker timed out; remaining={remaining}')
    if child.returncode:raise RuntimeError(err.decode(errors='replace')[-3000:]+out.decode(errors='replace')[-1000:])
    return out.decode('utf-8-sig',errors='replace')


def disk_counters():
    script="$j=Start-Job -ScriptBlock {Get-CimInstance Win32_PerfRawData_PerfDisk_PhysicalDisk | Select-Object Name,DiskReadsPersec,DiskReadBytesPersec | ConvertTo-Json -Compress}; if (Wait-Job $j -Timeout 12) {Receive-Job $j} else {Stop-Job $j; Write-Output 'TIMEOUT'}; Remove-Job $j"
    try:
        value=json.loads(invoke(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoLogo','-NoProfile','-NonInteractive','-Command',script]))
        return {'values':value if isinstance(value,list) else [value]}
    except Exception as error:return {'error':str(error)}


def main():
    output=ROOT/'results/physical/smoke'
    output.mkdir(parents=True,exist_ok=True)
    record={'passed':False,'case_limit':6,'requests_per_case':128,'physical_latency_experiment_complete':False}
    try:
        recovery=json.loads((ROOT/'evidence/drvfs-recovery.json').read_text())
        direct=json.loads((ROOT/'evidence/direct-io-preflight.json').read_text())
        if not recovery['mounted'] or not direct['all_direct_io_passed']:
            raise RuntimeError('Both inventoried host filesystems must pass the direct-I/O preflight first')
        fast=Path('/mnt/c/Users/Public/DiffGen-reproduction-io')
        slow=Path(recovery['target'])/'DiffGen-reproduction-io'
        for folder,drive in [(fast,'C:'),(slow,'F:')]:
            folder.mkdir(parents=True,exist_ok=True)
            mounted=json.loads(invoke(['findmnt','--json','--target',str(folder)],10))['filesystems'][0]
            if mounted['source'].replace('\\','').upper()!=drive:raise RuntimeError('Inventoried drive mapping changed')
        keys=[(i%32 if i%4==0 else (i//4)%8)*4096 for i in range(128)]
        offsets=output/'offsets.txt'
        offsets.write_text(''.join(str(k)+'\n' for k in keys))
        trace=output/'mapped.csv'
        with trace.open('w') as file:
            writer=csv.writer(file,lineterminator='\n');writer.writerow(['Timestamp','ID','Size'])
            writer.writerows((i,k,4096) for i,k in enumerate(keys))
        with tempfile.TemporaryDirectory(prefix='cache-smoke-',dir=fast) as fast_name, tempfile.TemporaryDirectory(prefix='backend-smoke-',dir=slow) as slow_name:
            fast_dir,slow_dir=Path(fast_name),Path(slow_name)
            for folder in [fast_dir,slow_dir]:(folder/'.diffgen-owned').write_text('DiffGen disposable file-I/O smoke test\n')
            backend=slow_dir/'disk.bin'
            with backend.open('xb') as file:
                for i in range(32):file.write(struct.pack('q',i*4096)+bytes(4096-8))
                file.flush();os.fsync(file.fileno())
            record['disk_counters_before']=disk_counters()
            results=[]
            for policy in ['FIFO','LRU','LFU','2Q','LIRS','TinyLFU']:
                cache=fast_dir/(policy+'.bin')
                with cache.open('xb') as file:file.truncate(10*4096)
                chunks=[]
                for first,last in [(0,64),(64,128)]:
                    path=output/f'{policy}-{first}.csv'
                    invoke([str(ROOT/'build/cache_replay_io'),str(offsets),str(cache),str(slow_dir),policy,'10',str(first),str(last),str(path)])
                    chunks.extend(list(csv.DictReader(path.open())))
                assert len(chunks)==128 and [int(r['request']) for r in chunks]==list(range(128))
                expected=json.loads(invoke([str(ROOT/'build/cache_replay'),str(trace),'10',policy]))
                hits=sum(int(r['hit']) for r in chunks)
                assert hits==expected['hits'],(policy,hits,expected['hits'])
                assert all(int(r['latency_ns'])>0 for r in chunks)
                results.append({'policy':policy,'requests':128,'hits':hits,'matched_logical_reference':True,
                    'mean_measured_request_ms':sum(int(r['latency_ns']) for r in chunks)/128/1e6})
                cache.unlink()
            time.sleep(1.1)
            record['disk_counters_after']=disk_counters()
            record.update(passed=True,cases=results,total_measured_requests=768,
                backend_reads_expected=sum(r['requests']-r['hits'] for r in results),
                all_read_signatures_verified=True,owned_data_files_removed_on_exit=True)
        record['scope']='Six 128-request fixtures only. Original CacheSim policy/I/O headers, 4 KiB read-only object requests, capacity 10. LIRS wrapper binds the configured capacity; timings use raw monotonic nanoseconds instead of the upstream 0.1-scaled summary. Prefix state and resident block data are reconstructed outside measured chunks. Host physical-disk counters are supporting evidence, not isolation from other host I/O.'
    except Exception as error:
        record['error']=str(error)
    save_json(output/'result.json',record)
    print(json.dumps(record,indent=2))
    if not record['passed']:raise SystemExit(1)


if __name__=='__main__':main()

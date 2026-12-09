#!/usr/bin/env python3
"""One explicitly authorized large Baleen TRAGEN run, bounded to 30 minutes."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from process_guard import terminate_tree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json


def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


if len(sys.argv)>1 and sys.argv[1]=='--launch':
    status=ROOT/'logs/large-tragen-status.json'
    if status.exists():
        d=json.loads(status.read_text())
        proc=Path(f'/proc/{d.get("supervisor_pid",0)}/cmdline')
        if proc.exists() and 'large_tragen_job.py' in proc.read_bytes().decode(errors='replace'):
            raise SystemExit('Authorized TRAGEN job already live')
        if d.get('state')=='complete':
            raise SystemExit('Authorized TRAGEN job already completed; do not duplicate it')
        if d.get('state') in ['failed','timeout']:
            raise SystemExit('Authorized TRAGEN attempt is terminal. Inspect its cause before proposing another large run.')
    with (ROOT/'logs/large-tragen-supervisor.log').open('a') as log:
        p=subprocess.Popen([sys.executable,__file__],cwd=ROOT,stdin=subprocess.DEVNULL,
                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    print('Started authorized TRAGEN supervisor PID',p.pid,flush=True)
    sys.exit(0)

os.chdir(ROOT)
env=os.environ.copy()
env.update(PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
state={'supervisor_pid':os.getpid(),'state':'running','started':now(),'limit_seconds':1800,
       'memory_limit_GiB':6,'dataset':'baleen','method':'TRAGEN','presampled_objects':70000000,
       'authorization':'Human explicitly approved this 70M-object / 6GiB / 30-minute run on 2026-10-29.'}
save_json(ROOT/'evidence/tragen-resource-authorization.json',state)
with (ROOT/'logs/large-tragen.log').open('a') as log:
    cmd=[str(ROOT/'env/bin/python'),'scripts/run_staged_original.py','--method','TRAGEN','--dataset','baleen']
    child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    state['pid']=child.pid
    save_json(ROOT/'logs/large-tragen-status.json',state)
    try:
        rc=child.wait(timeout=1800)
    except (subprocess.TimeoutExpired,KeyboardInterrupt):
        state['remaining_descendants']=terminate_tree(child.pid)
        child.wait()
        rc=124
state.update(returncode=rc,state='complete' if rc==0 else ('timeout' if rc==124 else 'failed'),finished=now())
save_json(ROOT/'logs/large-tragen-status.json',state)
print(state,flush=True)

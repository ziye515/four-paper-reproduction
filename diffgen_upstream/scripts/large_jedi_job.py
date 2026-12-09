#!/usr/bin/env python3
"""Run the staged Baleen JEDI only after an explicit human budget decision."""
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from process_guard import terminate_tree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def main():
    authorization=ROOT/'evidence/jedi-resource-authorization.json'
    if not authorization.exists():raise SystemExit('No explicit human approval record for the JEDI resource exception')
    approved=json.loads(authorization.read_text())
    assert approved['dataset']=='baleen' and approved['method']=='JEDI'
    assert approved['presampled_objects']==20000000 and approved['mixing_steps']==10000000
    assert approved['memory_limit_GiB']==6 and approved['limit_seconds']==3600 and approved['human_approved'] is True
    status=ROOT/'logs/large-jedi-status.json'
    if '--launch' in sys.argv:
        if status.exists():
            old=json.loads(status.read_text())
            proc=Path(f'/proc/{old.get("supervisor_pid",0)}/cmdline')
            if proc.exists() and 'large_jedi_job.py' in proc.read_bytes().decode(errors='replace'):
                raise SystemExit('JEDI supervisor is already live')
            if old.get('state') in ['complete','failed','timeout']:
                raise SystemExit('The authorized JEDI attempt is terminal; inspect it before any new large run')
        with (ROOT/'logs/large-jedi-supervisor.log').open('a') as log:
            child=subprocess.Popen([sys.executable,__file__],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print('Started approved JEDI supervisor PID',child.pid,flush=True)
        return
    state={'supervisor_pid':os.getpid(),'state':'running','started':now(),**approved}
    env=os.environ.copy()
    env.update(PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    with (ROOT/'logs/large-jedi.log').open('a') as log:
        command=[str(ROOT/'env/bin/python'),'scripts/run_staged_original.py','--method','JEDI','--dataset','baleen','--cpu-seconds','3600','--max-presampled-objects','20000000']
        child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        state['pid']=child.pid
        save_json(status,state)
        try:rc=child.wait(timeout=3600)
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            state['remaining_descendants']=terminate_tree(child.pid)
            child.wait();rc=124
    state.update(returncode=rc,state='complete' if rc==0 else ('timeout' if rc==124 else 'failed'),finished=now())
    save_json(status,state)
    print(json.dumps(state),flush=True)


if __name__=='__main__':main()

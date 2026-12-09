#!/usr/bin/env python3
"""Preregister, probe and run a consistent coordinate profile on all datasets."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import FIELDS,save_json,sha256
from original_baselines import coordinate_spec
from process_guard import terminate_tree

DATASETS=['baleen','rocksdb','systor']
METHODS=['TRAGEN','JEDI']


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def plan():
    cases=[]
    for ds in DATASETS:
        source=ROOT/f'data/processed/{ds}.csv'
        frame=pd.read_csv(source)
        if len(frame)!=10000 or list(frame)!=FIELDS:raise ValueError('Frozen 10k input required')
        spec=coordinate_spec(frame)
        for method in METHODS:
            cases.append({'dataset':ds,'method':method,'processed_sha256':sha256(source),'coordinates':spec,
                'initial_objects':70000000 if method=='TRAGEN' else 20000000,
                'mixing_steps':0 if method=='TRAGEN' else 10000000,
                'memory_limit_GiB':6,'wall_seconds':1800 if method=='TRAGEN' else 3600})
    result={'protocol':'scale_adapted_coordinates_v1','cases':cases,'records_per_case':10000,
        'total_initial_objects':sum(c['initial_objects'] for c in cases),
        'total_mixing_steps':sum(c['mixing_steps'] for c in cases),
        'maximum_sequential_generation_seconds':sum(c['wall_seconds'] for c in cases),
        'source_modified':False,'author_protocol_equivalence':False,
        'scope':'All three frozen inputs, same data-derived unit rule. This changes effective upstream warmup/bin/capacity scales. Preserve default runs separately; do not label this the author protocol.'}
    path=ROOT/'configs/scale-adapted-plan.json'
    if path.exists() and json.loads(path.read_text())!=result:raise ValueError('Registered input/unit plan changed')
    save_json(path,result)
    return result


def live_cache():
    path=ROOT/'logs/full-cache-status.json'
    if not path.exists():return None
    state=json.loads(path.read_text());pid=state.get('supervisor_pid')
    cmd=Path('/proc')/str(pid)/'cmdline'
    if cmd.exists() and b'full_cache_campaign.py' in cmd.read_bytes():return pid
    return None


def worker(command,limit,log):
    environment=os.environ.copy()
    environment.update(PYTHONPATH=str(ROOT/'src'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
    with log.open('a') as output:
        child=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        try:return child.wait(timeout=limit)
        except (subprocess.TimeoutExpired,KeyboardInterrupt) as error:
            remaining=terminate_tree(child.pid);child.wait()
            if remaining:raise RuntimeError(f'Surviving experiment descendants: {remaining}')
            if isinstance(error,KeyboardInterrupt):raise
            return 124


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['plan','modeler-preflight','run'])
    parser.add_argument('--launch',action='store_true')
    parser.add_argument('--local-python',action='store_true')
    args=parser.parse_args()
    registered=plan()
    if args.action=='plan':print(json.dumps(registered,indent=2));return
    python=sys.executable if args.local_python else str(ROOT/'env/bin/python')
    if args.local_python and args.action!='modeler-preflight':raise ValueError('Only a modeler preview may run locally')
    if args.action=='run':
        approved=json.loads((ROOT/'evidence/task-resource-authorization.json').read_text())
        if not approved['human_approved'] or not approved['human_message']:raise ValueError('Task authorization missing')
    status=ROOT/'logs/scale-adapted-status.json'
    if args.launch:
        if status.exists():
            previous=json.loads(status.read_text());proc=Path('/proc')/str(previous.get('supervisor_pid'))/'cmdline'
            if proc.exists() and b'scale_adapted_campaign.py' in proc.read_bytes():raise SystemExit('Scale-adapted campaign is already live')
        with (ROOT/'logs/scale-adapted-supervisor.log').open('a') as log:
            child=subprocess.Popen([python,str(ROOT/'scripts/bounded.py'),'--seconds','32400','--',python,__file__,'run'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print('Started scale-adapted campaign wrapper PID',child.pid,flush=True);return
    lock=(ROOT/'logs/scale-adapted.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'supervisor_pid':os.getpid(),'started':now(),'state':'running','tasks':[],
        'action':args.action,'execution_platform':sys.platform,'plan_sha256':sha256(ROOT/'configs/scale-adapted-plan.json')}
    if args.action=='run':
        waited=time.monotonic()
        while live_cache():
            state.update(state='waiting_for_cache',cache_supervisor_pid=live_cache())
            save_json(status,state)
            if time.monotonic()-waited>14400:raise RuntimeError('Cache wait exceeded four hours')
            time.sleep(10)
        state['state']='running'
    for case in registered['cases']:
        ds,method=case['dataset'],case['method']
        base=ROOT/f'results/scale-adapted/original/{ds}/{method}'
        commands=[('modeler',[python,'scripts/original_baselines.py','--dataset',ds,'--method',method,'--scale-adapted','--python-executable',python],120)]
        if args.action=='run':
            stage=[python,'scripts/stage_original_generation.py','--dataset',ds,'--method',method,'--scale-adapted']
            if method=='JEDI':stage+=['--clock-rate','1']
            commands += [('stage',stage,120),('generate',[python,'scripts/run_staged_original.py','--dataset',ds,'--method',method,'--scale-adapted',
                '--cpu-seconds',str(case['wall_seconds']),'--max-presampled-objects',str(case['initial_objects'])],case['wall_seconds'])]
        for phase,command,limit in commands:
            done=base/({'modeler':'modeler-result.json','stage':'generation-readiness.json','generate':'generation-result.json'}[phase])
            if done.exists():
                value=json.loads(done.read_text())
                if ((phase=='modeler' and value.get('returncode')==0 and value.get('coordinate_spec')==case['coordinates']
                     and value.get('processed_source_sha256')==case['processed_sha256'] and value.get('execution_platform')==sys.platform)
                    or (phase=='stage' and value.get('ready') and value.get('coordinate_spec')==case['coordinates']
                        and value.get('modeler_result_sha256')==sha256(base/'modeler-result.json'))
                    or (phase=='generate' and value.get('output_records')==10000
                        and value.get('readiness')==json.loads((base/'generation-readiness.json').read_text()))):
                    continue
            task={'dataset':ds,'method':method,'phase':phase,'started':now(),'limit_seconds':limit,'state':'running'}
            state['tasks'].append(task);save_json(status,state)
            print('START',ds,method,phase,flush=True)
            rc=worker(command,limit,ROOT/f'logs/scale-{ds}-{method}-{phase}.log')
            if rc==0 and phase=='stage' and not json.loads(done.read_text())['ready']:rc=1
            task.update(state='complete' if rc==0 else 'failed',returncode=rc,finished=now());save_json(status,state)
            if rc:break
    state.update(state='complete' if all(t['state']=='complete' for t in state['tasks']) else 'incomplete',finished=now())
    save_json(status,state)
    print(json.dumps(state,indent=2),flush=True)


if __name__=='__main__':
    def cancelled(_signum,_frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,cancelled)
    main()

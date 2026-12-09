#!/usr/bin/env python3
"""Execute a preflighted official generator after human resource approval.

This script does not itself grant approval. Before invoking it the operator
must obtain authorization for >1M pre-sampled objects and a >120s timeout.
No call to this script is included in the default experiment supervisor.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import random
import resource
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import config, save_json, sha256
from diffgen.metrics import metrics,unequal_metrics

p=argparse.ArgumentParser()
p.add_argument('--method',required=True,choices=['TRAGEN','JEDI'])
p.add_argument('--dataset',required=True,choices=['baleen','rocksdb','systor'])
p.add_argument('--cpu-seconds',type=int,default=1800)
p.add_argument('--max-presampled-objects',type=int)
p.add_argument('--length',type=int,choices=[5000,10000,15000,20000,25000],default=10000)
p.add_argument('--scale-adapted',action='store_true')
p.add_argument('--independent-length',action='store_true',help='Isolated length-specific timing/output; never overwrite canonical prefixes')
p.add_argument('--stage-only',action='store_true',help='Prepare an independent length folder without generating any objects')
a=p.parse_args()
if not a.independent_length and a.length not in [10000,25000]:
    p.error('5k/15k/20k require --independent-length')
if a.stage_only and not a.independent_length:p.error('--stage-only requires --independent-length')
base_root='results/scale-adapted/original' if a.scale_adapted else 'results/original'
base=ROOT/f'{base_root}/{a.dataset}/{a.method}'
ready=json.loads((base/'generation-readiness.json').read_text())
if not ready['ready']:
    raise SystemExit('Preflight failed: '+ready.get('blocker','unknown'))
resource.setrlimit(resource.RLIMIT_AS,(6*1024**3,6*1024**3))
if not 1<=a.cpu_seconds<=3600:raise ValueError('CPU limit outside staged budgets')
resource.setrlimit(resource.RLIMIT_CPU,(a.cpu_seconds,a.cpu_seconds))
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
work=ROOT/ready['staged_directory']
if a.length!=10000 or a.independent_length:
    if a.scale_adapted:raise SystemExit('Scale-adapted profile currently requires the complete 10k main workload')
    target_base=(ROOT/f'results/sweeps/upstream-independent-length/{a.dataset}/{a.method}/{a.length}'
                 if a.independent_length else ROOT/f'results/sweeps/upstream-length/{a.dataset}/{a.method}')
    if (target_base/'generation-result.json').exists():
        raise SystemExit('The long upstream output already exists; do not repeat its large initialization')
    staged=target_base/'generation'
    staged.mkdir(parents=True,exist_ok=True)
    for source in work.glob('*.py'):
        shutil.copy2(source,staged/source.name)
    shutil.copytree(work/'FOOTPRINT_DESCRIPTORS',staged/'FOOTPRINT_DESCRIPTORS',dirs_exist_ok=True)
    (staged/'OUTPUT').mkdir(exist_ok=True)
    ready={**ready,'staged_directory':str(staged.relative_to(ROOT)),'requested_output_records':a.length}
    work=staged
if a.stage_only:
    save_json(target_base/'staging-only.json',{'dataset':a.dataset,'method':a.method,'length':a.length,
        'large_sampling_started':False,'readiness':ready,'scope':'File preparation only; no generation/timing result.'})
    print('Independent length staged without sampling:',a.dataset,a.method,a.length,flush=True)
    sys.exit(0)
os.chdir(work)
sys.path.insert(0,str(work))
random.seed(2026)
np.random.seed(2026)
args=SimpleNamespace(traffic_classes=a.dataset,traffic_ratio=str(ready['request_rate']),
                     req_rate=ready.get('generator_request_rate',ready['request_rate']),length=str(a.length),hitrate_type='rhr')
mixer_module=importlib.import_module('traffic_mixer' if a.method=='TRAGEN' else 'popularity_traffic_mixer')
generator_module=importlib.import_module('trace_generator' if a.method=='TRAGEN' else 'popularity_trace_generator')
mixer=mixer_module.TrafficMixer(args)
generator=generator_module.TraceGenerator(mixer,args)
budget_counts={}
if a.method=='JEDI':
    if a.max_presampled_objects!=20000000:
        raise SystemExit('JEDI requires an explicitly approved 20M-object cap; no uncapped refill is allowed')
    budget_counts={'popularity_draws':0,'conditional_size_draws':0,'maximum_each':a.max_presampled_objects}
    def guarded(original,bucket,many):
        def call(*args,**kwargs):
            count=int(args[0]) if many else 1
            if budget_counts[bucket]+count>a.max_presampled_objects:
                raise RuntimeError('Approved JEDI object budget exhausted before an additional pool refill')
            budget_counts[bucket]+=count
            return original(*args,**kwargs)
        return call
    for distribution in generator.popularity_dsts.values():
        distribution.sample_keys=guarded(distribution.sample_keys,'popularity_draws',True)
    for distribution in generator.popularity_sz_dsts.values():
        distribution.sample=guarded(distribution.sample,'conditional_size_draws',False)
elif a.length!=10000 or a.scale_adapted or a.independent_length:
    if a.max_presampled_objects!=70000000:
        raise SystemExit('Long TRAGEN requires an explicitly approved 70M-object cap')
    budget_counts={'popularity_draws':0,'size_draws':0,'maximum_each':a.max_presampled_objects}
    def limited(original,bucket):
        def call(*args,**kwargs):
            count=int(args[0])
            if budget_counts[bucket]+count>a.max_presampled_objects:
                raise RuntimeError('Approved TRAGEN object budget exhausted before an additional pool refill')
            budget_counts[bucket]+=count
            return original(*args,**kwargs)
        return call
    for distribution in generator.popularity_dsts.values():
        distribution.sample_keys=limited(distribution.sample_keys,'popularity_draws')
    for distribution in generator.sz_dsts.values():
        distribution.sample_keys=limited(distribution.sample_keys,'size_draws')
before_outputs={str(p):p.stat().st_mtime_ns for p in (work/'OUTPUT').glob('*/gen_sequence.txt')}
start=time.perf_counter()
generator.generate()  # The upstream method, with its original pool/mixing counts.
seconds=time.perf_counter()-start
outputs=sorted((work/'OUTPUT').glob('*/gen_sequence.txt'),key=lambda p:p.stat().st_mtime)
if not outputs: raise RuntimeError('no original generated trace')
if a.independent_length and before_outputs.get(str(outputs[-1]))==outputs[-1].stat().st_mtime_ns:
    raise RuntimeError('Independent generator did not write a fresh output; no timing result will be reused')
frame=pd.read_csv(outputs[-1],header=None,names=['Timestamp','ID','Size'])
if len(frame)<a.length: raise RuntimeError(f'original generator returned only {len(frame)} records')
discarded=len(frame)-a.length
frame=frame.iloc[:a.length].copy()  # Original TRAGEN loop has an inclusive end.
reference_path=ROOT/f'data/processed/{a.dataset}.csv'
reference=pd.read_csv(reference_path)
if 'timestamp_scale_seconds' in ready:
    origin=ready.get('coordinate_spec',{}).get('origin_seconds',reference.Timestamp.iloc[0])
    frame.Timestamp=(frame.Timestamp-frame.Timestamp.iloc[0])*ready['timestamp_scale_seconds']+origin
else:
    frame.Timestamp+=reference.Timestamp.iloc[0]
frame.Size*=ready.get('size_scale_bytes',1000)
if a.independent_length:
    frame.to_csv(target_base/'generated.csv',index=False)
    canonical=ROOT/f'results/sweeps/length/{a.method}/{a.length}'
    compared=[];cases=[]
    for field in ['Timestamp','ID','Size']:
        y=frame[field].to_numpy(dtype=float);np.save(target_base/(field+'.npy'),y)
        existing=canonical/(field+'.npy')
        compared.append({'field':field,'canonical_exists':existing.exists(),
            'bitwise_equal_to_canonical':bool(np.array_equal(y,np.load(existing))) if existing.exists() else None})
        cases.append({'field':field,'metrics':unequal_metrics(reference[field].to_numpy(dtype=float),y)})
    save_json(target_base/'generation-result.json',{'completed':True,'dataset':a.dataset,'method':a.method,
        'length':a.length,'output_records':len(frame),'input_sha256':sha256(reference_path),
        'source_modified':False,'resource_counter':budget_counts,'generation_seconds':seconds,
        'readiness':ready,'source_output':str(outputs[-1].relative_to(ROOT)),
        'source_output_sha256':sha256(outputs[-1]),'converted_output_sha256':sha256(target_base/'generated.csv'),
        'discarded_final_records':discarded,'canonical_comparison':compared,'cases':cases,
        'scope':'Independent upstream initialization, mixing and generation at this requested length; '
                'canonical prefix outputs are preserved. Timing belongs to this actual output only.'})
    print('Independent length complete:',a.method,a.length,seconds,flush=True)
    sys.exit(0)
if a.length!=10000:
    frame.to_csv(target_base/'generated.csv',index=False)
    source=str((target_base/'generated.csv').relative_to(ROOT))
    source_hash=sha256(target_base/'generated.csv')
    for length in [15000,20000,25000]:
        folder=ROOT/f'results/sweeps/length/{a.method}/{length}'
        folder.mkdir(parents=True,exist_ok=True)
        subset=frame.iloc[:length]
        subset.to_csv(folder/'generated.csv',index=False)
        cases=[]
        for field in ['Timestamp','ID','Size']:
            values=subset[field].to_numpy(dtype=float)
            np.save(folder/(field+'.npy'),values)
            info={'generation_seconds':seconds/3 if length==a.length else None,
                  'output_reused':True,'source':source,'source_sha256':source_hash,
                  'joint_generation_records':a.length,'joint_generation_seconds':seconds,
                  'timing_note':'Derived from one original 25k joint generation. Only 25k has measured total time, allocated equally across fields; shorter prefixes have no separate timing trial.'}
            cases.append({'method':a.method,'length':length,'field':field,
                          'route':{'route':'upstream_generator'},'generator':info,
                          'metrics':unequal_metrics(reference[field].to_numpy(dtype=float),values),
                          'input_sha256':sha256(reference_path)})
        save_json(folder/'result.json',{'method':a.method,'length':length,'completed':True,'cases':cases})
    save_json(target_base/'generation-result.json',{'dataset':a.dataset,'method':a.method,
        'source_modified':False,'resource_counter':budget_counts,'generation_seconds':seconds,
        'output_records':a.length,'discarded_final_records':discarded,'readiness':ready,
        'source_output':str(outputs[-1].relative_to(ROOT)),
        'converted_output':source,'converted_output_sha256':source_hash,
        'scope':'One separately approved 25k upstream run in an isolated staging directory; existing 10k artifacts preserved.'})
    print('Original long generation complete:',a.dataset,a.method,seconds,flush=True)
    sys.exit(0)
target_root='results/scale-adapted/main' if a.scale_adapted else 'results/main'
target=ROOT/f'{target_root}/{a.dataset}/{a.method}'
target.mkdir(parents=True,exist_ok=True)
frame.to_csv(target/'generated.csv',index=False)
for field in ['Timestamp','ID','Size']:
    folder=target/field
    folder.mkdir(exist_ok=True)
    array=frame[field].to_numpy(dtype=float)
    np.save(folder/'generated.npy',array)
    save_json(folder/'result.json',{'dataset':a.dataset,'method':a.method,'field':field,
        'seed':2026,'config':config(),'input_sha256':sha256(reference_path),'classify_seconds':None,
        'route':{'route':'unmodified_upstream_generator','coordinate_spec':ready.get('coordinate_spec')},'model':{'kind':'upstream_'+a.method,
        'train_seconds':ready.get('modeler_seconds',0)/3 if a.scale_adapted else None,'generation_seconds':seconds/3,
        'timing_note':'joint three-field generation wall time allocated equally for aggregation; see total in run metadata'},
        'metrics':metrics(reference[field],array),'completed':True})
save_json(base/'generation-result.json',{'dataset':a.dataset,'method':a.method,'source_modified':False,
    'resource_counter':budget_counts,
    'generation_seconds':seconds,'output_records':10000,'discarded_final_records':discarded,
    'readiness':ready,'source_output':str(outputs[-1].relative_to(ROOT)),
    'postprocessing':'keep first 10000 if upstream inclusive loop produces an extra record; restore declared clock/size units and origin only',
    'id_note':'new synthetic object labels from the original algorithm; no numeric relabeling to favor pointwise ID errors'})
print('Original generation complete:',a.dataset,a.method,seconds,flush=True)

#!/usr/bin/env python3
"""Stage official generation input and preflight without large initialization."""
import argparse
import gzip
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import save_json,sha256

p=argparse.ArgumentParser()
p.add_argument('--method',required=True,choices=['TRAGEN','JEDI'])
p.add_argument('--dataset',required=True,choices=['baleen','rocksdb','systor'])
p.add_argument('--clock-rate',type=float,help='Optional supported upstream requested output rate; record inverse clock-unit conversion for JEDI')
p.add_argument('--scale-adapted',action='store_true')
a=p.parse_args()
base_root='results/scale-adapted/original' if a.scale_adapted else 'results/original'
base=ROOT/f'{base_root}/{a.dataset}/{a.method}'
modeler=json.loads((base/'modeler-result.json').read_text())
result={'dataset':a.dataset,'method':a.method,'ready':False,'source_modified':False,
        'modeler_result_sha256':sha256(base/'modeler-result.json'),
        'pre_sampled_objects':70000000 if a.method=='TRAGEN' else 20000000,
        'mixing_steps':0 if a.method=='TRAGEN' else 10000000,
        'requested_output_records':10000,'modeler_returncode':modeler['returncode']}
if a.scale_adapted:
    result['coordinate_spec']=modeler['coordinate_spec']
    result['size_scale_bytes']=modeler['coordinate_spec']['size_unit_bytes']
    result['timestamp_scale_seconds']=modeler['coordinate_spec']['tick_seconds']
if modeler['returncode']:
    result['blocker']='official modeler did not produce descriptors for this 10k prefix; see its log'
else:
    work=base/'generation'
    work.mkdir(exist_ok=True)
    upstream=ROOT/'third_party'/('Tragen' if a.method=='TRAGEN' else 'Jedi')
    for source in upstream.glob('*.py'):
        shutil.copy2(source,work/source.name)
    if not (work/'parser.py').exists():
        (work/'parser.py').write_text('"""Unused Python 3.9 stdlib parser import compatibility shim."""\n')
    dstdir=work/f'FOOTPRINT_DESCRIPTORS/{a.dataset}'
    dstdir.mkdir(parents=True,exist_ok=True)
    for source in (base/'descriptors').glob('*.txt'):
        shutil.copy2(source,dstdir/source.name)
    fdfile=dstdir/('fd.txt' if a.method=='TRAGEN' else 'pfd.txt')
    header=fdfile.open().readline().split()
    n,byte_total,start,end,misses,miss_bytes=map(float,header)
    rate=n/(end-start)
    byte_rate=byte_total/(end-start)
    tick=modeler.get('coordinate_spec',{}).get('tick_seconds',1.) if modeler.get('coordinate_spec') else 1.
    result.update(descriptor_records=int(n),descriptor_duration_units=end-start,
        descriptor_duration_seconds=(end-start)*tick,request_rate=rate,request_rate_per_second=rate/tick,
        modeler_seconds=modeler['seconds'])
    (work/'FOOTPRINT_DESCRIPTORS/available_fds.txt').write_text(f'1,{a.dataset},DiffGen official prefix,{byte_rate/1e6},{rate},Storage\n')
    if a.method=='JEDI':
        with (dstdir/'pfd.txt').open('rb') as source,gzip.open(dstdir/'pfd.txt.gz','wb') as dst:
            shutil.copyfileobj(source,dst)
    (work/'OUTPUT').mkdir(exist_ok=True)
    clock_rate=rate if a.clock_rate is None else a.clock_rate
    if clock_rate<=0:raise ValueError('requested clock rate must be positive')
    if a.clock_rate is not None and a.method!='JEDI':raise ValueError('clock conversion is staged only for JEDI')
    args=SimpleNamespace(traffic_classes=a.dataset,traffic_ratio=str(rate),req_rate=clock_rate,length='10000',hitrate_type='rhr')
    result['generator_request_rate']=clock_rate
    if a.clock_rate is not None:
        unit=modeler['coordinate_spec']['tick_seconds'] if a.scale_adapted else 1.
        result.update(timestamp_scale_seconds=int(clock_rate)/rate*unit,
            timestamp_mapping='upstream requested-rate CLI clock; subtract first generated timestamp and multiply by int(requested_rate)/descriptor_request_rate times the declared input tick in seconds, then restore reference origin. Footprint/popularity distributions and generator source unchanged.')
    os.chdir(work)
    sys.path.insert(0,str(work))
    try:
        mixer_module=importlib.import_module('traffic_mixer' if a.method=='TRAGEN' else 'popularity_traffic_mixer')
        generator_module=importlib.import_module('trace_generator' if a.method=='TRAGEN' else 'popularity_trace_generator')
        mixer=mixer_module.TrafficMixer(args)
        generator=generator_module.TraceGenerator(mixer,args)
        fd=mixer.FD_mix if a.method=='TRAGEN' else mixer.PFD_mix
        if a.method=='TRAGEN': fd.setupSampling('rhr',0,1000000000)
        else:
            fd.setupSampling()
            fd.setupPopularityBasedStackDistance()
        result['descriptor_stack_distance_bins']=len(fd.sd_keys)
        result['maximum_stack_distance_KB']=max(fd.sd_keys)
        if a.method=='JEDI' and int(clock_rate)==0:
            result['blocker']='upstream timestamp assignment uses modulo int(req_rate), which is zero for this prefix; unmodified generation would fail after its large warmup'
        elif max(fd.sd_keys)<=0:
            result['blocker']='no positive stack distance available for upstream stack initialization'
        else:
            result['ready']=True
            result['staged_directory']=str(work.relative_to(ROOT))
            result['next_step']='run unmodified generator.generate() only after explicit resource approval for its large pool/mixing budget'
            if a.clock_rate is not None:
                import io
                probe=io.StringIO()
                generator.assign_timestamps_reqrate([0,1,2],[1,1,1],clock_rate,probe)
                result['clock_probe']={'records':3,'upstream_output':probe.getvalue().strip().splitlines(),
                    'large_sampling_started':False}
    except Exception as e:
        result['blocker']=f'{type(e).__name__}: {e}'
save_json(base/'generation-readiness.json',result)
print(json.dumps(result,indent=2),flush=True)

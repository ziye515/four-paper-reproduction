#!/usr/bin/env python3
"""Run the actual upstream baseline code and record failures without disguises.

Modeler mode does not run TRAGEN's 70M / JEDI's 20M object initialization or
10M-step mixing loop. Those resource requirements are handled separately.
TraceRAR is always invoked in analyze+regenerate mode (RAR=4), never replay.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import time
from process_guard import terminate_tree

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import config, save_json, sha256
from diffgen.metrics import metrics
import numpy as np
import pandas as pd


def run(cmd, cwd, log_path):
    def limits():
        # CPU baseline probes only, never applied to CUDA training.
        if sys.platform=='linux':resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    start=time.perf_counter()
    with open(log_path,'a') as log:
        env=os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLBACKEND='Agg')
        p=subprocess.Popen(cmd,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,env=env,
                           start_new_session=True,preexec_fn=limits)
        try:
            rc=p.wait(timeout=110)
        except subprocess.TimeoutExpired:
            survivors=terminate_tree(p.pid)
            p.wait()
            if survivors: raise RuntimeError(f'baseline descendants survived: {survivors}')
            rc=124
    return rc,time.perf_counter()-start


def coordinate_spec(frame):
    """Data-derived units fixed before observing any generated fidelity metric."""
    first=frame.drop_duplicates('ID',keep='first')
    footprint=float(np.maximum(1.,first.Size.to_numpy(dtype=float)).sum())
    duration=float(frame.Timestamp.max()-frame.Timestamp.min())
    if footprint<=0 or duration<=0:raise ValueError('Nonpositive input footprint or duration')
    size_unit=max(1.,min(1000.,10.**math.floor(math.log10(footprint/1e8))))
    tick=10.**math.ceil(math.log10(duration/(len(frame)-1)))
    return {'protocol':'scale_adapted_coordinates_v1','size_unit_bytes':size_unit,
        'tick_seconds':tick,'origin_seconds':float(frame.Timestamp.min()),
        'first_seen_footprint_bytes':footprint,'duration_seconds':duration,
        'effective_warmup_bytes':10000000*size_unit,'effective_stack_bin_bytes':200000*size_unit,
        'effective_sampling_cutoff_bytes':1000000000*size_unit,
        'effective_modeler_cache_bytes':10000000000*size_unit,
        'selection_rule':'size_unit=max(1,min(1000,10^floor(log10(first_seen_bytes/1e8)))); tick=10^ceil(log10(duration/(records-1))). No fidelity-based tuning.',
        'source_modified':False,'author_protocol_confirmed':False}


def modeler_artifact_integrity(input_path,descriptors,method):
    with input_path.open() as source:rows=list(csv.reader(source))
    seen=set();footprint=0;crossing=None
    for i,row in enumerate(rows,1):
        if row[1] not in seen:
            seen.add(row[1]);footprint+=max(1,int(row[2]))
        if footprint>=10000000:
            crossing=i;break
    header=(descriptors/('pfd.txt' if method=='JEDI' else 'fd.txt')).open().readline().split()
    observed=int(float(header[0]))
    expected=None if crossing is None else len(rows)-crossing
    return {'warmup_rows':crossing,'expected_modelled_rows':expected,'observed_modelled_rows':observed,
        'all_post_warmup_rows_modelled':crossing is not None and observed==expected,
        'positive_descriptor_duration':float(header[3])>float(header[2])}


def modeler(dataset,method,scale_adapted=False,python_executable=None):
    upstream=ROOT/'third_party'/('Jedi' if method=='JEDI' else 'Tragen')
    base='results/scale-adapted/original' if scale_adapted else 'results/original'
    out=ROOT/f'{base}/{dataset}/{method}'
    work=out/'work'
    work.mkdir(parents=True,exist_ok=True)
    descriptors=out/'descriptors'
    descriptors.mkdir(exist_ok=True)
    for p in upstream.glob('*.py'):
        shutil.copy2(p,work/p.name)
    # TRAGEN imports the old Python stdlib parser module, then parses the CSV
    # manually without using it. Empty import-only shim emulates that unused
    # import on Python 3.10. No upstream modeler/generator source is edited.
    compatibility=None
    if not (work/'parser.py').exists():
        (work/'parser.py').write_text('"""Unused stdlib parser import compatibility shim for Python 3.10."""\n')
        compatibility='Import-only empty parser module; traffic_modeler.py never uses parser symbols.'
    frame=pd.read_csv(ROOT/f'data/processed/{dataset}.csv')
    coordinates=coordinate_spec(frame) if scale_adapted else None
    t0=coordinates['origin_seconds'] if coordinates else float(frame.Timestamp.iloc[0])
    time_unit=coordinates['tick_seconds'] if coordinates else 1.
    size_unit=coordinates['size_unit_bytes'] if coordinates else 1000.
    input_path=out/'input.csv'
    # Upstream requires integer seconds and sizes in KB. Preserve its expected
    # input format, including the original modeler's <=0 size clamp.
    pd.DataFrame({'t':np.floor((frame.Timestamp-t0)/time_unit).astype('int64'),
                  'id':frame.ID.astype('int64'),
                  'size':np.floor(frame.Size/size_unit).astype('int64')}).to_csv(input_path,index=False,header=False)
    script='popularity_traffic_modeler.py' if method=='JEDI' else 'traffic_modeler.py'
    cmd=[python_executable or str(ROOT/'env/bin/python'),str(work/script),str(input_path),str(descriptors)]
    rc,seconds=run(cmd,work,out/'modeler.log')
    upstream_rc=rc
    integrity=modeler_artifact_integrity(input_path,descriptors,method) if rc==0 else None
    if integrity and not (integrity['all_post_warmup_rows_modelled'] and integrity['positive_descriptor_duration']):rc=2
    result={'dataset':dataset,'method':method,'stage':'original_modeler','command':cmd,'returncode':rc,
            'seconds':seconds,'source_commit': '16003bc44f141e7cab153fbf4a701a886ce07229' if method=='JEDI' else '70cd5bb009a994be0a542c44a9b411e2b3ebdbd3',
            'input_rows':len(frame),'input_sha256':sha256(input_path),
            'input_mapping':'Timestamp-floor(first timestamp), integer seconds; size=floor(bytes/1000), ID unchanged' if not coordinates else 'Floor((timestamp-min_timestamp)/tick_seconds); floor(bytes/size_unit_bytes); ID and input row order unchanged. Nonpositive sizes use the upstream one-unit clamp.',
            'coordinate_spec':coordinates,'processed_source_sha256':sha256(ROOT/f'data/processed/{dataset}.csv'),
            'modeler_source_sha256':sha256(work/script),
            'upstream_returncode':upstream_rc,'descriptor_integrity':integrity,
            'execution_platform':sys.platform,
            'import_compatibility':compatibility,'source_modified':False,
            'generated_records':0,'synthesis_not_started':'Original synthesis hardcodes >1M presampled objects; no such run is hidden in this probe.',
            'log_tail':(out/'modeler.log').read_text(errors='replace')[-5000:]}
    save_json(out/'modeler-result.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


def tracerar(dataset, analysis_compat=False):
    cfg=config()
    frame=pd.read_csv(ROOT/f'data/processed/{dataset}.csv')
    out=ROOT/f'results/original/{dataset}/TraceRAR'
    work=out/'work'
    work.mkdir(parents=True,exist_ok=True)
    (out/'result').mkdir(exist_ok=True)  # original code opens ../result/*.csv
    dummy=work/'dummy.bin'
    if not dummy.exists(): dummy.write_bytes(bytes(4096))
    inp=work/'input.csv'
    with inp.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['#DUMP_OFFSET.I','ELAPSED_USECS.D','ELAPSED_TICKS.I','CMD.S','INFLIGHT_IOS.I','TS.I','SEQID.I','LUN_SSID.I','OP.I','PHASE.I','LBA.I','NBLKS.I','LATENCY_TICKS.I','HOST_ID.I','HOST_LUN.I','LATENCY_USECS.D'])
        t0=float(frame.Timestamp.min())
        for i,r in frame.iterrows():
            w.writerow([0,format((r.Timestamp-t0)*1e6,'.6f'),0,'RD',0,0,i,6,0,0,int(r.ID),int(r.Size)//512,0,0,0,0])
    conf=work/'cfg.csv'
    with conf.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['#LUN_SSID.I','START_OFFSET.I','RANGE_NBYTES.I','NREQS.I','OFFSET_SHIFT.I','OFFSET_SCALE.D','IOSIZE_SCALE.D','START_USECS.I','NUM_USECS.I','SLACK_SCALE.D','AWAIT_REPLY.I','FILE.S'])
        w.writerow([6,0,2**60,10000,0,1,1,0,2**60,1,1,str(dummy)])
    logfile=out/('analysis-compat.log' if analysis_compat else 'run.log')
    # The published generator first copies input records, then samples new
    # records. Request enough for both, retaining the newly sampled suffix.
    # Preserve the full original output for audit instead of calling a copied
    # input prefix an independently synthesized trace.
    requested=len(frame)+10001
    cmd=[str(ROOT/'build'/('tracerar-analysis' if analysis_compat else 'tracerar')),'-rar','4','-reg',str(requested),'-c','2.4','-cfg',str(conf),'-nt','1',str(inp)]
    rc,seconds=run(cmd,work,logfile)
    generated=work/'newtrace.csv'
    result={'dataset':dataset,'method':'TraceRAR','command':cmd,'returncode':rc,'combined_analyze_generate_seconds':seconds,
            'source_commit':'ae16542e65effcb064b86cb95db2d379be01547f','source_modified':analysis_compat,
            'requested_counter':requested,
            'evaluation_mode':'fresh_suffix_v1',
            'analysis_startup_compatibility':analysis_compat,
            'compatibility_note':'hfplayer startup gates replay-only hyperthreading/IRQ-affinity calls on actual replay modes; hfcore analysis/generator unchanged' if analysis_compat else None,
            'mode':'RAR=4: analyze and regenerate; disk replay disabled; opened only a project-local dummy file',
            'timestamp_mapping':'input uses microseconds relative to minimum timestamp (no sorting); independent suffix is rebased to that same origin. Raw full output retained.',
            'id_mapping':'ID supplied as LBA without snapping or relabeling; a protocol assumption',
            'size_mapping':'bytes -> floor(bytes/512) sectors -> bytes',
            'log_tail':logfile.read_text(errors='replace')[-5000:]}
    if rc==0 and generated.exists():
        data=pd.read_csv(generated)
        result['upstream_generated_records']=len(data)
        result['generated_records']=len(data)
        if len(data)>=len(frame)+10000:
            result['copied_input_prefix_records']=len(frame)
            result['discarded_final_records']=len(data)-len(frame)-10000
            data=data.iloc[len(frame):len(frame)+10000].copy()
            result['generated_records']=10000
            continuation=data['ELAPSED_USECS.D'].to_numpy(dtype=float)/1e6
            result['raw_unrebased_timestamp_metrics']=metrics(frame.Timestamp,continuation+t0)
            result['suffix_first_elapsed_seconds']=float(continuation[0])
            synth=pd.DataFrame({'Timestamp':continuation-continuation[0]+t0,'ID':data['LBA.I'].to_numpy(),'Size':data['NBLKS.I'].to_numpy()*512})
            base=ROOT/f'results/main/{dataset}/TraceRAR'
            base.mkdir(parents=True,exist_ok=True)
            synth.to_csv(base/'generated.csv',index=False)
            for field in ['Timestamp','ID','Size']:
                d=base/field
                d.mkdir(exist_ok=True)
                y=synth[field].to_numpy(dtype=float)
                np.save(d/'generated.npy',y)
                record={'dataset':dataset,'method':'TraceRAR','field':field,'seed':None,'config':cfg,
                        'input_sha256':sha256(ROOT/f'data/processed/{dataset}.csv'),
                        'route':{'route':'upstream_generator','analysis_startup_compatibility':analysis_compat,'evaluation_mode':'fresh_suffix_v1'},'classify_seconds':None,
                        'model':{'kind':'original_TraceRAR','train_seconds':None,'generation_seconds':None,
                                 'timing_note':'analysis and generation are combined; see original run metadata'},
                        'metrics':metrics(frame[field],y),'completed':True}
                save_json(d/'result.json',record)
            result['identity_id_fraction']=float(np.mean(synth.ID==frame.ID))
            result['identity_size_fraction']=float(np.mean(synth.Size==frame.Size))
    result_path=out/('analysis-compat-result.json' if analysis_compat else 'run-result.json')
    if result_path.exists():
        previous=json.loads(result_path.read_text())
        save_json(out/('prior-'+str(previous.get('generated_records','failed'))+'-record-attempt.json'),previous)
    save_json(result_path,result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True,choices=['baleen','rocksdb','systor'])
    p.add_argument('--method',required=True,choices=['TraceRAR','TRAGEN','JEDI'])
    p.add_argument('--analysis-compat',action='store_true')
    p.add_argument('--scale-adapted',action='store_true')
    p.add_argument('--python-executable')
    a=p.parse_args()
    if a.method=='TraceRAR': tracerar(a.dataset,a.analysis_compat)
    else: modeler(a.dataset,a.method,a.scale_adapted,a.python_executable)

#!/usr/bin/env python3
"""Run the actual upstream baseline code and record failures without disguises.

Modeler mode does not run TRAGEN's 70M / JEDI's 20M object initialization or
10M-step mixing loop. Those resource requirements are handled separately.
TraceRAR is always invoked in analyze+regenerate mode (RAR=4), never replay.
"""
import argparse
import csv
import json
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
        resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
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


def modeler(dataset,method):
    upstream=ROOT/'third_party'/('Jedi' if method=='JEDI' else 'Tragen')
    out=ROOT/f'results/original/{dataset}/{method}'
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
    t0=float(frame.Timestamp.iloc[0])
    input_path=out/'input.csv'
    # Upstream requires integer seconds and sizes in KB. Preserve its expected
    # input format, including the original modeler's <=0 size clamp.
    pd.DataFrame({'t':np.floor(frame.Timestamp-t0).astype('int64'),
                  'id':frame.ID.astype('int64'),
                  'size':np.floor(frame.Size/1000).astype('int64')}).to_csv(input_path,index=False,header=False)
    script='popularity_traffic_modeler.py' if method=='JEDI' else 'traffic_modeler.py'
    cmd=[str(ROOT/'env/bin/python'),str(work/script),str(input_path),str(descriptors)]
    rc,seconds=run(cmd,work,out/'modeler.log')
    result={'dataset':dataset,'method':method,'stage':'original_modeler','command':cmd,'returncode':rc,
            'seconds':seconds,'source_commit': '16003bc44f141e7cab153fbf4a701a886ce07229' if method=='JEDI' else '70cd5bb009a994be0a542c44a9b411e2b3ebdbd3',
            'input_rows':len(frame),'input_sha256':sha256(input_path),
            'input_mapping':'Timestamp-floor(first timestamp), integer seconds; size=floor(bytes/1000), ID unchanged',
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
    a=p.parse_args()
    if a.method=='TraceRAR': tracerar(a.dataset,a.analysis_compat)
    else: modeler(a.dataset,a.method)

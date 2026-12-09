#!/usr/bin/env python3
"""Table 2 loss study, using full 10k input and original listed ranges."""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import config,save_json,sha256
from diffgen.neural import fit_generate

GRID={'layers':[1,2,3,4,5,6],'epochs':list(range(1,16)),
      'd_model':[32,64,128,256,512],'heads':[2,4,8,16],
      'feedforward':[64,128,256,512],'window':[50,100,150,200,250,300],
      'step':[5,10,15,20,25]}


def jobs():
    base=config()['transformer']
    result=[('paper-default',base)]
    # One uninterrupted 15-epoch path supplies loss after epochs 1..15.
    # Earlier losses are observed epoch endpoints, not fabricated model runs.
    ec=copy.deepcopy(base); ec['epochs']=15
    result.append(('epochs-15',ec))
    for key,values in GRID.items():
        if key=='epochs': continue
        for value in values:
            if value==base[key]: continue
            tc=copy.deepcopy(base); tc[key]=value
            result.append((f'{key}-{value}',tc))
    return result


def run(name):
    grid=dict(jobs())
    tc=grid[name]
    source=ROOT/'data/processed/baleen.csv'
    x=pd.read_csv(source).Timestamp.to_numpy(dtype=float)
    out=ROOT/f'results/sweeps/parameters/{name}'
    out.mkdir(parents=True,exist_ok=True)
    if name=='paper-default':
        r=json.loads((ROOT/'results/main/baleen/Transformer/Timestamp/result.json').read_text())
        info=r['model']
        reused=True
    else:
        _,info=fit_generate(x,200,'Transformer',tc,2026,out,'cuda')
        reused=False
    save_json(out/'result.json',{'case':name,'dataset':'baleen','field':'Timestamp','config':tc,
        'input_records':len(x),'input_sha256':sha256(source),'model':info,
        'final_train_MSE':info['losses'][-1],'baseline_reused':reused,
        'protocol_choice':'Table 2 does not name the field or every intermediate grid value; use Baleen Timestamp. All 10000 input rows, full training windows. The 200-point diagnostic rollout is not a main experiment output.'})


def collect():
    base=config()['transformer']
    root=ROOT/'results/sweeps/parameters'
    records={p.parent.name:json.loads(p.read_text()) for p in root.glob('*/result.json')}
    rows=[]
    for key,values in GRID.items():
        for value in values:
            if key=='epochs':
                record=records.get('epochs-15')
                if not record: continue
                loss=record['model']['losses'][value-1]
                case='epochs-15'
            else:
                case='paper-default' if value==base[key] else f'{key}-{value}'
                record=records.get(case)
                if not record: continue
                loss=record['model']['losses'][-1]
            rows.append({'parameter':key,'value':value,'final_train_MSE':loss,
                         'source_case':case,'paper_optimal':base[key],'input_records':10000})
    if rows: pd.DataFrame(rows).to_csv(ROOT/'results/parameter-study.csv',index=False)
    print(f'Table 2 study: {len(records)}/{len(jobs())} checkpoint cases, {len(rows)}/45 loss points',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('case',choices=[j[0] for j in jobs()]+['collect','plan'])
    a=p.parse_args()
    if a.case=='collect': collect()
    elif a.case=='plan':
        steps=sum(((10000-c['window']-c['step'])//c['train_stride']+1)*c['epochs'] for _,c in jobs() if _!='paper-default')
        print(json.dumps({'cases':len(jobs()),'loss_points':45,'window_presentations':steps,
              'estimated_GPU_minutes':[15,30],'max_worker_seconds':120,'grid':GRID},indent=2))
    else: run(a.case)

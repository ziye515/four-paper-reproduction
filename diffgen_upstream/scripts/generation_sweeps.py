#!/usr/bin/env python3
"""Figs.8-10: full rollouts; reuse provably identical fixed-route cases."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import FIELDS,config,save_json,sha256
from diffgen.classifier import classify
from diffgen.generators import statistical,histogram_markov
from diffgen.neural import generate_checkpoint
from diffgen.metrics import metrics,unequal_metrics

LENGTHS=[5000,10000,15000,20000,25000]
THETAS=[.70,.75,.80,.85,.90,.95]
TAUS=[0.,.005,.01,.015,.02,.025,.03,.035,.04,.045,.05,.055,.06]
METHODS=['DiffGen','Transformer','LSTM','RNN']


def postprocess(y,field):
    return np.maximum(0.,np.rint(y) if field in ['ID','Size'] else y)


def synthesize(x,n,method,field,theta=.9,tau=.01,rf=None):
    index=FIELDS.index(field)
    seed=2026+index
    route={'route':'continuous'}
    if method=='DiffGen': route=classify(x,rf,theta,tau)
    # If a main result already used exactly this generator/seed/config/length,
    # reuse its real output and measured time, recording that reuse explicitly.
    candidate=method
    if method=='DiffGen' and route['route']=='continuous':
        existing=ROOT/f'results/main/baleen/DiffGen/{field}/result.json'
        if not existing.exists() or json.loads(existing.read_text())['route']['route']!='continuous':
            candidate='Transformer'
    main=ROOT/f'results/main/baleen/{candidate}/{field}'
    if n==10000 and (main/'result.json').exists():
        old=json.loads((main/'result.json').read_text())
        if method!='DiffGen' or route['route']=='continuous' or old['route']['route']==route['route']:
            y=np.load(main/'generated.npy')
            return y,route,{'generation_seconds':old['model']['generation_seconds'],
                'output_reused':True,'source':str(main.relative_to(ROOT)),
                'timing_note':'same deterministic generator, input, seed, weights and length; reuse is not an independent timing trial'}
    if route['route']=='statistical': y,info=statistical(x,n,route['distribution'],seed)
    elif route['route']=='categorical': y,info=histogram_markov(x,n,seed)
    else:
        checkpoint=ROOT/f'results/main/baleen/{candidate}/{field}/checkpoint.pt'
        y,info=generate_checkpoint(x,n,checkpoint)
    info['output_reused']=False
    return postprocess(y,field),route,info


def length_case(method,n):
    cfg=config()
    rf=joblib.load(ROOT/'results/classifier/rf.joblib')
    data=pd.read_csv(ROOT/'data/processed/baleen.csv')
    out=ROOT/f'results/sweeps/length/{method}/{n}'
    out.mkdir(parents=True,exist_ok=True)
    rows={}; results=[]
    for field in FIELDS:
        x=data[field].to_numpy(dtype=float)
        y,route,info=synthesize(x,n,method,field,rf=rf)
        np.save(out/(field+'.npy'),y)
        rows[field]=y
        results.append({'method':method,'length':n,'field':field,'route':route,'generator':info,
                        'metrics':unequal_metrics(x,y),'input_sha256':sha256(ROOT/'data/processed/baleen.csv')})
    pd.DataFrame(rows)[FIELDS].to_csv(out/'generated.csv',index=False)
    save_json(out/'result.json',{'cases':results,'length':n,'method':method,'completed':True})
    print('Length case complete',method,n,flush=True)


def routing():
    rf=joblib.load(ROOT/'results/classifier/rf.joblib')
    data=pd.read_csv(ROOT/'data/processed/baleen.csv')
    rows=[]
    for parameter,values in [('theta',THETAS),('tau',TAUS)]:
        for value in values:
            theta=value if parameter=='theta' else .9
            tau=value if parameter=='tau' else .01
            for field in FIELDS:
                x=data[field].to_numpy(dtype=float)
                y,route,info=synthesize(x,10000,'DiffGen',field,theta,tau,rf)
                rows.append({'parameter':parameter,'value':value,'field':field,'route':route,
                             'generator':info,'metrics':metrics(x,y),
                             'output_sha256':__import__('hashlib').sha256(y.tobytes()).hexdigest()})
    out=ROOT/'results/sweeps/routing'
    save_json(out/'result.json',{'cases':rows,'completed':True,
        'reuse_note':'Fixed input/seed/weights/length with identical routing has identical outputs; source and timing reuse are explicit per case. No synthetic timing measurements are created.'})
    pd.DataFrame([{'parameter':r['parameter'],'value':r['value'],'field':r['field'],
        'route':r['route']['route'],'output_reused':r['generator']['output_reused'],
        'generation_seconds':r['generator']['generation_seconds'],**r['metrics']} for r in rows]).to_csv(ROOT/'results/routing-sensitivity.csv',index=False)
    print('Routing cases:',len(rows),flush=True)


def verify_recovery():
    x=pd.read_csv(ROOT/'data/processed/baleen.csv').Timestamp.to_numpy(dtype=float)
    y,info=generate_checkpoint(x,200,ROOT/'results/main/baleen/Transformer/Timestamp/checkpoint.pt')
    previous=np.load(ROOT/'results/main/baleen/Transformer/Timestamp/raw.npy')[:200]
    error=float(np.max(abs(y-previous))/(x.std() or 1.))
    assert error<1e-6,error
    save_json(ROOT/'results/sweeps/recovery-check.json',{'passed':True,'cases':1,'generated_points':200,
              'max_absolute_difference_in_reference_std_units':error,'rollout':info})
    print('Checkpoint rollout recovery passed:',error,flush=True)


def collect():
    rows=[]
    for p in (ROOT/'results/sweeps/length').glob('*/*/result.json'):
        for c in json.loads(p.read_text())['cases']:
            rows.append({'method':c['method'],'length':c['length'],'field':c['field'],
                         'generation_seconds':c['generator']['generation_seconds'],
                         'output_reused':c['generator']['output_reused'],**c['metrics']})
    if rows: pd.DataFrame(rows).to_csv(ROOT/'results/length-sensitivity.csv',index=False)
    print('Length field cases collected:',len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['length','routing','recovery-check','collect'])
    p.add_argument('--method',choices=METHODS); p.add_argument('--length',type=int,choices=LENGTHS)
    a=p.parse_args()
    if a.action=='length': length_case(a.method,a.length)
    elif a.action=='routing': routing()
    elif a.action=='collect': collect()
    else: verify_recovery()

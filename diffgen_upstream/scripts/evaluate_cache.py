#!/usr/bin/env python3
"""Evaluate genuine CacheSim headers; keep logical HR distinct from disk AL."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import FIELDS, config, save_json, current_field_result
from process_guard import terminate_tree


def invoke(args):
    p = subprocess.Popen(args, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
    try:
        out, err = p.communicate(timeout=120)
    except subprocess.TimeoutExpired:
        remaining=terminate_tree(p.pid)
        p.communicate()
        raise RuntimeError(f'worker timed out; remaining group members={remaining}')
    if p.returncode:
        raise RuntimeError(f'worker exit={p.returncode}, stderr={err[-3000:]}')
    return json.loads(out)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True,choices=['baleen','rocksdb','systor'])
    a=parser.parse_args()
    cfg=config()
    reference=ROOT / f'data/processed/{a.dataset}.csv'
    n_unique=pd.read_csv(reference)['ID'].nunique()
    capacities=sorted(set(max(10,round(n_unique*r)) for r in [.02,.04,.06,.08,.10]))
    traces={'Real': reference}
    for m in (ROOT / f'results/main/{a.dataset}').glob('*'):
        results=[m/f/'result.json' for f in FIELDS]
        if (m/'generated.csv').exists() and all(p.exists() and current_field_result(json.loads(p.read_text())) for p in results):
            traces[m.name]=m/'generated.csv'
    cases=len(capacities)*len(traces)*len(cfg['evaluation']['cache_policies'])
    print(f'Maximum {cases} trace-policy-capacity cases, each <=10000 accesses, {cases*10000} total accesses; sequential, in memory, no disk replay.',flush=True)
    if cases>1000:
        raise ValueError('unexpectedly large evaluation plan')
    rows, errors=[],[]
    for method,path in traces.items():
        for policy in cfg['evaluation']['cache_policies']:
            for capacity in capacities:
                try:
                    r=invoke([str(ROOT/'build/cache_replay'),str(path),str(capacity),policy])
                    rows.append({'dataset':a.dataset,'method':method,**r})
                except Exception as e:
                    errors.append({'dataset':a.dataset,'method':method,'policy':policy,'capacity':capacity,'error':str(e)})
    out=ROOT/'results/cache'
    out.mkdir(exist_ok=True)
    df=pd.DataFrame(rows)
    df.to_csv(out/f'{a.dataset}-curves.csv',index=False)
    save_json(out/f'{a.dataset}-metadata.json', {'policy_source':'yxchencs/CacheSim at bf316aefe56f89724f7c4050f9953d033c4af6b0; unchanged headers',
        'scope':'logical object-cache hit ratios, one record = one object reference; NOT physical I/O or measured SSD/HDD latency',
        'capacities':capacities,'reference_unique_ids':n_unique,'cases':cases,'errors':errors,
        'paper_ambiguities':'cache capacities/block sizes and exact trace mapping are absent from DiffGen; this protocol is explicit and its absolute values are not claimed identical to Table 3'})
    real=df[df.method=='Real'][['policy','capacity_objects','hit_ratio']].rename(columns={'hit_ratio':'real_hit_ratio'})
    compare=df[df.method!='Real'].merge(real,on=['policy','capacity_objects'])
    compare['absolute_difference_pp']=100*abs(compare.hit_ratio-compare.real_hit_ratio)
    compare.to_csv(out/f'{a.dataset}-differences.csv',index=False)
    print(compare.groupby('method').absolute_difference_pp.mean().to_string(),flush=True)
    if errors:
        print('Policy errors:',errors,flush=True)


if __name__=='__main__': main()

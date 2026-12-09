#!/usr/bin/env python3
"""Verify materialized main outputs and sweep checkpoints; no training."""
import gc
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from diffgen.common import FIELDS,config,current_field_result,save_json,sha256
from diffgen.classifier import classify
from diffgen.metrics import unequal_metrics
from parameter_study import jobs,GRID
from generation_sweeps import LENGTHS,METHODS,THETAS,TAUS


def read(path):
    return json.loads(path.read_text())


def main():
    checks=[]
    hashes={ds:sha256(ROOT/f'data/processed/{ds}.csv') for ds in ['baleen','rocksdb','systor']}
    required={(ds,m,f) for ds in hashes for m in ['DiffGen','Transformer','LSTM','RNN','TraceRAR'] for f in FIELDS}
    required.update(('baleen',method,f) for method in ['TRAGEN','JEDI'] for f in FIELDS)
    found=set()
    for path in sorted((ROOT/'results/main').glob('*/*/*/result.json')):
        r=read(path)
        if not current_field_result(r): continue
        case=(r['dataset'],r['method'],r['field'])
        y=np.load(path.parent/'generated.npy')
        assert y.shape==(10000,) and np.isfinite(y).all(),case
        if r['method'] in ['DiffGen','Transformer','LSTM','RNN']:
            raw=np.load(path.parent/'raw.npy')
            assert raw.shape==(10000,) and np.isfinite(raw).all(),case
        assert r['input_sha256']==hashes[r['dataset']],case
        merged=pd.read_csv(path.parent.parent/'generated.csv')
        assert len(merged)==10000
        np.testing.assert_allclose(y,merged[r['field']],rtol=1e-12,atol=1e-9)
        found.add(case)
        checks.append({'case':'main-'+'-'.join(case),'passed':True,'sha256':sha256(path.parent/'generated.npy')})
    assert required.issubset(found),required-found
    for ds in hashes:
        r=read(ROOT/f'results/original/{ds}/TraceRAR/analysis-compat-result.json')
        assert r['returncode']==0 and r['generated_records']==10000 and r['evaluation_mode']=='fresh_suffix_v1'
    for method in ['TRAGEN','JEDI']:
        tr=read(ROOT/f'results/original/baleen/{method}/generation-result.json')
        assert tr['output_records']==10000 and not tr['source_modified']
        ready=tr['readiness']
        name='trace_generator.py' if method=='TRAGEN' else 'popularity_trace_generator.py'
        upstream='Tragen' if method=='TRAGEN' else 'Jedi'
        assert sha256(ROOT/ready['staged_directory']/name)==sha256(ROOT/'third_party'/upstream/name)
        original=pd.read_csv(ROOT/tr['source_output'],header=None,names=FIELDS).iloc[:10000].copy()
        assert len(original)==10000
        origin=pd.read_csv(ROOT/'data/processed/baleen.csv').Timestamp.iloc[0]
        if 'timestamp_scale_seconds' in ready:
            original.Timestamp=(original.Timestamp-original.Timestamp.iloc[0])*ready['timestamp_scale_seconds']+origin
        else:original.Timestamp+=origin
        original.Size*=1000
        for field in FIELDS:
            np.testing.assert_array_equal(original[field].to_numpy(dtype=float),np.load(ROOT/f'results/main/baleen/{method}/{field}/generated.npy'))
    assert tr['resource_counter']['popularity_draws']==20000000
    assert tr['resource_counter']['conditional_size_draws']==20000000
    baleen=ROOT/'data/processed/baleen.csv'
    for method,budget in [('TRAGEN',70000000),('JEDI',20000000)]:
        path=ROOT/f'results/sweeps/upstream-length/baleen/{method}/generation-result.json'
        if not path.exists():continue
        record=read(path)
        assert record['output_records']==25000 and record['source_modified'] is False
        terminal=read(ROOT/f'logs/length-large-{method.lower()}-status.json')
        assert terminal['state']=='complete' and terminal['returncode']==0
        assert terminal['authorization']['human_approved'] is True
        assert terminal['authorization']['initial_objects']==budget
        assert record['resource_counter']['popularity_draws']==budget
        bucket='size_draws' if method=='TRAGEN' else 'conditional_size_draws'
        assert record['resource_counter'][bucket]==budget
        upstream='Tragen/trace_generator.py' if method=='TRAGEN' else 'Jedi/popularity_trace_generator.py'
        staged=ROOT/record['readiness']['staged_directory']/Path(upstream).name
        assert sha256(staged)==sha256(ROOT/'third_party'/upstream)
        converted=ROOT/record['converted_output']
        assert sha256(converted)==record['converted_output_sha256']
        raw=pd.read_csv(ROOT/record['source_output'],header=None,names=FIELDS).iloc[:25000].copy()
        assert len(raw)==25000
        origin=pd.read_csv(baleen).Timestamp.iloc[0]
        if 'timestamp_scale_seconds' in record['readiness']:
            raw.Timestamp=(raw.Timestamp-raw.Timestamp.iloc[0])*record['readiness']['timestamp_scale_seconds']+origin
        else:raw.Timestamp+=origin
        raw.Size*=1000
        saved=pd.read_csv(converted)
        for field in FIELDS:
            np.testing.assert_allclose(raw[field],saved[field],rtol=1e-12,atol=1e-9)
        checks.append({'case':'original-25k-'+method,'passed':True,'presampled_objects':budget,
                       'records':25000,'converted_sha256':record['converted_output_sha256']})
    for method in METHODS:
        for length in LENGTHS:
            folder=ROOT/f'results/sweeps/length/{method}/{length}'
            r=read(folder/'result.json')
            frame=pd.read_csv(folder/'generated.csv')
            assert len(frame)==length and list(frame)==FIELDS
            assert r['length']==length and r['method']==method and len(r['cases'])==3
            for c in r['cases']:
                y=np.load(folder/(c['field']+'.npy'))
                assert y.shape==(length,) and np.isfinite(y).all()
                assert c['input_sha256']==hashes['baleen']
                np.testing.assert_allclose(y,frame[c['field']],rtol=1e-12,atol=1e-9)
            checks.append({'case':f'length-{method}-{length}','passed':True,'fields':3,'records_per_field':length})
    original_length_fields=0
    for path in sorted((ROOT/'results/sweeps/length').glob('*/*/result.json')):
        r=read(path)
        if r['method'] in METHODS: continue
        assert r['method'] in ['TraceRAR','TRAGEN','JEDI']
        length=r['length']
        assert length in LENGTHS and len(r['cases'])==3 and r['completed']
        generated=pd.read_csv(path.parent/'generated.csv')
        assert len(generated)==length and list(generated)==FIELDS
        info=r['cases'][0]['generator']
        if info['output_reused']:
            source=ROOT/info['source']
            assert sha256(source)==info['source_sha256']
            expected=pd.read_csv(source).iloc[:length]
        else:
            assert r['method']=='TraceRAR' and info['evaluation_mode']=='fresh_suffix_v1'
            source=ROOT/info['raw_output']
            assert sha256(source)==info['raw_output_sha256']
            raw=pd.read_csv(source).iloc[10000:10000+length]
            times=raw['ELAPSED_USECS.D'].to_numpy(dtype=float)/1e6
            expected=pd.DataFrame({'Timestamp':times-times[0]+pd.read_csv(baleen).Timestamp.min(),
                                   'ID':raw['LBA.I'].to_numpy(),'Size':raw['NBLKS.I'].to_numpy()*512})
        for c in r['cases']:
            assert c['input_sha256']==hashes['baleen'] and c['generator']==info
            y=np.load(path.parent/(c['field']+'.npy'))
            assert y.shape==(length,) and np.isfinite(y).all()
            np.testing.assert_allclose(y,generated[c['field']],rtol=1e-12,atol=1e-9)
            np.testing.assert_allclose(y,expected[c['field']],rtol=1e-12,atol=1e-9)
            recomputed=unequal_metrics(pd.read_csv(baleen)[c['field']].to_numpy(dtype=float),y)
            assert set(recomputed)==set(c['metrics'])
            for key,value in recomputed.items():
                if isinstance(value,str): assert value==c['metrics'][key]
                else: np.testing.assert_allclose(value,c['metrics'][key],rtol=1e-12,atol=1e-12)
        original_length_fields+=3
        checks.append({'case':f'original-length-{r["method"]}-{length}','passed':True,
                       'fields':3,'records_per_field':length,'output_reused':info['output_reused']})
    length_table=pd.read_csv(ROOT/'results/length-sensitivity.csv')
    assert len(length_table)==60+original_length_fields
    assert not length_table.duplicated(['method','length','field']).any()
    for name,cfg in jobs():
        folder=ROOT/f'results/sweeps/parameters/{name}'
        r=read(folder/'result.json')
        work=ROOT/'results/main/baleen/Transformer/Timestamp' if name=='paper-default' else folder
        checkpoint=torch.load(work/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert checkpoint['completed_epochs']==cfg['epochs']
        assert checkpoint['config']==cfg==r['config'] and checkpoint['kind']=='Transformer'
        assert checkpoint['losses']==r['model']['losses'] and len(checkpoint['losses'])==cfg['epochs']
        assert np.isfinite(checkpoint['losses']).all() and checkpoint['optimizer']['state']
        assert r['input_records']==10000 and r['input_sha256']==hashes['baleen']
        assert r['model']['training_windows']==(10000-cfg['window']-cfg['step'])//cfg['train_stride']+1
        checks.append({'case':'parameter-'+name,'passed':True,'epochs':cfg['epochs'],'checkpoint_sha256':sha256(work/'checkpoint.pt')})
        del checkpoint
        gc.collect()
    parameter_table=pd.read_csv(ROOT/'results/parameter-study.csv')
    assert len(parameter_table)==45 and not parameter_table.duplicated(['parameter','value']).any()
    for key,values in GRID.items():
        assert set(parameter_table.loc[parameter_table.parameter==key,'value'])==set(values)
    rf=joblib.load(ROOT/'results/classifier/rf.joblib')
    frame=pd.read_csv(baleen)
    routing=read(ROOT/'results/sweeps/routing/result.json')['cases']
    assert len(routing)==57
    actual_keys=set()
    for r in routing:
        key=(r['parameter'],r['value'],r['field'])
        assert key not in actual_keys
        actual_keys.add(key)
        theta=r['value'] if r['parameter']=='theta' else .9
        tau=r['value'] if r['parameter']=='tau' else .01
        expected=classify(frame[r['field']].to_numpy(dtype=float),rf,theta,tau)
        # JSON converts top-five (label, probability) tuples to lists.
        assert r['route']==json.loads(json.dumps(expected)),key
        # Every observed route in this prefix resolves to an existing 10k
        # output. Validate hashes against that actual source, not its marker.
        info=r['generator']
        assert info['output_reused']
        y=np.load(ROOT/info['source']/'generated.npy')
        assert hashlib.sha256(y.tobytes()).hexdigest()==r['output_sha256']
        checks.append({'case':f'routing-{r["parameter"]}-{r["value"]}-{r["field"]}','passed':True,'route':expected['route']})
    expected_keys={(p,v,f) for p,values in [('theta',THETAS),('tau',TAUS)] for v in values for f in FIELDS}
    assert actual_keys==expected_keys
    cache_cases=0
    for ds in hashes:
        meta=read(ROOT/f'results/cache/{ds}-metadata.json')
        curve=pd.read_csv(ROOT/f'results/cache/{ds}-curves.csv')
        methods={m for dataset,m,field in found if dataset==ds}|{'Real'}
        expected=len(methods)*len(config()['evaluation']['cache_policies'])*len(meta['capacities'])
        assert meta['cases']==len(curve)==expected and not meta['errors']
        assert set(curve.method)==methods
        assert not curve.duplicated(['method','policy','capacity_objects']).any()
        assert curve.hit_ratio.between(0,1).all()
        cache_cases+=expected
    output={'passed':True,'target_complete':False,'case_count':len(checks),'main_fields_verified':len(found),
            'length_fields_verified':60,'parameter_checkpoints_verified':26,'parameter_loss_points_verified':45,
            'original_length_fields_verified':original_length_fields,
            'original_length_metrics_recomputed':original_length_fields,
            'routing_fields_verified':57,'cache_configurations_verified':cache_cases,'cases':checks,
            'scope':f'Materialized {len(found)} main fields, four-method sweeps and {original_length_fields} original length fields. Missing original baseline fields and full paper physical latency remain outside this passing audit.'}
    save_json(ROOT/'results/output-audit.json',output)
    print(f'Output audit PASSED: {len(checks)} artifact cases; overall reproduction still incomplete.')


if __name__=='__main__': main()

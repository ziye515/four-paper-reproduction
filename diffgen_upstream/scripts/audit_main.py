#!/usr/bin/env python3
"""Check actual arrays/checkpoints, independent of completed=true markers."""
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
from diffgen.common import FIELDS, config, save_json, sha256


def main():
    cfg=config()
    checks=[]
    dataset_hashes={}
    for ds in ['baleen','rocksdb','systor']:
        path=ROOT/f'data/processed/{ds}.csv'
        manifest=json.loads(path.with_suffix('.manifest.json').read_text())
        frame=pd.read_csv(path)
        digest=sha256(path)
        assert list(frame.columns)==FIELDS and len(frame)==10000
        assert np.isfinite(frame.to_numpy()).all()
        assert digest==manifest['processed_sha256']
        raw=Path(manifest['raw_path'])
        if not raw.is_absolute(): raw=ROOT/raw
        assert sha256(raw)==manifest['raw_sha256']
        dataset_hashes[ds]=digest
        checks.append({'case':f'data-{ds}','passed':True,'sha256':digest})
    corpus=np.load(ROOT/'results/classifier/corpus_features.npz')
    assert corpus['x'].shape==(6400,77)
    assert len(corpus['train'])==4480 and len(corpus['test'])==1920
    assert not set(corpus['train']).intersection(corpus['test'])
    rf=joblib.load(ROOT/'results/classifier/rf.joblib')
    cm=json.loads((ROOT/'results/classifier/classifier_metrics.json').read_text())
    actual=float(np.mean(rf.predict(corpus['x'][corpus['test']])==corpus['y'][corpus['test']]))
    assert actual==cm['results']['RF']['clean_accuracy']
    assert len(rf.estimators_)==300 and len(rf.classes_)==32
    checks.append({'case':'classifier-artifacts','passed':True,'verified_test_accuracy':actual})
    for ds in ['baleen','rocksdb','systor']:
        for method in ['DiffGen','Transformer','LSTM','RNN']:
            base=ROOT/f'results/main/{ds}/{method}'
            merged=pd.read_csv(base/'generated.csv')
            assert len(merged)==10000 and list(merged.columns)==FIELDS
            for field in FIELDS:
                work=base/field
                r=json.loads((work/'result.json').read_text())
                array=np.load(work/'generated.npy')
                assert array.shape==(10000,) and np.isfinite(array).all()
                np.testing.assert_allclose(array,merged[field],rtol=1e-12,atol=1e-9)
                assert r['input_sha256']==dataset_hashes[ds]
                assert r['config']==cfg
                n_epochs=None
                if r['model']['kind'] in ['Transformer','LSTM','RNN']:
                    checkpoint=torch.load(work/'checkpoint.pt',map_location='cpu',weights_only=False)
                    n_epochs=checkpoint['completed_epochs']
                    assert n_epochs==6 and len(checkpoint['losses'])==6
                    assert checkpoint['config']==cfg['transformer']
                    assert len(checkpoint['model'])>0 and len(checkpoint['optimizer']['state'])>0
                    assert r['model']['training_windows']==9791
                    assert r['model']['rollout_steps']==1000
                    del checkpoint
                checks.append({'case':f'{ds}-{method}-{field}','passed':True,
                               'generated_records':len(array),'epochs':n_epochs,
                               'generated_sha256':sha256(work/'generated.npy')})
    gpu=json.loads((ROOT/'evidence/gpu.json').read_text())
    assert gpu['finite_gradients'] and gpu['torch_cuda']=='12.8'
    save_json(ROOT/'results/main-audit.json',{'main_experiment_passed':True,'target_complete':False,
        'case_count':len(checks),'cases':checks,'scope':'3 real datasets + classifier artifacts + 36 complete main fields. Does not cover all statistical baselines, physical latency or sensitivity sweeps.'})
    print(f'Main audit PASSED: {len(checks)} artifact cases; overall paper reproduction still incomplete.')


if __name__=='__main__': main()

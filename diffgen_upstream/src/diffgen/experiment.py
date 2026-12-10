"""CLI for resumable per-field training, synthesis, and honest comparison."""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .common import ROOT, FIELDS, config, save_json, sha256, current_field_result
from .classifier import classify
from .generators import statistical, histogram_markov
from .metrics import metrics


def run_field(dataset, method, field, cfg, device='cuda', weights=None):
    path = ROOT / 'data/processed' / (dataset + '.csv')
    frame = pd.read_csv(path)
    if len(frame) != cfg['records']:
        raise ValueError(f'input must have {cfg["records"]} records')
    x = frame[field].to_numpy(dtype='float64')
    out = ROOT / 'results/main' / dataset / method / field
    out.mkdir(parents=True, exist_ok=True)
    if weights is not None:
        checkpoint = weights / 'main' / dataset / method / field / 'checkpoint.pt'
        provenance = checkpoint.with_name('input.json')
        if provenance.exists() and json.loads(provenance.read_text())['sha256'] != sha256(path):
            raise ValueError(f'input differs from the training data for {checkpoint}')
    seed = cfg['seed'] + FIELDS.index(field)
    n = cfg['generate_records']
    route = {'route': 'continuous', 'baseline': method}
    classify_seconds = 0.
    if method == 'DiffGen':
        start = time.perf_counter()
        classifier_dir = ROOT / 'results' if weights is None else weights
        rf = joblib.load(classifier_dir / 'classifier/rf.joblib')
        route = classify(x, rf, cfg['theta'], cfg['tau'])
        classify_seconds = time.perf_counter() - start
    print(dataset, method, field, route, flush=True)
    if route['route'] == 'statistical':
        generated, info = statistical(x, n, route['distribution'], seed)
    elif route['route'] == 'categorical':
        generated, info = histogram_markov(x, n, seed)
    elif weights is not None:
        from .neural import generate_checkpoint
        generated, info = generate_checkpoint(x, n, checkpoint, device)
    else:
        from .neural import fit_generate
        generated, info = fit_generate(x, n, 'Transformer' if method == 'DiffGen' else method,
                                      cfg['transformer'], seed, out, device)
    # Store pre- and post-processing arrays. Input numeric ID values are not
    # re-encoded or snapped back to seen objects, preserving the baseline's
    # locality failure described in the paper.
    np.save(out / 'raw.npy', generated)
    if field in ['ID', 'Size']:
        generated = np.maximum(0., np.rint(generated))
    else:
        generated = np.maximum(0., generated)
    np.save(out / 'generated.npy', generated)
    result = {'dataset': dataset, 'method': method, 'field': field, 'seed': seed,
              'config': cfg, 'input_sha256': sha256(path),
              'route': route, 'classify_seconds': classify_seconds,
              'model': info, 'metrics': metrics(x, generated, cfg['evaluation']['mmd_bandwidth'], cfg['evaluation']['mmd_seed']),
              'postprocessing': 'Timestamp >= 0; ID/Size rounded to nonnegative integers; no sorting, snapping, or timestamp repair',
              'completed': True}
    save_json(out / 'result.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def collect(cfg):
    rows, timing = [], []
    for dataset_dir in sorted((ROOT / 'results/main').glob('*')):
        for method_dir in sorted(dataset_dir.glob('*')):
            arrays, seconds = {}, {}
            for field in FIELDS:
                f = method_dir / field / 'result.json'
                if not f.exists():
                    continue
                r = json.loads(f.read_text())
                if not current_field_result(r):
                    continue
                rows.append({'dataset':r['dataset'], 'method':r['method'], 'field':field, **r['metrics']})
                arrays[field] = np.load(f.parent / 'generated.npy')
                for key in ['train_seconds', 'generation_seconds']:
                    value=r['model'].get(key)
                    if value is not None:
                        seconds[key] = seconds.get(key, 0.) + value
                if r['classify_seconds'] is not None:
                    seconds['classify_seconds'] = seconds.get('classify_seconds', 0.) + r['classify_seconds']
            if len(arrays) == 3:
                pd.DataFrame(arrays)[FIELDS].to_csv(method_dir / 'generated.csv', index=False)
                timing.append({'dataset':dataset_dir.name, 'method':method_dir.name, **seconds})
    if rows:
        pd.DataFrame(rows).to_csv(ROOT / 'results/fidelity.csv', index=False)
    if timing:
        pd.DataFrame(timing).to_csv(ROOT / 'results/timing.csv', index=False)


def recompute(cfg):
    for path in sorted((ROOT/'results/main').glob('*/*/*/result.json')):
        r=json.loads(path.read_text())
        if not current_field_result(r):
            continue
        reference=ROOT/f'data/processed/{r["dataset"]}.csv'
        if sha256(reference)!=r['input_sha256']:
            raise RuntimeError(f'input changed since training: {path}')
        x=pd.read_csv(reference)[r['field']].to_numpy(dtype=float)
        y=np.load(path.parent/'generated.npy')
        r['metrics']=metrics(x,y,cfg['evaluation']['mmd_bandwidth'],cfg['evaluation']['mmd_seed'])
        r['metric_protocol']='reference_zscore_linear_rbf_v1_with_sampling_CI'
        save_json(path,r)
    collect(cfg)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['field', 'collect','recompute'])
    p.add_argument('--dataset', choices=['baleen','rocksdb','systor'])
    p.add_argument('--method', choices=['DiffGen','Transformer','LSTM','RNN'])
    p.add_argument('--field', choices=FIELDS)
    p.add_argument('--device', default='cuda')
    p.add_argument('--config')
    p.add_argument('--weights', type=Path, help='Use the extracted DiffGen weights')
    a = p.parse_args()
    cfg = config(a.config)
    if a.action == 'field':
        if not all([a.dataset,a.method,a.field]):
            p.error('field action needs --dataset, --method, --field')
        run_field(a.dataset,a.method,a.field,cfg,a.device,a.weights)
    elif a.action=='recompute':
        recompute(cfg)
    else:
        collect(cfg)

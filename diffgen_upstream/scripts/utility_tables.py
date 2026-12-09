#!/usr/bin/env python3
"""Table-3-shaped utility comparisons, with explicit scales and missing cells."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json, sha256
from diffgen.metrics import metrics


def main():
    hr_rows, latency_rows = [], []
    sources = []
    for dataset in ['baleen', 'rocksdb', 'systor']:
        path = ROOT / f'results/cache/{dataset}-curves.csv'
        curves = pd.read_csv(path)
        sources.append({'file': str(path.relative_to(ROOT)), 'sha256': sha256(path)})
        for policy, group in curves.groupby('policy'):
            reference = group[group.method == 'Real'].set_index('capacity_objects').sort_index()
            for method, values in group[group.method != 'Real'].groupby('method'):
                aligned = values.set_index('capacity_objects').loc[reference.index]
                x = reference.hit_ratio.to_numpy() * 100
                y = aligned.hit_ratio.to_numpy() * 100
                error = y - x
                result = metrics(x, y)
                hr_rows.append({
                    'dataset': dataset, 'policy': policy, 'method': method,
                    'capacity_points': len(x), 'raw_HR_MSE_pp2': float(np.mean(error**2)),
                    'raw_HR_MAE_pp': float(np.mean(abs(error))), 'raw_HR_ED_pp': float(np.linalg.norm(error)),
                    **{'reference_zscore_' + metric: result[metric] for metric in ['MSE', 'MAE', 'ED', 'MMD']},
                    'paper_protocol_match': False,
                })
    physical = pd.read_csv(ROOT / 'results/physical/object-cache-summary.csv')
    for dataset in ['baleen', 'rocksdb', 'systor']:
        for policy in ['FIFO', 'LRU', 'LFU', '2Q', 'LIRS', 'TinyLFU']:
            real_path = ROOT / f'results/physical/object/{dataset}/Real/{policy}/latencies.csv'
            real = pd.read_csv(real_path).latency_ns.to_numpy(dtype=float) / 1e6
            for method in physical[physical.dataset == dataset].method.unique():
                if method == 'Real':
                    continue
                generated_path = ROOT / f'results/physical/object/{dataset}/{method}/{policy}/latencies.csv'
                generated = pd.read_csv(generated_path).latency_ns.to_numpy(dtype=float) / 1e6
                result = metrics(real, generated)
                raw_error = generated - real
                latency_rows.append({
                    'dataset': dataset, 'policy': policy, 'method': method, 'measured_requests': len(real),
                    'real_mean_ms': float(real.mean()), 'generated_mean_ms': float(generated.mean()),
                    'absolute_mean_difference_ms': float(abs(real.mean() - generated.mean())),
                    'raw_latency_MSE_ms2': float(np.mean(raw_error**2)),
                    'raw_latency_MAE_ms': float(np.mean(abs(raw_error))),
                    **{'reference_zscore_' + metric: result[metric] for metric in ['MSE', 'MAE', 'ED', 'MMD']},
                    'real_observations_sha256': sha256(real_path),
                    'generated_observations_sha256': sha256(generated_path),
                    'paper_protocol_match': False,
                })
    pd.DataFrame(hr_rows).to_csv(ROOT / 'results/cache/utility-hr.csv', index=False)
    pd.DataFrame(latency_rows).to_csv(ROOT / 'results/physical/utility-latency.csv', index=False)
    save_json(ROOT / 'results/utility-audit.json', {
        'logical_method_policy_rows': len(hr_rows), 'measured_method_policy_rows': len(latency_rows),
        'raw_hr_units': 'percentage points', 'raw_latency_units': 'milliseconds',
        'sources': sources, 'paper_table3_equivalence': False,
        'scope': 'HR errors across five cache capacities; per-request AL comparisons on the '
                 'single-capacity measured protocol. Single-run order/caching affects latency; '
                 'estimator MMD is descriptive. No missing methods or capacities are filled.',
    })
    print(f'Utility tables saved: {len(hr_rows)} HR rows, {len(latency_rows)} measured AL rows.', flush=True)


if __name__ == '__main__':
    main()

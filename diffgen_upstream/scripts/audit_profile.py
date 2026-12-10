#!/usr/bin/env python3
"""Independently audit the complete, declared coordinate comparison profile."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.artifacts import DATASETS, METHODS, result_folder
from diffgen.common import FIELDS, save_json, sha256
from diffgen.metrics import metrics
from original_baselines import coordinate_spec, modeler_artifact_integrity


def read(path):
    return json.loads(path.read_text())


def main():
    print('Audit budget: 63 saved 10k fields, 1,260,000 RBF evaluations, six upstream raw outputs; '
          'no model training, <1 GiB RAM, hard 120 s wrapper required.', flush=True)
    plan = read(ROOT / 'configs/scale-adapted-plan.json')
    registered = {(c['dataset'], c['method']): c for c in plan['cases']}
    checks, rows, timing, sources = [], [], [], []
    for dataset in DATASETS:
        reference = ROOT / f'data/processed/{dataset}.csv'
        x = pd.read_csv(reference)
        input_hash = sha256(reference)
        for method in METHODS:
            base = result_folder(dataset, method, 'scale-adapted')
            saved = pd.read_csv(base / 'generated.csv')
            assert len(saved) == 10000 and list(saved) == FIELDS
            source_hash = sha256(base / 'generated.csv')
            source_profile = 'scale-adapted' if method in ['TRAGEN', 'JEDI'] else 'primary'
            sources.append({'dataset': dataset, 'method': method, 'profile': source_profile,
                            'source': str((base / 'generated.csv').relative_to(ROOT)), 'sha256': source_hash})
            train, generate = [], []
            for field in FIELDS:
                path = base / field
                r = read(path / 'result.json')
                y = np.load(path / 'generated.npy')
                assert r['completed'] and r['input_sha256'] == input_hash
                assert y.shape == (10000,) and np.isfinite(y).all()
                np.testing.assert_allclose(y, saved[field], rtol=1e-12, atol=1e-9)
                observed = metrics(x[field], y)
                for key, value in observed.items():
                    np.testing.assert_allclose(value, r['metrics'][key], rtol=1e-11, atol=1e-11)
                valid = not (dataset == 'systor' and method == 'TraceRAR' and field == 'Timestamp')
                rows.append({'dataset': dataset, 'method': method, 'field': field,
                             'comparison_profile': 'scale-adapted', 'source_profile': source_profile,
                             'input_compatibility_valid': valid,
                             'validity_note': '' if valid else 'Upstream unsigned IAT subtraction on nonmonotonic input; diagnostic result only.',
                             **observed})
                for bucket, key in [(train, 'train_seconds'), (generate, 'generation_seconds')]:
                    value = r.get('model', {}).get(key)
                    if value is not None:
                        bucket.append(value)
                checks.append({'dataset': dataset, 'method': method, 'field': field,
                               'source_profile': source_profile, 'array_sha256': sha256(path / 'generated.npy'),
                               'passed': True})
            timing.append({'dataset': dataset, 'method': method, 'source_profile': source_profile,
                           'train_seconds': sum(train) if train else None,
                           'generation_seconds': sum(generate) if generate else None})
            if method not in ['TRAGEN', 'JEDI']:
                continue
            upstream = ROOT / 'third_party' / ('Tragen' if method == 'TRAGEN' else 'Jedi')
            original = ROOT / f'results/scale-adapted/original/{dataset}/{method}'
            m, ready, run = [read(original / name) for name in
                             ['modeler-result.json', 'generation-readiness.json', 'generation-result.json']]
            case = registered[(dataset, method)]
            assert case['processed_sha256'] == m['processed_source_sha256'] == input_hash
            assert case['coordinates'] == coordinate_spec(x) == m['coordinate_spec'] == ready['coordinate_spec']
            assert m['execution_platform'] == 'linux' and m['returncode'] == 0 and not m['source_modified']
            assert ready['ready'] and not ready['source_modified']
            assert ready['modeler_result_sha256'] == sha256(original / 'modeler-result.json')
            assert sha256(original / 'input.csv') == m['input_sha256']
            integrity = modeler_artifact_integrity(original / 'input.csv', original / 'descriptors', method)
            assert integrity == m['descriptor_integrity'] and integrity['all_post_warmup_rows_modelled']
            stage = ROOT / ready['staged_directory']
            copied = []
            for p in upstream.glob('*.py'):
                if p.name == 'parser.py':
                    continue
                if (stage / p.name).exists():
                    assert sha256(p) == sha256(stage / p.name), p.name
                    copied.append(p.name)
            assert len(copied) >= 4
            assert run['readiness'] == ready and not run['source_modified'] and run['output_records'] == 10000
            assert run['resource_counter']['popularity_draws'] == case['initial_objects']
            bucket = 'size_draws' if method == 'TRAGEN' else 'conditional_size_draws'
            assert run['resource_counter'][bucket] == case['initial_objects']
            raw_path = ROOT / run['source_output']
            raw = pd.read_csv(raw_path, header=None, names=FIELDS).iloc[:10000].copy()
            assert len(raw) == 10000
            raw.Timestamp = ((raw.Timestamp - raw.Timestamp.iloc[0]) * ready['timestamp_scale_seconds']
                             + case['coordinates']['origin_seconds'])
            raw.Size *= ready['size_scale_bytes']
            for field in FIELDS:
                np.testing.assert_array_equal(raw[field].to_numpy(dtype=float), np.load(base / field / 'generated.npy'))
            checks.append({'dataset': dataset, 'method': method, 'phase': 'original-source-output',
                           'passed': True, 'upstream_files_unchanged': copied,
                           'raw_output_sha256': sha256(raw_path), 'descriptor_integrity': integrity,
                           'initial_objects': case['initial_objects']})
    frame = pd.DataFrame(rows)
    assert len(frame) == 63 and not frame.duplicated(['dataset', 'method', 'field']).any()
    out = ROOT / 'results/scale-adapted'
    frame.to_csv(out / 'fidelity.csv', index=False)
    pd.DataFrame(timing).to_csv(out / 'timing.csv', index=False)
    pairs = []
    for row in rows:
        if row['method'] == 'DiffGen':
            continue
        d = next(r for r in rows if (r['dataset'], r['method'], r['field']) == (row['dataset'], 'DiffGen', row['field']))
        for metric in ['MSE', 'MMD', 'ED', 'MAE']:
            a, b = d[metric], row[metric]
            pairs.append({'dataset': row['dataset'], 'baseline': row['method'], 'field': row['field'],
                          'metric': metric, 'diffgen': a, 'baseline_value': b,
                          'tie': bool(np.isclose(a, b)), 'diffgen_better': bool(a < b and not np.isclose(a, b)),
                          'included_in_valid_input_aggregate': row['input_compatibility_valid']})
    pair_frame = pd.DataFrame(pairs)
    pair_frame.to_csv(out / 'pairwise-comparisons.csv', index=False)
    valid = pair_frame[pair_frame.included_in_valid_input_aggregate]
    record = {'passed': True, 'profile': plan['protocol'], 'plan_sha256': sha256(ROOT / 'configs/scale-adapted-plan.json'),
              'verified_main_fields': 63, 'verified_upstream_generations': 6, 'metric_kernel_evaluations': 1260000,
              'checks': checks, 'trace_sources': sources, 'all_comparisons': len(pair_frame),
              'all_comparison_wins': int(pair_frame.diffgen_better.sum()), 'valid_input_comparisons': len(valid),
              'valid_input_wins': int(valid.diffgen_better.sum()), 'valid_input_ties': int(valid.tie.sum()),
              'valid_input_win_percent': float(valid.diffgen_better.mean() * 100),
              'paper_protocol_equivalence': False,
              'scope': 'Complete comparison matrix under preregistered size/time coordinates for TRAGEN and JEDI; '
                       'other methods reuse frozen primary outputs. Default failures remain preserved. '
                       'Systor TraceRAR Timestamp is retained as a diagnostic but excluded from the valid-input aggregate.'}
    save_json(out / 'output-audit.json', record)
    print(json.dumps({k: v for k, v in record.items() if k not in ['checks', 'trace_sources']}, indent=2), flush=True)


if __name__ == '__main__':
    main()

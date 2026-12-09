#!/usr/bin/env python3
"""Length experiments using upstream TraceRAR and existing original outputs."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import FIELDS, save_json, sha256
from diffgen.metrics import unequal_metrics
from original_baselines import run

LENGTHS = json.loads((ROOT / 'configs/sweep-plan.json').read_text())['lengths']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--method', choices=['TraceRAR', 'TRAGEN', 'JEDI'], required=True)
    parser.add_argument('--length', type=int, choices=LENGTHS, required=True)
    args = parser.parse_args()
    method, length = args.method, args.length
    if method != 'TraceRAR' and length > 10000:
        parser.error('An existing 10k output cannot supply a longer trace; a new upstream run is required.')
    reference = ROOT / 'data/processed/baleen.csv'
    data = pd.read_csv(reference)
    out = ROOT / f'results/sweeps/length/{method}/{length}'
    out.mkdir(parents=True, exist_ok=True)
    origin = ROOT / f'results/original/baleen/{method}'
    if method != 'TraceRAR' or length == 10000:
        source = ROOT / f'results/main/baleen/{method}/generated.csv'
        generated = pd.read_csv(source).iloc[:length].copy()
        if len(generated) != length:
            raise ValueError('The materialized upstream output is too short.')
        info = {
            'generation_seconds': None, 'output_reused': True,
            'source': str(source.relative_to(ROOT)), 'source_sha256': sha256(source),
            'timing_note': 'Existing upstream output prefix; no independent length-specific generation time.',
        }
    else:
        work = out / 'work'
        work.mkdir(exist_ok=True)
        (out / 'result').mkdir(exist_ok=True)
        for name in ['input.csv', 'cfg.csv']:
            shutil.copy2(origin / 'work' / name, work / name)
        command = [
            str(ROOT / 'build/tracerar-analysis'), '-rar', '4',
            '-reg', str(len(data) + length + 1), '-c', '2.4',
            '-cfg', str(work / 'cfg.csv'), '-nt', '1', str(work / 'input.csv'),
        ]
        returncode, seconds = run(command, work, out / 'upstream.log')
        raw_path = work / 'newtrace.csv'
        if returncode or not raw_path.exists():
            raise RuntimeError(f'Upstream TraceRAR failed with exit code {returncode}.')
        raw = pd.read_csv(raw_path)
        suffix = raw.iloc[len(data):len(data) + length]
        if len(suffix) != length:
            raise ValueError(f'Expected {length} synthesized suffix records, found {len(suffix)}.')
        times = suffix['ELAPSED_USECS.D'].to_numpy(dtype=float) / 1e6
        generated = pd.DataFrame({
            'Timestamp': times - times[0] + float(data.Timestamp.min()),
            'ID': suffix['LBA.I'].to_numpy(),
            'Size': suffix['NBLKS.I'].to_numpy() * 512,
        })
        info = {
            'generation_seconds': None, 'output_reused': False,
            'combined_analyze_generate_seconds': seconds, 'command': command,
            'returncode': returncode, 'raw_output': str(raw_path.relative_to(ROOT)),
            'raw_output_sha256': sha256(raw_path), 'upstream_records': len(raw),
            'copied_input_prefix_records': len(data), 'retained_suffix_records': length,
            'timing_note': 'Upstream combines analysis, copied input and generation; generation-only time is unavailable.',
            'evaluation_mode': 'fresh_suffix_v1',
        }
    cases = []
    for field in FIELDS:
        values = generated[field].to_numpy(dtype=float)
        if values.shape != (length,) or not np.isfinite(values).all():
            raise ValueError(f'Invalid generated {field} values.')
        np.save(out / f'{field}.npy', values)
        cases.append({
            'method': method, 'length': length, 'field': field,
            'route': {'route': 'upstream_generator'}, 'generator': info,
            'metrics': unequal_metrics(data[field].to_numpy(dtype=float), values),
            'input_sha256': sha256(reference),
        })
    generated[FIELDS].to_csv(out / 'generated.csv', index=False)
    save_json(out / 'result.json', {
        'method': method, 'length': length, 'completed': True, 'cases': cases,
        'scope': 'Same 10k input and upstream algorithm; only an independently sampled TraceRAR suffix is retained.',
    })
    print(f'Original length result saved: {method}, {length} records.', flush=True)


if __name__ == '__main__':
    main()

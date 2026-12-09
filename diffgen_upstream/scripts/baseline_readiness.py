#!/usr/bin/env python3
"""Explain upstream warmup failures from the exact frozen 10k inputs."""
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json, sha256


def main():
    datasets = []
    for dataset in ['baleen', 'rocksdb', 'systor']:
        source = ROOT / f'data/processed/{dataset}.csv'
        with source.open() as file:
            rows = list(csv.DictReader(file))
        if len(rows) != 10000:
            raise ValueError('Readiness requires the frozen 10k inputs.')
        sizes = {}
        warm_kb = 0
        first_crossing = None
        backwards = 0
        previous = None
        for index, row in enumerate(rows):
            stamp = float(row['Timestamp'])
            if previous is not None and stamp < previous:
                backwards += 1
            previous = stamp
            key = int(float(row['ID']))
            size = max(1, math.floor(float(row['Size']) / 1000))
            if key not in sizes:
                sizes[key] = size
                warm_kb += size
            if warm_kb >= 10000000 and first_crossing is None:
                first_crossing = index + 1
        datasets.append({
            'dataset': dataset, 'records': len(rows), 'input_sha256': sha256(source),
            'unique_objects': len(sizes), 'first_seen_unique_footprint_decimal_kb': warm_kb,
            'upstream_warmup_target_decimal_kb': 10000000,
            'warmup_crossed_at_record': first_crossing,
            'records_left_after_warmup': None if first_crossing is None else len(rows) - first_crossing,
            'backwards_timestamp_steps': backwards,
            'unmodified_modeler_can_finish_warmup': first_crossing is not None,
        })
    sources = {}
    for name in ['Tragen/traffic_modeler.py', 'Jedi/popularity_traffic_modeler.py']:
        path = ROOT / 'third_party' / name
        lines = path.read_text().splitlines()
        matches = [i for i, line in enumerate(lines, 1) if 'while bytes_in_cache < 10*MIL' in line]
        if len(matches) != 1:
            raise ValueError('The inspected upstream warmup implementation changed.')
        sources[name] = {'sha256': sha256(path), 'warmup_line': matches[0]}
    result = {
        'datasets': datasets, 'upstream_sources': sources,
        'mapping': 'Same adapter as original_baselines.py: floor(bytes/1000), clamp <=0 to 1 KB; '
                   'count an object size only on its first occurrence.',
        'conclusion': 'RocksDB and SYSTOR cannot reach the published modelers fixed 10GB unique-object warmup '
                      'on these frozen 10k prefixes. More compute or restarting the same command cannot fix this. '
                      'Changing the warmup, prefix or input mapping creates a distinct protocol.',
    }
    save_json(ROOT / 'results/baseline-readiness.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Measured full-trace object reads on the inventoried host filesystems."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import current_field_result, FIELDS, save_json, sha256
from diffgen.artifacts import trace_source
from process_guard import terminate_tree

POLICIES = ['FIFO', 'LRU', 'LFU', '2Q', 'LIRS', 'TinyLFU']
DATASETS = ['baleen', 'rocksdb', 'systor']
METHODS = ['Real', 'DiffGen']
ALL_METHODS = ['Real', 'DiffGen', 'JEDI', 'TraceRAR', 'TRAGEN', 'Transformer', 'LSTM', 'RNN']
BLOCK = 4096
CHUNK = 10000
WORKER_SECONDS = 100
RATIO = .06
PROTOCOL = 'full_trace_readonly_object_cache_v1'


def invoke(command, seconds=25):
    child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True)
    try:
        out, err = child.communicate(timeout=seconds)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        survivors = terminate_tree(child.pid)
        child.communicate()
        raise RuntimeError(f'Worker cancelled; surviving descendants={survivors}')
    if child.returncode:
        raise RuntimeError(f'Worker exited {child.returncode}: {err[-2000:]} {out[-1000:]}')
    return out


def source(dataset, method, profile='primary'):
    if profile != 'primary':
        return trace_source(dataset, method, profile)
    path = (ROOT / f'data/processed/{dataset}.csv' if method == 'Real'
            else ROOT / f'results/main/{dataset}/{method}/generated.csv')
    if method != 'Real':
        for field in FIELDS:
            result = json.loads((path.parent / field / 'result.json').read_text())
            if not current_field_result(result):
                raise ValueError(f'Stale field result: {dataset}/{method}/{field}')
    return path


def trace_info(dataset, method, ratio=RATIO, profile='primary'):
    path = source(dataset, method, profile)
    frame = pd.read_csv(path)
    if list(frame) != FIELDS or len(frame) != 10000:
        raise ValueError('Physical replay requires a complete three-field 10k trace.')
    ids = frame.ID.to_numpy(dtype=float)
    if not np.isfinite(ids).all() or np.any(ids < 0) or np.any(ids > 9e18) or np.any(ids != np.rint(ids)):
        raise ValueError('Object IDs must be finite, nonnegative signed-64-bit integers.')
    unique, inverse = np.unique(ids.astype(np.int64), return_inverse=True)
    reference = ROOT / f'data/processed/{dataset}.csv'
    capacity = max(10, round(pd.read_csv(reference).ID.nunique() * ratio))
    return path, unique, inverse * BLOCK, capacity


def plan():
    traces = []
    for dataset in DATASETS:
        for method in METHODS:
            path, unique, keys, capacity = trace_info(dataset, method)
            traces.append({
                'dataset': dataset, 'method': method, 'input_sha256': sha256(path),
                'records': len(keys), 'distinct_objects': len(unique), 'capacity_objects': capacity,
                'backend_bytes': len(unique) * BLOCK, 'cache_bytes': capacity * BLOCK,
            })
    count = len(traces) * len(POLICIES)
    measured = sum(t['records'] for t in traces) * len(POLICIES)
    rebuilt = sum(sum(range(0, t['records'], CHUNK)) for t in traces) * len(POLICIES)
    initialization = sum(t['backend_bytes'] for t in traces) * len(POLICIES)
    restore = sum(t['cache_bytes'] * ((t['records'] - 1) // CHUNK) for t in traces) * len(POLICIES)
    result = {
        'protocol': PROTOCOL, 'cases': count, 'traces': traces, 'policies': POLICIES,
        'measured_requests': measured, 'logical_reference_requests': measured,
        'unmeasured_prefix_state_operations': rebuilt, 'block_bytes': BLOCK,
        'request_io_bytes_upper_bound': measured * BLOCK * 2,
        'backend_initialization_bytes': initialization, 'cache_restore_bytes_upper_bound': restore,
        'peak_owned_disk_bytes': max(t['backend_bytes'] + t['cache_bytes'] for t in traces),
        'chunk_requests': CHUNK, 'worker_timeout_seconds': WORKER_SECONDS, 'case_timeout_seconds': 120,
        'estimated_measured_seconds_from_smoke': [measured * .0003, measured * .0017],
        'scope': 'Real and DiffGen on three complete 10k traces, six policies, one 6%-capacity point. '
                 'Read-only 4 KiB objects with compact sorted-ID addresses; Size and original address gaps '
                 'are not replayed. WSL/host caching and USB media differ from the paper. '
                 'This is a measured declared protocol, not the full paper latency experiment.',
    }
    save_json(ROOT / 'results/physical/object-plan.json', result)
    print(json.dumps(result, indent=2), flush=True)


def read_chunk(path, first, last):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    if [int(r['request']) for r in rows] != list(range(first, last)):
        raise ValueError(f'Incomplete physical chunk: {path}')
    if any(int(r['hit']) not in [0, 1] or int(r['latency_ns']) <= 0 for r in rows):
        raise ValueError(f'Invalid physical observations: {path}')
    return rows


def run_case(dataset, method, policy, ratio=RATIO, profile='primary'):
    started = time.perf_counter()
    path, unique, keys, capacity = trace_info(dataset, method, ratio, profile)
    out = ROOT / f'results/physical/object/{dataset}/{method}/{policy}'
    if ratio != RATIO:
        out = ROOT / f'results/physical/object-capacities/{dataset}/{method}/{capacity}/{policy}'
    if profile == 'scale-adapted' and method in ['TRAGEN', 'JEDI']:
        out = ROOT / 'results/physical/scale-adapted' / out.relative_to(ROOT / 'results/physical')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fast = Path(os.environ["DIFFGEN_CACHE_DIR"]).resolve()
        slow = Path(os.environ["DIFFGEN_BACKEND_DIR"]).resolve()
        if fast == slow:
            raise ValueError("Choose separate cache and backend directories.")
        for folder in (fast, slow):
            if os.statvfs(folder).f_bavail * os.statvfs(folder).f_frsize < 256 * 1024**2:
                raise ValueError('At least 256 MiB free space is required on both filesystems.')
        expected = {
            'protocol': PROTOCOL, 'dataset': dataset, 'method': method, 'policy': policy,
            'source_sha256': sha256(path), 'reference_sha256': sha256(ROOT / f'data/processed/{dataset}.csv'),
            'binary_sha256': sha256(ROOT / 'build/cache_replay_io'),
            'capacity_objects': capacity, 'requests': len(keys), 'distinct_objects': len(unique),
            'block_bytes': BLOCK, 'chunk_requests': CHUNK,
            'cache_dir': str(fast), 'backend_dir': str(slow),
        }
        manifest = out / 'manifest.json'
        if manifest.exists() and json.loads(manifest.read_text()) != expected:
            raise ValueError('Replay configuration changed; preserve existing observations before a new run.')
        save_json(manifest, expected)
        offsets = out / 'offsets.txt'
        offsets.write_text(''.join(f'{int(key)}\n' for key in keys))
        pd.DataFrame({'original_id': unique, 'compact_offset': np.arange(len(unique)) * BLOCK}).to_csv(
            out / 'address-map.csv', index=False)
        mapped = out / 'mapped.csv'
        pd.DataFrame({'Timestamp': np.arange(len(keys)), 'ID': keys, 'Size': BLOCK}).to_csv(mapped, index=False)
        logical = json.loads(invoke([str(ROOT / 'build/cache_replay'), str(mapped), str(capacity), policy], 25))
        rows = []
        with tempfile.TemporaryDirectory(prefix='full-object-cache-', dir=fast) as fast_name, \
                tempfile.TemporaryDirectory(prefix='full-object-backend-', dir=slow) as slow_name:
            fast_dir, slow_dir = Path(fast_name), Path(slow_name)
            for folder in [fast_dir, slow_dir]:
                (folder / '.diffgen-owned').write_text('DiffGen disposable full-trace object replay\n')
            backend = slow_dir / 'disk.bin'
            with backend.open('xb', buffering=1024 * 1024) as file:
                for i in range(len(unique)):
                    file.write(struct.pack('q', i * BLOCK) + bytes(BLOCK - 8))
                file.flush()
                os.fsync(file.fileno())
            cache = fast_dir / 'cache.bin'
            with cache.open('xb') as file:
                file.truncate(capacity * BLOCK)
            for first in range(0, len(keys), CHUNK):
                last = min(first + CHUNK, len(keys))
                chunk = out / f'chunk-{first:05d}.csv'
                if chunk.exists():
                    try:
                        rows.extend(read_chunk(chunk, first, last))
                        continue
                    except (ValueError, KeyError):
                        chunk.unlink()
                message = invoke([str(ROOT / 'build/cache_replay_io'), str(offsets), str(cache),
                                  str(slow_dir), policy, str(capacity), str(first), str(last), str(chunk)],
                                 WORKER_SECONDS)
                if 'CHUNK_OK' not in message:
                    raise RuntimeError('Physical worker did not confirm successful signed reads.')
                rows.extend(read_chunk(chunk, first, last))
                print(f'{dataset}/{method}/{policy}: {last}/{len(keys)} requests', flush=True)
        hits = sum(int(row['hit']) for row in rows)
        if len(rows) != 10000 or hits != logical['hits']:
            raise ValueError(f'Physical/logical hit counts disagree: {hits} versus {logical["hits"]}')
        observations = pd.DataFrame(rows).astype(np.int64)
        observations.to_csv(out / 'latencies.csv', index=False)
        elapsed = observations.latency_ns.to_numpy()
        save_json(out / 'result.json', {
            **expected, 'completed': True, 'hits': hits, 'hit_ratio': hits / len(rows),
            'mean_latency_ms': float(elapsed.mean() / 1e6),
            'median_latency_ms': float(np.median(elapsed) / 1e6),
            'p95_latency_ms': float(np.quantile(elapsed, .95) / 1e6),
            'total_measured_latency_ns': int(elapsed.sum()), 'matched_logical_reference': True,
            'all_read_signatures_verified': True, 'owned_data_files_removed': True,
            'latencies_sha256': sha256(out / 'latencies.csv'),
            'case_wall_seconds': time.perf_counter() - started,
            'scope': PROTOCOL + '; see results/physical/object-plan.json and docs/physical-replay.md',
        })
        print(f'Physical replay complete: {dataset}/{method}/{policy}, {hits}/10000 hits.', flush=True)


def collect():
    rows = []
    for path in sorted((ROOT / 'results/physical/object').glob('*/*/*/result.json')):
        result = json.loads(path.read_text())
        manifest = json.loads((path.parent / 'manifest.json').read_text())
        if not result['completed'] or any(result[key] != value for key, value in manifest.items()):
            raise ValueError(f'Invalid completed replay: {path}')
        if (sha256(source(result['dataset'], result['method'])) != result['source_sha256']
                or sha256(ROOT / f'data/processed/{result["dataset"]}.csv') != result['reference_sha256']
                or sha256(ROOT / 'build/cache_replay_io') != result['binary_sha256']):
            raise ValueError('Replay source, reference or executable changed.')
        data = pd.read_csv(path.parent / 'latencies.csv')
        if sha256(path.parent / 'latencies.csv') != result['latencies_sha256']:
            raise ValueError('Recorded latency file checksum mismatch.')
        if len(data) != 10000 or data.request.tolist() != list(range(10000)):
            raise ValueError('Incomplete physical request sequence.')
        if int(data.hit.sum()) != result['hits'] or int(data.latency_ns.sum()) != result['total_measured_latency_ns']:
            raise ValueError('Physical summary does not match raw observations.')
        if (not data.hit.isin([0, 1]).all() or not data.latency_ns.gt(0).all()
                or not np.isclose(data.latency_ns.mean() / 1e6, result['mean_latency_ms'])):
            raise ValueError('Invalid physical hit/latency values.')
        rows.append({key: result[key] for key in [
            'dataset', 'method', 'policy', 'capacity_objects', 'requests', 'hits', 'hit_ratio',
            'mean_latency_ms', 'median_latency_ms', 'p95_latency_ms', 'case_wall_seconds',
        ]})
    frame = pd.DataFrame(rows)
    output = ROOT / 'results/physical'
    frame.to_csv(output / 'object-cache-summary.csv', index=False)
    expected = {(d, m, p) for d in DATASETS for m in METHODS for p in POLICIES}
    found = {(row['dataset'], row['method'], row['policy']) for row in rows}
    save_json(output / 'object-audit.json', {
        'protocol': PROTOCOL, 'verified_cases': len(rows), 'required_core_cases': len(expected),
        'verified_measured_requests': len(rows) * 10000, 'core_cases_complete': expected.issubset(found),
        'missing_cases': sorted(expected - found), 'paper_physical_latency_complete': False,
        'scope': 'Full 10k records per case, two methods and one capacity. Other methods, capacities, '
                 'Size/operation mapping, exact HDD type and host-cache isolation remain unresolved.',
    })
    print(f'Physical observations verified: {len(rows)}/{len(expected)} cases, {len(rows)*10000} requests.')


def main():
    def cancelled(_signal, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, cancelled)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['plan', 'case', 'collect'])
    parser.add_argument('--dataset', choices=DATASETS)
    parser.add_argument('--method', choices=ALL_METHODS)
    parser.add_argument('--capacity-ratio', type=float, choices=[.02,.04,.06,.08,.10], default=RATIO)
    parser.add_argument('--policy', choices=POLICIES)
    parser.add_argument('--profile', choices=['primary', 'scale-adapted'], default='primary')
    args = parser.parse_args()
    if args.action == 'plan':
        plan()
    elif args.action == 'collect':
        collect()
    elif not (args.dataset and args.method and args.policy):
        parser.error('case requires --dataset, --method and --policy')
    else:
        run_case(args.dataset, args.method, args.policy, args.capacity_ratio, args.profile)


if __name__ == '__main__':
    main()

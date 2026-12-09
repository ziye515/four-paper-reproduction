#!/usr/bin/env python3
"""Download actual trace prefixes, preserve source bytes and document the mapping.

Only the official 10,000-record RocksDB sample and a 10,000-record Baleen
prefix are downloaded. No random or synthetic replacement for unavailable data.
SYSTOR accepts a locally downloaded official CSV after its license is accepted.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import save_json, sha256

N = 10000
SOURCES = {
    'rocksdb': 'https://zenodo.org/records/4031745/files/ssdtrace-sample',
    'baleen': 'https://ftp.pdl.cmu.edu/pub/datasets/Baleen24/storage/201910/Region1/full_0_0.1.trace',
}


def fetch_prefix(name):
    raw = ROOT / 'data/raw' / (name + '-first10000.txt')
    raw.parent.mkdir(parents=True, exist_ok=True)
    # Atomic replacement prevents a timeout from being mistaken for a full input.
    if raw.exists() and sum(1 for _ in raw.open()) == N:
        return raw
    tmp = raw.with_suffix('.download')
    start = time.monotonic()
    with urllib.request.urlopen(SOURCES[name], timeout=30) as response, tmp.open('wb') as out:
        for i in range(N):
            line = response.readline()
            if not line:
                raise ValueError(f'{name}: source ended at {i} records, need {N}')
            out.write(line)
            if time.monotonic() - start > 110:
                raise TimeoutError('110-second per-download deadline')
    tmp.replace(raw)
    return raw


def prepare(name, source=None):
    raw = Path(source) if source else fetch_prefix(name)
    output = ROOT / 'data/processed' / (name + '.csv')
    output.parent.mkdir(parents=True, exist_ok=True)
    rows, missing = [], 0
    with raw.open() as f:
        if name == 'baleen':
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                block, offset, size, ts, op, pipeline, namespace, user = line.split()
                rows.append([float(ts), int(block), int(size)])
                if len(rows) == N:
                    break
            mapping = {'Timestamp': 'op_time, column 4, seconds since Unix epoch',
                       'ID': 'block_id, column 1 (NOT independently remapped)',
                       'Size': 'io_size, column 3, bytes',
                       'subtrace': '201910/Region1/full_0_0.1.trace, original file order'}
        elif name == 'rocksdb':
            for line in f:
                if not line.strip():
                    continue
                parts = line.split()
                ts = float(parts[3])  # blkparse decimal seconds, preserving order
                address = re.search(r'\s(\d+)\s*\+\s*(\d+)', line)
                sector, sectors = (int(address[1]), int(address[2])) if address else (0, 0)
                missing += address is None
                rows.append([ts, sector, sectors * 512])
                if len(rows) == N:
                    break
            mapping = {'Timestamp': 'blkparse timestamp, seconds, column 4',
                       'ID': 'SectorNumber (LBA)', 'Size': 'I/O sector count * 512 bytes',
                       'events_without_address': 'ID=0 and Size=0; original event rows retained',
                       'events_without_address_count': missing,
                       'subtrace': 'official ssdtrace-sample, first 10000 records (no event filtering)'}
        elif name == 'systor':
            reader = csv.DictReader(f)
            # Official Fujitsu SYSTOR'17 CSV schema; fail if a different format is given.
            fields = {k.strip().lower(): k for k in reader.fieldnames}
            expected = ['timestamp', 'offset', 'size']
            if not all(k in fields for k in expected):
                raise ValueError(f'Expected official CSV {expected}; got {reader.fieldnames}')
            for r in reader:
                rows.append([float(r[fields['timestamp']]), int(r[fields['offset']]), int(r[fields['size']])])
                if len(rows) == N:
                    break
            mapping = {'Timestamp': 'Timestamp, Unix seconds (fraction accurate to microseconds)',
                       'ID': 'Offset (bytes)', 'Size': 'Size (bytes)',
                       'subtrace': str(raw), 'units_evidence': 'evidence/systor-README.txt, section 3'}
            evidence=ROOT/'evidence/systor-download.json'
            if evidence.exists():
                mapping['archive_member']=json.loads(evidence.read_text())['archive_member']
        else:
            raise ValueError(name)
    if len(rows) != N:
        raise ValueError(f'{name}: only {len(rows)} records, refusing to fabricate the rest')
    with output.open('w') as out:
        w = csv.writer(out)
        w.writerow(['Timestamp', 'ID', 'Size'])
        w.writerows(rows)
    manifest = {'dataset': name, 'records': N, 'raw_path': str(raw.relative_to(ROOT)) if raw.is_relative_to(ROOT) else str(raw),
                'raw_sha256': sha256(raw), 'processed_sha256': sha256(output),
                'source_url': SOURCES.get(name, 'https://iotta.snia.org/traces/block-io/4964'),
                'field_mapping': mapping,
                'paper_ambiguity': 'DiffGen does not identify the exact source subtrace or the mapping of ID; this chosen mapping is explicit, not claimed to be the authors exact input.'}
    save_json(ROOT / 'data/processed' / (name + '.manifest.json'), manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('dataset', choices=['baleen', 'rocksdb', 'systor'])
    p.add_argument('--source', type=Path)
    a = p.parse_args()
    prepare(a.dataset, a.source)

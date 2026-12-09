#!/usr/bin/env python3
"""Hash-verified source/results archive; excludes environments and credentials."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import current_field_result, save_json, sha256

CAP = 96 * 1024**2
FILES = 4000


def coverage(selected):
    names = {str(path.relative_to(ROOT)) for path in selected}
    datasets = ['baleen', 'rocksdb', 'systor']
    methods = ['DiffGen', 'JEDI', 'TraceRAR', 'TRAGEN', 'Transformer', 'LSTM', 'RNN']
    fields = ['Timestamp', 'ID', 'Size']
    main = [f'results/main/{dataset}/{method}/{field}/generated.npy'
            for dataset in datasets for method in methods for field in fields]
    length = [f'results/sweeps/length/{method}/{size}/{field}.npy'
              for method in methods for size in [5000, 10000, 15000, 20000, 25000]
              for field in fields]
    materialized_main = [name for name in main
                         if (ROOT / name).with_name('result.json').exists()
                         and current_field_result(json.loads(
                             (ROOT / name).with_name('result.json').read_text()))]
    materialized_length = [name for name in length
                           if (ROOT / name).with_name('result.json').exists()
                           and json.loads((ROOT / name).with_name('result.json').read_text()).get('completed')]
    missing_available = [name for name in materialized_main + materialized_length if name not in names]
    return {
        'main_generated_arrays_included': sum(name in names for name in main),
        'main_generated_arrays_required': len(main),
        'main_generated_arrays_missing': [name for name in main if name not in names],
        'length_generated_arrays_included': sum(name in names for name in length),
        'length_generated_arrays_required': len(length),
        'length_generated_arrays_missing': [name for name in length if name not in names],
        'materialized_main_fields': len(materialized_main),
        'materialized_length_fields': len(materialized_length),
        'materialized_arrays_missing': missing_available,
        'all_materialized_output_arrays_included': not missing_available,
        'checkpoints_included': False,
        'local_mirror_may_be_partial': True,
    }


def files():
    selected = set()
    for directory in ['src', 'scripts', 'tests', 'configs', 'docs', 'data/processed']:
        for path in (ROOT / directory).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                selected.add(path)
    for name in ['README.md', 'RESULTS.md', 'requirements.txt']:
        selected.add(ROOT / name)
    for path in (ROOT / 'evidence').iterdir():
        if path.suffix in ['.json', '.txt', '.patch'] and path.stat().st_size < 300000:
            selected.add(path)
    for path in (ROOT / 'logs').glob('*status.json'):
        selected.add(path)
    for path in (ROOT / 'results').rglob('*'):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(ROOT / 'results')
        if any(part in ['release', 'work', 'generation', 'descriptors'] for part in relative.parts):
            continue
        if path.suffix in ['.json', '.csv', '.npy', '.md', '.svg', '.pdf', '.png']:
            if path.name in ['latencies.csv', 'mapped.csv', 'address-map.csv'] or path.name.startswith('chunk-'):
                continue
            selected.add(path)
    for path in (ROOT / 'third_party').rglob('*'):
        if not path.is_file() or any(part in ['.git', '__pycache__', 'data'] for part in path.parts):
            continue
        if path.suffix in ['.py', '.cpp', '.cc', '.c', '.h', '.hpp', '.md', '.sh', '.patch'] or path.name == 'Makefile':
            selected.add(path)
    result = sorted(selected)
    if any(path.is_symlink() or not path.resolve().is_relative_to(ROOT) for path in result):
        raise ValueError('Archive sources must be regular project-local files.')
    total = sum(path.stat().st_size for path in result)
    if len(result) > FILES or total > CAP:
        raise ValueError(f'Archive exceeds fixed budget: {len(result)} files, {total} bytes.')
    print(f'Archive budget: {len(result)}/{FILES} files, {total}/{CAP} uncompressed bytes.', flush=True)
    return result


def create():
    selected = files()
    inventory = coverage(selected)
    if not inventory['all_materialized_output_arrays_included']:
        raise ValueError('Archive source lacks arrays for materialized runs; build on the complete VM.')
    out = ROOT / 'results/release'
    out.mkdir(exist_ok=True)
    manifest = {
        'files': [{'path': str(path.relative_to(ROOT)), 'size': path.stat().st_size,
                   'sha256': sha256(path)} for path in selected],
        'coverage': inventory,
        'file_count_cap': FILES, 'uncompressed_byte_cap': CAP,
        'scope': 'Source, frozen processed data, result arrays/tables, figure sources/exports and status evidence. '
                 'No environments, private downloader scripts, credentials, raw 10M-step logs, per-request '
                 'latency CSV or large model checkpoints. Those remain on the original VM. '
                 'Missing upstream baselines and paper-equivalent hardware protocol are not claimed complete.',
        'target_complete': False,
    }
    save_json(out / 'archive-manifest.json', manifest)
    target = out / 'DiffGen-source-results.zip'
    temporary = target.with_suffix('.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        for path in selected:
            archive.write(path, str(path.relative_to(ROOT)))
        archive.write(out / 'archive-manifest.json', 'archive-manifest.json')
    temporary.replace(target)
    print('Created', target.name, target.stat().st_size, sha256(target), flush=True)
    verify(target)


def verify(path):
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) > FILES + 1:
            raise ValueError('Archive exceeds file count cap.')
        if sum(info.file_size for info in archive.infolist()) > CAP + 2 * 1024**2:
            raise ValueError('Archive exceeds uncompressed byte cap plus manifest allowance.')
        manifest = json.loads(archive.read('archive-manifest.json'))
        names = {record['path'] for record in manifest['files']} | {'archive-manifest.json'}
        if set(archive.namelist()) != names or len(archive.namelist()) != len(names):
            raise ValueError('Archive has unmanifested or duplicate entries.')
        for record in manifest['files']:
            data = archive.read(record['path'])
            if len(data) != record['size'] or hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError(f'Archive entry differs: {record["path"]}')
    print(f'Archive verified: {len(manifest["files"])} source/result entries.', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['create', 'verify'])
    parser.add_argument('--path', type=Path, default=ROOT / 'results/release/DiffGen-source-results.zip')
    args = parser.parse_args()
    create() if args.action == 'create' else verify(args.path)


if __name__ == '__main__':
    main()

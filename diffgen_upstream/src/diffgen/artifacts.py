"""Resolve a preregistered comparison profile without replacing primary runs."""
import json

from .common import FIELDS, ROOT, current_field_result

DATASETS = ['baleen', 'rocksdb', 'systor']
METHODS = ['DiffGen', 'TraceRAR', 'TRAGEN', 'JEDI', 'Transformer', 'LSTM', 'RNN']
PROFILES = ['primary', 'scale-adapted']


def result_folder(dataset, method, profile='primary'):
    if dataset not in DATASETS or method not in METHODS or profile not in PROFILES:
        raise ValueError('Unknown dataset, method or comparison profile')
    prefix = 'results/scale-adapted/main' if profile == 'scale-adapted' and method in ['TRAGEN', 'JEDI'] else 'results/main'
    return ROOT / prefix / dataset / method


def trace_source(dataset, method, profile='primary'):
    if method == 'Real':
        return ROOT / f'data/processed/{dataset}.csv'
    folder = result_folder(dataset, method, profile)
    for field in FIELDS:
        record = json.loads((folder / field / 'result.json').read_text())
        if not current_field_result(record):
            raise ValueError(f'Incomplete or obsolete field: {folder}/{field}')
    return folder / 'generated.csv'

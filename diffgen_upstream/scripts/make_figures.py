#!/usr/bin/env python3
"""Source-grounded paper comparison figures; no training or simulated values."""
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from diffgen.common import FIELDS, save_json, sha256

OUT = ROOT / 'results/figures'
METHODS = ['DiffGen', 'JEDI', 'TraceRAR', 'TRAGEN', 'Transformer', 'LSTM', 'RNN']
DATASETS = ['baleen', 'rocksdb', 'systor']
COLORS = dict(zip(['Real', *METHODS],
                 ['#222222', '#27866f', '#4c78a8', '#ae7699', '#d78b3d',
                  '#559eaa', '#78628e', '#858585']))
FIELD_COLORS = {'Timestamp': '#4c78a8', 'ID': '#27866f', 'Size': '#d78b3d'}
FIGURES = []
mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 8,
    'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7,
    'legend.frameon': False, 'legend.fontsize': 6.5, 'svg.fonttype': 'none',
    'pdf.fonttype': 42, 'savefig.facecolor': 'white', 'figure.facecolor': 'white',
})


def load(name):
    return pd.read_csv(ROOT / name)


def legend(fig, axes, columns=4):
    handles, labels = [], []
    for axis in np.asarray(axes).ravel():
        h, l = axis.get_legend_handles_labels()
        for handle, label in zip(h, l):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    if labels:
        fig.legend(handles, labels, ncol=columns, loc='outside lower center')


def save(fig, name, title, data, source_files, note):
    fig.suptitle(title, fontsize=10, fontweight='bold')
    fig.canvas.draw()
    source = OUT / f'{name}-source.csv'
    data.to_csv(source, index=False)
    outputs = []
    for extension in ['svg', 'pdf', 'png']:
        path = OUT / f'{name}.{extension}'
        fig.savefig(path, dpi=200)
        outputs.append({'file': str(path.relative_to(ROOT)), 'sha256': sha256(path)})
    inputs = [{'file': str(Path(path)), 'sha256': sha256(ROOT / path)} for path in source_files]
    FIGURES.append({
        'name': name, 'title': title, 'source_rows': len(data),
        'source_data': str(source.relative_to(ROOT)), 'source_sha256': sha256(source),
        'inputs': inputs, 'outputs': outputs, 'note': note,
        'single_run': True, 'invented_error_bars': False,
    })
    plt.close(fig)
    print('Saved figure', name, flush=True)


def classifier():
    path = 'results/classifier/classifier_metrics.json'
    record = json.loads((ROOT / path).read_text())
    rows = [{'model': model, 'condition': condition, 'accuracy': info[condition + '_accuracy'],
             'test_cases': record['test_cases']}
            for model, info in record['results'].items()
            for condition in ['clean', 'uniform', 'exponential']]
    data = pd.DataFrame(rows)
    fig, axis = plt.subplots(figsize=(7.2, 3.3), layout='constrained')
    models = list(record['results'])
    x = np.arange(len(models))
    for i, (condition, color) in enumerate(zip(['clean', 'uniform', 'exponential'],
                                               ['#4c78a8', '#84b3a4', '#dba671'])):
        y = data[data.condition == condition].set_index('model').loc[models, 'accuracy']
        axis.bar(x + (i - 1) * .24, y * 100, .23, label=condition.title(), color=color)
    axis.set(xticks=x, xticklabels=models, ylim=(0, 100), ylabel='Test accuracy (%)')
    axis.grid(axis='y', alpha=.15)
    legend(fig, [axis], 3)
    save(fig, 'fig04-classifier', 'Classifier robustness on the frozen 32-distribution corpus',
         data, [path], 'n=1920 test arrays per condition, one 70/30 split; no training-seed uncertainty.')


def fidelity():
    path = 'results/fidelity.csv'
    data = load(path)
    fig, axes = plt.subplots(4, 3, figsize=(10.2, 9.1), layout='constrained')
    for row, metric in enumerate(['MSE', 'MMD', 'ED', 'MAE']):
        transformed = np.log10(1 + data[metric].to_numpy())
        normalizer = Normalize(vmin=0, vmax=max(float(np.max(transformed)), .1))
        for col, dataset in enumerate(DATASETS):
            axis = axes[row, col]
            values = data[data.dataset == dataset].pivot(index='method', columns='field', values=metric)
            values = values.reindex(index=METHODS, columns=FIELDS)
            matrix = np.ma.masked_invalid(np.log10(1 + values.to_numpy()))
            cmap = mpl.colormaps['YlGnBu'].copy()
            cmap.set_bad('#ededed')
            axis.imshow(matrix, aspect='auto', cmap=cmap, norm=normalizer)
            for i in range(len(METHODS)):
                for j in range(len(FIELDS)):
                    value = values.iloc[i, j]
                    label = 'missing' if pd.isna(value) else f'{value:.2g}'
                    dark = np.isfinite(value) and normalizer(np.log10(1 + value)) > .65
                    axis.text(j, i, label, ha='center', va='center',
                              color='white' if dark else '#333333', fontsize=6)
            axis.set(xticks=range(3), xticklabels=FIELDS,
                     yticks=range(7), yticklabels=METHODS if col == 0 else [])
            axis.set_title(dataset.title() + ' | ' + metric)
            if col == 0:
                axis.set_ylabel(metric, fontweight='bold')
    save(fig, 'fig05-fidelity', 'Observed fidelity; missing methods and anomalies retained',
         data, [path], 'Cells show raw metric values; color uses log10(1+value) per metric. '
         'Reference-only Z-score; linear RBF MMD. SYSTOR TraceRAR timestamp anomaly is retained.')


def cache():
    paths = [f'results/cache/{dataset}-curves.csv' for dataset in DATASETS]
    data = pd.concat([load(path) for path in paths], ignore_index=True)
    fig, axes = plt.subplots(3, 6, figsize=(10.2, 6.8), layout='constrained')
    for row, dataset in enumerate(DATASETS):
        for col, policy in enumerate(['FIFO', 'LRU', 'LFU', '2Q', 'LIRS', 'TinyLFU']):
            axis = axes[row, col]
            current = data[(data.dataset == dataset) & (data.policy == policy)]
            for method in ['Real', *METHODS]:
                values = current[current.method == method].sort_values('capacity_objects')
                if values.empty:
                    continue
                axis.plot(values.capacity_objects, values.hit_ratio * 100,
                          marker='o', markersize=2, linewidth=1, label=method, color=COLORS[method])
            axis.set_title(policy)
            axis.set_ylim(-2, 102)
            axis.grid(alpha=.15)
            if col == 0:
                axis.set_ylabel(dataset.title() + '\nHit ratio (%)')
            if row == 2:
                axis.set_xlabel('Cache objects')
    legend(fig, axes, 8)
    save(fig, 'fig06-logical-cache', 'Actual CacheSim policies: object-cache hit curves',
         data, paths, 'n=10000 logical requests per configuration; five reference-derived capacities. '
         'Policy CPU time is not disk latency.')


def latency():
    path = 'results/physical/object-cache-summary.csv'
    data = load(path)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6), layout='constrained')
    policies = ['FIFO', 'LRU', 'LFU', '2Q', 'LIRS', 'TinyLFU']
    for axis, dataset in zip(axes, DATASETS):
        current = data[data.dataset == dataset]
        for method in ['Real', 'DiffGen']:
            values = current[current.method == method].set_index('policy').reindex(policies)
            axis.plot(range(6), values.mean_latency_ms, marker='o', linewidth=1.2,
                      markersize=3, color=COLORS[method], label=method)
        axis.set_title(dataset.title())
        axis.set_xticks(range(6), policies, rotation=35, ha='right')
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.15)
    axes[0].set_ylabel('Mean measured request latency (ms)')
    legend(fig, axes, 2)
    save(fig, 'fig06-measured-latency', 'Measured full-trace file I/O under the declared object protocol',
         data, [path], '10000 measured requests per point; six policies, 6% object capacity, one trial. '
         '4KiB read-only objects on SSD/USB through WSL. Other methods/capacities are not implied.')


def runtime():
    path = 'results/timing.csv'
    data = load(path)
    fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.2), layout='constrained')
    for col, dataset in enumerate(DATASETS):
        current = data[data.dataset == dataset].set_index('method').reindex(METHODS)
        for row, key in enumerate(['train_seconds', 'generation_seconds']):
            axis = axes[row, col]
            values = current[key].to_numpy()
            good = np.isfinite(values) & (values > 0)
            axis.bar(np.arange(7)[good], values[good], color=[COLORS[m] for m in np.asarray(METHODS)[good]])
            for index in np.where(~good)[0]:
                axis.text(index, .03, 'n/a', rotation=90, ha='center',
                          transform=axis.get_xaxis_transform(), fontsize=6, color='#777777')
            axis.set_xticks(range(7), METHODS, rotation=50, ha='right')
            axis.set_title(dataset.title())
            axis.set_yscale('log')
            if col == 0:
                axis.set_ylabel(('Training' if row == 0 else 'Generation') + ' wall time (s, log)')
            axis.grid(axis='y', alpha=.15)
    save(fig, 'fig07-runtime', 'Observed runtime on this implementation and hardware',
         data, [path], 'Single run; GPU neural timings and CPU upstream generator timings are different '
         'hardware pathways. Missing train/generation separation is n/a.')


def lengths():
    path = 'results/length-sensitivity.csv'
    data = load(path)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.9), layout='constrained')
    for axis, field in zip(axes.ravel()[:3], FIELDS):
        for method in METHODS:
            values = data[(data.method == method) & (data.field == field)].sort_values('length')
            if values.empty:
                continue
            axis.plot(values.length / 1000, values.quantile_MSE_full, marker='o', markersize=3,
                      linewidth=1, label=method, color=COLORS[method])
        axis.set(title=field, xlabel='Generated records (thousands)', ylabel='Full-quantile MSE')
        axis.set_yscale('symlog', linthresh=.01)
        axis.grid(alpha=.15)
    axis = axes.ravel()[3]
    for method in METHODS:
        selected = data[data.method == method]
        points = []
        for length, group in selected.groupby('length'):
            if len(group) == 3 and group.generation_seconds.notna().all():
                points.append((length / 1000, group.generation_seconds.sum()))
        if points:
            x, y = np.asarray(points).T
            axis.plot(x, y, marker='o', markersize=3, color=COLORS[method],
                      linestyle='-' if method in ['DiffGen', 'Transformer', 'LSTM', 'RNN'] else 'none')
    axis.set(title='Measured generation time only', xlabel='Generated records (thousands)',
             ylabel='Joint generation seconds')
    axis.set_yscale('log')
    axis.grid(alpha=.15)
    legend(fig, axes, 4)
    save(fig, 'fig08-length', 'Baleen length sensitivity with explicit timing coverage',
         data, [path], 'Fidelity uses full empirical quantile-MSE, not an assumed paper MSE definition. '
         '15k/20k upstream prefixes have no separate generation timing; no interpolation or extrapolation fills it.')


def routing():
    path = 'results/routing-sensitivity.csv'
    data = load(path)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), layout='constrained')
    for row, parameter in enumerate(['theta', 'tau']):
        for field in FIELDS:
            current = data[(data.parameter == parameter) & (data.field == field)].sort_values('value')
            for col, metric in enumerate(['MSE', 'generation_seconds']):
                axes[row, col].plot(current.value * 100, current[metric], marker='o', markersize=2.5,
                                    linewidth=1.2, color=FIELD_COLORS[field], label=field)
        for col, metric in enumerate(['MSE', 'generation_seconds']):
            axes[row, col].set(xlabel=f'{parameter} (%)',
                              ylabel='Ordered normalized MSE' if metric == 'MSE' else 'Generation time (s)')
            axes[row, col].grid(alpha=.15)
    legend(fig, axes, 3)
    save(fig, 'fig09-10-routing', 'Routing thresholds on the frozen Baleen input',
         data, [path], 'Unchanged routes reuse the same deterministic output and measured time; '
         'points are not independent timing repeats. Flat theta curves are retained.')


def parameters():
    path = 'results/parameter-study.csv'
    data = load(path)
    names = ['layers', 'epochs', 'd_model', 'heads', 'feedforward', 'window', 'step']
    fig, axes = plt.subplots(2, 4, figsize=(9.5, 5.0), layout='constrained')
    for axis, name in zip(axes.ravel(), names):
        values = data[data.parameter == name].sort_values('value')
        axis.plot(values.value, values.final_train_MSE, color='#4c78a8', marker='o', markersize=3)
        paper = values.paper_optimal.iloc[0]
        axis.axvline(paper, color='#d78b3d', linestyle=':', linewidth=1, label='Paper default')
        axis.set(title=name, xlabel='Parameter value', ylabel='Final training MSE')
        axis.set_yscale('log')
        axis.grid(alpha=.15)
    axes.ravel()[-1].axis('off')
    axes.ravel()[-1].text(.02, .9, '26 configurations\n45 observed loss points\n10k input records\n'
                         'One fixed seed\n\nTraining loss does not\nmeasure generalization.',
                         va='top', fontsize=8, linespacing=1.6)
    legend(fig, axes, 1)
    save(fig, 'table02-parameters', 'Actual hyperparameter loss curves; defaults are not retuned',
         data, [path], 'Epoch 1-15 points come from one 15-epoch trajectory. '
         'Other parameter values use six epochs. No held-out optimality claim.')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in [classifier, fidelity, cache, latency, runtime, lengths, routing, parameters]:
        draw()
    save_json(OUT / 'manifest.json', {
        'figure_count': len(FIGURES), 'backend': 'python-matplotlib', 'figures': FIGURES,
        'generator_sha256': sha256(Path(__file__)),
        'protocol': 'Independent frozen-input reproduction; paper-equivalent metrics unproven.',
    })
    lines = ['# Reproduction Figures', '',
             'Every figure is based on saved observations. Missing values and single-run limits are retained.', '']
    for figure in FIGURES:
        lines += [f'## {figure["title"]}', '', f'![{figure["title"]}]({figure["name"]}.png)', '',
                  figure['note'], '', f'Source data: `{figure["name"]}-source.csv`.', '']
    (OUT / 'README.md').write_text('\n'.join(lines))
    print(f'Created {len(FIGURES)} figures, each with SVG/PDF/PNG and source CSV.', flush=True)


if __name__ == '__main__':
    main()

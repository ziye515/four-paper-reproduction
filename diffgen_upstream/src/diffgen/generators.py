import time
import warnings

import numpy as np
from scipy import stats

from .classifier import normalize


def statistical(x, n, distribution, seed):
    rng = np.random.default_rng(seed)
    z = normalize(x)
    dist = getattr(stats, distribution)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        params = dist.fit(z, method='MLE')
    train_seconds = time.perf_counter() - start
    start = time.perf_counter()
    generated = dist.rvs(*params, size=n, random_state=rng)
    generation_seconds = time.perf_counter() - start
    if not np.isfinite(generated).all():
        raise ValueError('fitted distribution generated nonfinite values')
    scale = np.std(x) or 1.
    return generated * scale + np.mean(x), {
        'kind': 'scipy_MLE', 'distribution': distribution,
        'params_in_zscore_space': list(map(float, params)),
        'train_seconds': train_seconds, 'generation_seconds': generation_seconds}


def histogram_markov(x, n, seed):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    values, codes, counts = np.unique(x, return_inverse=True, return_counts=True)
    k = len(values)
    sturges = int(np.ceil(np.log2(len(x)) + 1))
    iqr = np.subtract(*np.percentile(x, [75, 25]))
    width = 2 * iqr * len(x) ** (-1/3)
    fd = int(np.ceil(np.ptp(x) / width)) if width > 0 else 1
    bins = max(1, min(k, max(sturges, fd)))
    # Hierarchical interval/value probabilities, followed by exact-state Markov
    # transitions as in Table 1. Sparse counts avoid a quadratic dense matrix.
    edges = np.linspace(np.min(x), np.max(x), bins + 1) if k > 1 else np.array([values[0]-.5, values[0]+.5])
    value_bins = np.clip(np.searchsorted(edges, values, side='right') - 1, 0, len(edges)-2)
    interval_counts = np.bincount(value_bins, weights=counts, minlength=len(edges)-1)
    interval_prob = interval_counts / len(x)
    conditional = {}
    for b in np.flatnonzero(interval_counts):
        idx = np.flatnonzero(value_bins == b)
        conditional[int(b)] = (idx, counts[idx] / counts[idx].sum())
    transitions = [{} for _ in values]
    for a, b in zip(codes[:-1], codes[1:]):
        transitions[a][int(b)] = transitions[a].get(int(b), 0) + 1
    transition_arrays = {}
    for state, row in enumerate(transitions):
        if row:
            keys = np.array(list(row), dtype=int)
            p = np.array(list(row.values()), dtype=float)
            transition_arrays[state] = (keys, p / p.sum())
    train_seconds = time.perf_counter() - start

    def marginal():
        b = int(rng.choice(len(interval_prob), p=interval_prob))
        idx, p = conditional[b]
        return int(rng.choice(idx, p=p))

    start = time.perf_counter()
    state = marginal()
    out = np.empty(n)
    for i in range(n):
        out[i] = values[state]
        if state in transition_arrays:
            idx, p = transition_arrays[state]
            state = int(rng.choice(idx, p=p))
        else:
            state = marginal()
    return out, {'kind': 'histogram_markov', 'unique_values': k,
                 'sturges_bins': sturges, 'freedman_diaconis_bins': fd,
                 'effective_bins': bins, 'transition_edges': sum(map(len, transitions)),
                 'train_seconds': train_seconds, 'generation_seconds': time.perf_counter()-start}

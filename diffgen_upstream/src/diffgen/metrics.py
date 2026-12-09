"""Explicit evaluation conventions; no hidden rescaling of synthetic data."""
import numpy as np


def metrics(reference, generated, bandwidth=1., seed=817):
    ref = np.asarray(reference, dtype=np.float64)
    gen = np.asarray(generated, dtype=np.float64)
    if len(ref) != len(gen) or len(ref) < 2:
        raise ValueError('need equally sized nonempty evaluation arrays')
    if not (np.isfinite(ref).all() and np.isfinite(gen).all()):
        raise ValueError('nonfinite evaluation data')
    mu, sigma = ref.mean(), ref.std() or 1.
    x, y = (ref-mu)/sigma, (gen-mu)/sigma
    delta = x-y
    rng = np.random.default_rng(seed)
    # Gretton linear-time unbiased estimator: n/2 pairs, four RBF terms each.
    # Uses every point (one excluded for odd N); avoids an N*N kernel matrix.
    xp, yp = x[rng.permutation(len(x))], y[rng.permutation(len(y))]
    m = len(x) // 2
    x1, x2, y1, y2 = xp[:2*m:2], xp[1:2*m:2], yp[:2*m:2], yp[1:2*m:2]
    kernel = lambda a,b: np.exp(-((a-b)**2)/(2*bandwidth**2))
    h = kernel(x1,x2)+kernel(y1,y2)-kernel(x1,y2)-kernel(x2,y1)
    mmd2 = float(np.mean(h))
    mmd2_se = float(np.std(h,ddof=1)/np.sqrt(m)) if m>1 else 0.
    return {'MSE': float(np.mean(delta**2)), 'MAE': float(np.mean(np.abs(delta))),
            'ED': float(np.linalg.norm(delta)), 'MMD2_unbiased': mmd2,
            'MMD': float(np.sqrt(max(0., mmd2))),
            'MMD2_standard_error':mmd2_se,
            'MMD2_CI95_lower':mmd2-1.96*mmd2_se,
            'MMD2_CI95_upper':mmd2+1.96*mmd2_se,
            'sorted_MSE': float(np.mean((np.sort(x)-np.sort(y))**2)),
            'raw_MSE': float(np.mean((ref-gen)**2)),
            'raw_MAE': float(np.mean(np.abs(ref-gen))),
            'reference_mean': float(mu), 'reference_std': float(sigma),
            'generated_mean': float(gen.mean()), 'generated_std': float(gen.std()),
            'reference_unique': len(np.unique(ref)), 'generated_unique': len(np.unique(gen)),
            'count': len(ref), 'rbf_bandwidth': bandwidth, 'kernel_evaluations': m*4}


def unequal_metrics(x, y):
    """Compare full empirical distributions without importing neural models."""
    n = min(len(x), len(y))
    rng = np.random.default_rng(817)
    ix = rng.choice(len(x), n, replace=False)
    iy = rng.choice(len(y), n, replace=False)
    result = metrics(x[ix], y[iy])
    quantiles = np.linspace(0, 1, 10001)
    sigma = x.std() or 1.
    result['quantile_MSE_full'] = float(np.mean(
        ((np.quantile(x, quantiles) - np.quantile(y, quantiles)) / sigma)**2))
    for key in ['MSE', 'MAE', 'ED', 'raw_MSE', 'raw_MAE', 'sorted_MSE']:
        result.pop(key, None)
    result['original_count'] = len(x)
    result['generated_count'] = len(y)
    result['protocol_note'] = ('Full empirical quantile-MSE on 10001 quantiles; MMD uses deterministic '
                               'equal-size subsets. Paper Fig.8 does not state its unequal-length MSE definition.')
    return result

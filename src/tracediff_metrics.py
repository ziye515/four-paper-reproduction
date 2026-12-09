"""Shared NumPy and SciPy metrics for TraceDiff rollouts."""

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance


def acf(x, lag):
    scale = np.max(np.abs(x))
    if scale:
        x = x / scale
    y = x - x.mean()
    denom = float(y @ y)
    return np.asarray([float(y[:-k] @ y[k:]) / denom if denom else 0. for k in range(1, lag + 1)])


def measures(real, fake, lags):
    a, b = np.log1p(real[:, :2]), np.log1p(fake[:, :2])
    sizes = np.union1d(real[:, 3], fake[:, 3])

    def counts(values):
        return np.bincount(np.searchsorted(sizes, values), minlength=len(sizes))

    lag = min(lags, len(real) - 1)
    real_jumps = np.log1p(np.abs(np.diff(real[:, 1])))
    fake_jumps = np.log1p(np.abs(np.diff(fake[:, 1])))
    return dict(
        mae_log_iat=float(np.abs(a[:, 0] - b[:, 0]).mean()),
        mae_log_start=float(np.abs(a[:, 1] - b[:, 1]).mean()),
        op_accuracy=float((real[:, 2] == fake[:, 2]).mean()),
        size_accuracy=float((real[:, 3] == fake[:, 3]).mean()),
        wd_log_iat=float(wasserstein_distance(a[:, 0], b[:, 0])),
        jsd_size=float(jensenshannon(counts(real[:, 3]), counts(fake[:, 3]), base=2)**2),
        wd_log_lba_jump=float(wasserstein_distance(real_jumps, fake_jumps)),
        acf_error=float(np.abs(acf(a[:, 0], lag) - acf(b[:, 0], lag)).mean()),
    )

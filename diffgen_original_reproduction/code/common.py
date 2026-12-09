"""Shared utilities for DiffGen reproduction."""
import os
import glob
import numpy as np

# The workspace directory name contains non-ASCII characters, which do not
# survive the Windows->WSL argument round-trip.  Resolve data paths by glob
# relative to this file instead of trusting a passed-in path.
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))   # .../<workspace>


def default_csv():
    """Locate data/baleen_first10k.csv without hard-coding non-ASCII text."""
    p = os.path.join(_ROOT, "data", "baleen_first10k.csv")
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(_ROOT, "data", "*first10k*.csv"))
    if hits:
        return sorted(hits)[0]
    raise FileNotFoundError("baleen_first10k.csv not found under " + _ROOT)


def results_path(name):
    d = os.path.join(_ROOT, "diffgen_repro", "results")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


# ---------------------------------------------------------------- loading

def load_baleen(path=None):
    """Return dict of field -> raw numpy array, in original order."""
    path = path or default_csv()
    data = np.genfromtxt(path, delimiter=",", skip_header=1, dtype=str,
                         encoding="utf-8", autostrip=True)
    return {
        "op_time": data[:, 0].astype(float),
        "block_id": data[:, 1].astype(float),
        "io_size": data[:, 2].astype(float),
        "op_name": data[:, 3].astype(float),   # already int-coded in raw trace
    }

# ---------------------------------------------------------------- scaling

def zscore(x):
    mu, sd = x.mean(), x.std()
    if sd == 0:
        sd = 1.0
    return (x - mu) / sd, mu, sd

def inv_zscore(z, mu, sd):
    return z * sd + mu

# ---------------------------------------------------------------- metrics

def mse_row(a, b):
    """Row-index aligned MSE. Two independent z-scored series -> ~2.0;
    a constant series equal to the mean -> 1.0."""
    n = min(len(a), len(b))
    return float(np.mean((a[:n] - b[:n]) ** 2))

def mse_sorted(a, b):
    """Quantile-aligned MSE (sort both, then compare pointwise)."""
    n = min(len(a), len(b))
    return float(np.mean((np.sort(a)[:n] - np.sort(b)[:n]) ** 2))

def mse_hist(a, b, bins=64):
    """MSE between normalised histograms on a common range."""
    lo = min(a.min(), b.min())
    hi = max(a.max(), b.max())
    if hi <= lo:
        return 0.0
    pa, _ = np.histogram(a, bins=bins, range=(lo, hi))
    pb, _ = np.histogram(b, bins=bins, range=(lo, hi))
    pa = pa / max(pa.sum(), 1)
    pb = pb / max(pb.sum(), 1)
    return float(np.mean((pa - pb) ** 2))

def mae_row(a, b):
    n = min(len(a), len(b))
    return float(np.mean(np.abs(a[:n] - b[:n])))

def ed_row(a, b):
    n = min(len(a), len(b))
    return float(np.sqrt(np.sum((a[:n] - b[:n]) ** 2)))

def mmd_rbf(a, b, max_n=2000, seed=0):
    """MMD^2 with an RBF kernel, bandwidth = median heuristic."""
    rng = np.random.default_rng(seed)
    if len(a) > max_n:
        a = a[rng.choice(len(a), max_n, replace=False)]
    if len(b) > max_n:
        b = b[rng.choice(len(b), max_n, replace=False)]
    a = np.asarray(a, dtype=float).reshape(-1, 1)
    b = np.asarray(b, dtype=float).reshape(-1, 1)
    z = np.vstack([a, b])
    d2 = (z ** 2).sum(1)[:, None] + (z ** 2).sum(1)[None, :] - 2 * z @ z.T
    np.maximum(d2, 0, out=d2)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    gamma = 1.0 / med
    K = np.exp(-gamma * d2)
    n = len(a)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    return float(Kxx.mean() + Kyy.mean() - 2 * Kxy.mean())

def all_metrics(real, gen):
    return {
        "MSE_row": mse_row(real, gen),
        "MSE_sorted": mse_sorted(real, gen),
        "MSE_hist": mse_hist(real, gen),
        "MAE_row": mae_row(real, gen),
        "ED_row": ed_row(real, gen),
        "MMD": mmd_rbf(real, gen),
    }

"""Evaluate the main SIST index from Pang, Kant and Wu, NAS 2022 §III."""
import argparse
import json
from pathlib import Path

import numpy as np


def haar_approx(a, levels):
    a = a.astype(np.float64)
    a -= a.min()
    maximum = a.max()
    if maximum:
        a /= maximum
    for _ in range(levels):
        if a.shape[-1] % 2:
            a = np.concatenate((a, a[..., -1:]), axis=-1)
        a = (a[..., ::2]+a[..., 1::2])/np.sqrt(2)
    return a


def row_dtw(x, y, band):
    """Sum Euclidean path costs over aligned spatial rows; buffers are two rows."""
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("expected equal rank-two arrays")
    rows, n = x.shape
    previous = np.full((n+1, rows), np.inf)
    previous[0] = 0.
    for i in range(1, n+1):
        current = np.full_like(previous, np.inf)
        for j in range(max(1, i-band), min(n, i+band)+1):
            best = np.minimum(np.minimum(previous[j], current[j-1]), previous[j-1])
            current[j] = (x[:, i-1]-y[:, j-1])**2+best
        previous = current
    return float(np.sqrt(previous[n]).sum())


def sist(x, y, levels=3, fraction=.15):
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("expected equal chunk-by-time grids")
    a, b = (haar_approx(z, levels) for z in (x,y))
    band = max(0, int((a.shape[1] * fraction - 1)/2))
    activity_sum = np.linalg.norm(a) + np.linalg.norm(b)
    if activity_sum == 0:
        return 1.
    return 1/(1+row_dtw(a,b,band)/(4*activity_sum))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    a = p.parse_args()
    with np.load(a.run/"samples.npz", allow_pickle=False) as data:
        r, f = (data[k] for k in ("heldout_counts", "generated_counts"))
        if min(len(r), len(f)) < 2:
            raise ValueError("need two generated and two held-out samples")
        pairs = []
        for i, channel in enumerate(("read","write")):
            baseline = sist(r[0,i],r[1,i])
            mf = sist(r[0,i],f[0,i])
            pairs.append(dict(channel=channel, real_fake=mf, real_real=baseline,
                              normalized=mf/baseline))
        result = dict(source="10.1109/NAS55553.2022.9925320, §III",
                      scope="one real-real and one real-synthetic pairing per channel; no cross-workload matrix",
                      scaling="independent minmax, Haar approximation level 3, band ratio 0.15",
                      pairs=pairs)
        (a.run/"sist.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(json.dumps(result,indent=2,allow_nan=False))

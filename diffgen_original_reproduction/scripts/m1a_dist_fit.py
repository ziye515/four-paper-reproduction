"""M1a: fit 32 candidate distributions to Baleen fields, report log-likelihood ranking."""
import sys, warnings, time
import numpy as np
from scipy import stats

warnings.filterwarnings("ignore")
CSV = sys.argv[1] if len(sys.argv) > 1 else r"F:\trace模拟\data\baleen_first10k.csv"

CONT = [
    "norm", "expon", "uniform", "lognorm", "gamma", "beta", "weibull_min",
    "pareto", "levy", "levy_l", "cauchy", "laplace", "logistic", "t", "chi2",
    "f", "rayleigh", "maxwell", "gumbel_r", "gumbel_l", "dweibull",
    "genpareto", "invgamma", "burr", "genextreme", "exponweib", "moyal",
    "loggamma", "nakagami", "powerlaw", "invgauss", "rice",
]
DISC = ["poisson", "geom", "nbinom", "binom", "hypergeom"]

data = np.loadtxt(CSV, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3), dtype=str)
op_time = data[:, 0].astype(float)
block_id = data[:, 1].astype(float)
io_size = data[:, 2].astype(float)

def fit_all(x, cands, label):
    print(f"\n{'='*70}\n{label}  n={len(x)}  uniq={len(np.unique(x))}")
    print(f"{'='*70}")
    res = []
    for name in cands:
        dist = getattr(stats, name, None)
        if dist is None:
            print(f"  {name:14s} NOT FOUND"); continue
        t0 = time.time()
        try:
            params = dist.fit(x)
            ll = np.sum(dist.logpdf(x, *params))
            if not np.isfinite(ll):
                raise ValueError("non-finite ll")
            res.append((ll, name, params, time.time() - t0))
        except Exception as e:
            print(f"  {name:14s} FAIL ({type(e).__name__}: {str(e)[:50]})  {time.time()-t0:.1f}s")
    res.sort(reverse=True, key=lambda r: r[0])
    print(f"\n  {'rank':4s} {'dist':14s} {'logLik':>12s} {'AIC':>12s} {'params':>40s} {'t':>6s}")
    for i, (ll, name, params, dt) in enumerate(res[:12], 1):
        ps = ",".join(f"{p:.4g}" for p in params[:4])
        print(f"  {i:<4d} {name:14s} {ll:12.1f} {2*len(params)-2*ll:12.1f} {ps:>40s} {dt:6.1f}s")
    names = [r[1] for r in res]
    for probe in ("levy", "norm", "expon"):
        if probe in names:
            print(f"  >> {probe} rank = {names.index(probe)+1}/{len(names)}")
    return res

fit_all(io_size, CONT + DISC, "io_size (raw bytes)")
fit_all(np.log2(io_size), CONT, "io_size (log2)")
fit_all(op_time, CONT, "op_time (raw epoch)")
fit_all(block_id, CONT + DISC, "block_id")

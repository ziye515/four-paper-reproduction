"""DiffGen's three generators: statistical, histogram+Markov, Transformer."""
import warnings
import numpy as np
from scipy import stats

warnings.filterwarnings("ignore")

CONT_DISTS = [
    "norm", "expon", "uniform", "lognorm", "gamma", "beta", "weibull_min",
    "pareto", "levy", "levy_l", "cauchy", "laplace", "logistic", "t", "chi2",
    "f", "rayleigh", "maxwell", "gumbel_r", "gumbel_l", "dweibull",
    "genpareto", "invgamma", "burr", "genextreme", "exponweib", "moyal",
    "powerlaw",
]
# scipy discrete distributions have no .fit(); a moment-matching shim below
# provides one so the 32-class label space can contain them.
DISC_DISTS = ["poisson", "geom", "nbinom", "binom"]

DIST_NAMES = CONT_DISTS + DISC_DISTS  # 32 classes
assert len(DIST_NAMES) == 32

_MOMENT_FIT = {
    "poisson": lambda x: (max(x.mean(), 1e-9),),
    "geom": lambda x: (min(max(1.0 / max(x.mean(), 1e-9), 1e-6), 0.999999),),
    "nbinom": lambda x: (
        max((x.mean() ** 2) / max(x.var() - x.mean(), 1e-9), 1e-6),
        max(x.mean() / max(x.var(), 1e-9), 1e-6),
    ),
    "binom": lambda x: (max(float(x.max()), 1.0),
                        min(max(x.mean() / max(float(x.max()), 1.0), 1e-6), 0.999999)),
}


def _fit_params(name, x):
    """Uniform fit interface; discrete dists use moment matching."""
    if name in _MOMENT_FIT:
        return _MOMENT_FIT[name](x)
    return getattr(stats, name).fit(x)


def _logpdf(name, x, params):
    if name in _MOMENT_FIT:
        return getattr(stats, name).logpmf(np.round(x), *params)
    return getattr(stats, name).logpdf(x, *params)


# ------------------------------------------------------- statistical generator

def fit_best(x, candidates=None, criterion="loglik"):
    """Fit every candidate, return (name, params, score). Score = total loglik."""
    candidates = candidates or DIST_NAMES
    best = None
    for name in candidates:
        dist = getattr(stats, name, None)
        if dist is None:
            continue
        try:
            p = _fit_params(name, x)
            ll = float(np.sum(_logpdf(name, x, p)))
            if not np.isfinite(ll):
                continue
        except Exception:
            continue
        if best is None or ll > best[2]:
            best = (name, p, ll)
    if best is None:
        p = stats.norm.fit(x)
        return "norm", p, float(np.sum(stats.norm.logpdf(x, *p)))
    return best


def gen_statistical(x, n=10000, dist_name=None, params=None, rng=None):
    """MLE-fit (or reuse supplied) distribution, then i.i.d. sample."""
    rng = rng or np.random.default_rng(0)
    if dist_name is None:
        dist_name, params, _ = fit_best(x)
    dist = getattr(stats, dist_name)
    try:
        s = dist.rvs(*params, size=n, random_state=rng)
    except TypeError:
        s = dist.rvs(*params, size=n)
    return np.asarray(s, dtype=float), dist_name, params


# ------------------------------------------------ histogram + Markov generator

def _n_bins(x):
    """max(Sturges, Freedman-Diaconis), as in the paper."""
    n = len(x)
    sturges = int(np.ceil(np.log2(n) + 1))
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25
    h = 2.0 * iqr * n ** (-1.0 / 3.0) if iqr > 0 else 0.0
    if h > 0:
        fd = int(np.ceil((x.max() - x.min()) / h))
    else:
        fd = sturges
    return max(1, sturges, min(fd, max(1, n // 2)))


def _transition_matrix(states, n_states):
    """Row-normalised first-order transition counts."""
    M = np.zeros((n_states, n_states))
    for a, b in zip(states[:-1], states[1:]):
        M[a, b] += 1.0
    row = M.sum(1, keepdims=True)
    # unseen source states fall back to the marginal distribution
    marg = M.sum(0)
    marg = marg / marg.sum() if marg.sum() > 0 else np.ones(n_states) / n_states
    P = np.where(row > 0, M / np.maximum(row, 1e-12), marg[None, :])
    return P


def gen_histogram_markov(x, n=10000, mode="auto", rng=None):
    """Two interpretations of the paper's histogram+Markov design.

    mode='unique'  : Markov chain over the unique values themselves
                     (appropriate when there are few of them, e.g. op_name).
    mode='interval': Markov chain over histogram intervals, with the empirical
                     within-interval value distribution used to pick the value
                     (appropriate when there are many unique values, e.g. ID).
    mode='auto'    : 'unique' if #unique <= 256 else 'interval'.
    """
    rng = rng or np.random.default_rng(0)
    uniq, counts = np.unique(x, return_counts=True)
    nu = len(uniq)

    if mode == "auto":
        mode = "unique" if nu <= 256 else "interval"

    if mode == "unique":
        idx = np.searchsorted(uniq, x)
        P = _transition_matrix(idx, nu)
        p0 = counts / counts.sum()
        out = np.empty(n)
        cur = rng.choice(nu, p=p0)
        out[0] = uniq[cur]
        for i in range(1, n):
            cur = rng.choice(nu, p=P[cur])
            out[i] = uniq[cur]
        return out, {"mode": "unique", "n_states": nu}

    # ---- interval mode
    nb = _n_bins(x)
    edges = np.linspace(x.min(), x.max(), nb + 1)
    edges[-1] += 1e-9
    bid = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)

    # empirical value distribution inside each interval
    per_bin = [None] * nb
    for b in range(nb):
        vals, cnts = np.unique(x[bid == b], return_counts=True)
        if len(vals) == 0:
            per_bin[b] = (np.array([(edges[b] + edges[b + 1]) / 2.0]), np.array([1.0]))
        else:
            per_bin[b] = (vals, cnts / cnts.sum())

    P = _transition_matrix(bid, nb)
    p0 = np.bincount(bid, minlength=nb).astype(float)
    p0 /= p0.sum()

    out = np.empty(n)
    cur = rng.choice(nb, p=p0)
    vals, probs = per_bin[cur]
    out[0] = rng.choice(vals, p=probs)
    for i in range(1, n):
        cur = rng.choice(nb, p=P[cur])
        vals, probs = per_bin[cur]
        out[i] = rng.choice(vals, p=probs)
    return out, {"mode": "interval", "n_states": nb}


# ------------------------------------------------------ deep sequence models
# torch is imported lazily so the statistical/histogram paths stay usable
# on machines without it.

def _build_transformer(d_model=256, nhead=4, nlayers=3, ffn=256, step=10,
                       window=200, dropout=0.0):
    import torch
    import torch.nn as nn
    import math

    class PosEnc(nn.Module):
        def __init__(self, d, max_len=4096):
            super().__init__()
            pe = torch.zeros(max_len, d)
            pos = torch.arange(0, max_len).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0))

        def forward(self, x):
            return x + self.pe[:, : x.size(1)]

    class TF(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(1, d_model)
            self.pos = PosEnc(d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=ffn,
                dropout=dropout, batch_first=True, activation="gelu")
            self.enc = nn.TransformerEncoder(layer, num_layers=nlayers)
            self.out = nn.Linear(d_model, step)

        def forward(self, x):           # x: (B, W) scaled
            h = self.pos(self.inp(x.unsqueeze(-1)))
            h = self.enc(h)
            return self.out(h[:, -1, :])  # (B, step)

    return TF()


def _build_rnn(kind="lstm", hidden=256, nlayers=2, step=10, dropout=0.0):
    import torch
    import torch.nn as nn

    class R(nn.Module):
        def __init__(self):
            super().__init__()
            cls = nn.LSTM if kind == "lstm" else nn.RNN
            self.rnn = cls(input_size=1, hidden_size=hidden, num_layers=nlayers,
                           batch_first=True, dropout=dropout)
            self.out = nn.Linear(hidden, step)

        def forward(self, x):
            h, _ = self.rnn(x.unsqueeze(-1))
            return self.out(h[:, -1, :])

    return R()


def _windows(seq, window, step, stride=1):
    import torch
    X, Y = [], []
    for i in range(0, len(seq) - window - step + 1, stride):
        X.append(seq[i:i + window])
        Y.append(seq[i + window:i + window + step])
    return torch.tensor(np.array(X), dtype=torch.float32), \
           torch.tensor(np.array(Y), dtype=torch.float32)


def pick_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_deep(seq, kind="transformer", epochs=6, window=200, step=10,
               lr=1e-3, batch=64, seed=0, verbose=True, stride=1,
               device=None):
    """Train on a z-scored 1-D sequence; returns (model, history, device).

    stride=1 gives ~9.8k training windows on a 10k sequence.  With the
    paper's step=10 only (that is, stride=10) there would be 980 windows,
    i.e. ~15 optimiser steps per epoch at batch 64 - far too few for the
    model to converge, which is why the paper's absolute MSE values are not
    reproducible with the stated epoch count and nothing else.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or pick_device()

    X, Y = _windows(np.asarray(seq, dtype=float), window, step, stride)
    model = _build_transformer(step=step, window=window) if kind == "transformer" \
        else _build_rnn(kind=kind, step=step)
    model.to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    ds = torch.utils.data.TensorDataset(X, Y)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True,
                                     num_workers=0)

    hist = []
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
            nb += 1
        hist.append(tot / max(nb, 1))
        if verbose:
            print(f"    epoch {ep+1}/{epochs}  loss={hist[-1]:.6f}")
    return model, hist, dev


def generate_deep(model, seed_vals, n=10000, window=200, step=10, device=None):
    """Rolling/autoregressive generation from a real seed window."""
    import torch
    dev = device or next(model.parameters()).device
    model.eval()
    buf = list(np.asarray(seed_vals, dtype=float)[:window])
    out = []
    with torch.no_grad():
        while len(out) < n:
            x = torch.tensor(buf[-window:], dtype=torch.float32,
                             device=dev).unsqueeze(0)
            pred = model(x).squeeze(0).float().cpu().numpy()
            take = min(step, n - len(out))
            out.extend(pred[:take].tolist())
            buf.extend(pred.tolist())
    return np.array(out[:n])

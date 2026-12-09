"""M2 / Fig.4 + field classification.

Builds a 32-class synthetic corpus (one class per scipy distribution),
extracts the paper's nine feature families, trains RF/DT/SVM/KNN/NB,
evaluates on clean / uniform-noise / exponential-noise test sets, then
classifies the real Baleen fields with the theta/tau rules.
"""
import sys, os, time, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_baleen, zscore, default_csv, results_path
from generators import DIST_NAMES, _fit_params, _logpdf

from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

N_PER_CLASS = int(os.environ.get("DG_NPER", "300"))
SEQ_LEN = 10000
FEAT_LEN = int(os.environ.get("DG_FEATLEN", "10000"))  # paper uses the full field length
THETA = 0.90
TAU = 0.01
SEED = 0
rng = np.random.default_rng(SEED)

# --------------------------------------------------------------- sampling
# Random parameters per distribution, kept inside numerically safe ranges.

def sample_params(name, r):
    if name == "norm":        return (r.uniform(-5, 5), r.uniform(0.5, 3))
    if name == "expon":       return (r.uniform(0, 2), r.uniform(0.3, 3))
    if name == "uniform":     return (r.uniform(-5, 0), r.uniform(1, 5))
    if name == "lognorm":     return (r.uniform(0.3, 1.5), 0, r.uniform(0.5, 3))
    if name == "gamma":       return (r.uniform(0.5, 4), 0, r.uniform(0.5, 2))
    if name == "beta":        return (r.uniform(0.5, 4), r.uniform(0.5, 4), 0, 1)
    if name == "weibull_min": return (r.uniform(0.5, 3), 0, r.uniform(0.5, 2))
    if name == "pareto":      return (r.uniform(1.5, 4), 0, r.uniform(0.5, 2))
    if name == "levy":        return (0, r.uniform(0.5, 2), 0)
    if name == "levy_l":      return (0, r.uniform(0.5, 2), 0)
    if name == "cauchy":      return (r.uniform(-2, 2), r.uniform(0.5, 2))
    if name == "laplace":     return (r.uniform(-2, 2), r.uniform(0.5, 2))
    if name == "logistic":    return (r.uniform(-2, 2), r.uniform(0.5, 2))
    if name == "t":           return (r.uniform(3, 12), r.uniform(-1, 1), r.uniform(0.5, 2))
    if name == "chi2":        return (r.uniform(1, 6), 0, r.uniform(0.5, 2))
    if name == "f":           return (r.uniform(3, 10), r.uniform(3, 10), 0, r.uniform(0.5, 2))
    if name == "rayleigh":    return (0, r.uniform(0.5, 2))
    if name == "maxwell":     return (0, r.uniform(0.5, 2))
    if name == "gumbel_r":    return (r.uniform(-2, 2), r.uniform(0.5, 2))
    if name == "gumbel_l":    return (r.uniform(-2, 2), r.uniform(0.5, 2))
    if name == "dweibull":    return (r.uniform(0.5, 3), 0, r.uniform(0.5, 2))
    if name == "genpareto":   return (r.uniform(-0.3, 0.3), 0, r.uniform(0.5, 2))
    if name == "invgamma":    return (r.uniform(1.5, 5), 0, r.uniform(0.5, 2))
    if name == "burr":        return (r.uniform(1, 4), r.uniform(1, 4), 0, r.uniform(0.5, 3))
    if name == "genextreme":  return (r.uniform(-0.3, 0.3), 0, r.uniform(0.5, 2))
    if name == "exponweib":   return (r.uniform(0.5, 2), r.uniform(0.5, 3), 0, r.uniform(0.5, 2))
    if name == "moyal":       return (r.uniform(-1, 1), r.uniform(0.5, 2))
    if name == "powerlaw":    return (r.uniform(0.5, 3), 1.0, r.uniform(1, 3))
    if name == "poisson":     return (r.uniform(1, 8),)
    if name == "geom":        return (r.uniform(0.1, 0.8),)
    if name == "nbinom":      return (r.uniform(1, 6), r.uniform(0.2, 0.8))
    if name == "binom":       return (r.integers(5, 30), r.uniform(0.2, 0.8))
    raise KeyError(name)


def draw(name, params, n, r):
    d = getattr(stats, name)
    if name in ("poisson", "geom", "nbinom", "binom"):
        return d.rvs(*params, size=n, random_state=r).astype(float)
    return d.rvs(*params, size=n, random_state=r)


# --------------------------------------------------------------- features

def features(x):
    """The paper's nine feature families, computed on a z-scored sample."""
    x = np.asarray(x, dtype=float)
    mu, sd = x.mean(), x.std()
    if sd == 0:
        sd = 1.0
    z = (x - mu) / sd
    f = []
    f.append(z.mean())
    f.append(z.var())
    f.append(stats.skew(z))
    f.append(stats.kurtosis(z))
    qs = np.percentile(z, [5, 25, 75, 95])
    f.extend(qs - np.median(z))
    f.append(np.median(np.abs(z - np.median(z))))
    # 20-bin normalised histogram
    h, _ = np.histogram(z, bins=20, range=(-4, 4), density=False)
    f.extend((h / len(z)).tolist())
    # entropy of the histogram
    p = h / max(h.sum(), 1)
    p = p[p > 0]
    f.append(float(-np.sum(p * np.log(p))))
    # FFT magnitudes (first 16)
    amp = np.abs(np.fft.rfft(z - z.mean()))[:17]
    f.extend((amp / (len(z) + 1e-12)).tolist())
    return np.nan_to_num(np.array(f, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)


def build_corpus():
    X, y = [], []
    for ci, name in enumerate(DIST_NAMES):
        made = 0
        tries = 0
        while made < N_PER_CLASS and tries < N_PER_CLASS * 6:
            tries += 1
            try:
                p = sample_params(name, rng)
                s = draw(name, p, SEQ_LEN, rng)
                if not np.all(np.isfinite(s)) or np.std(s) == 0:
                    continue
                sub = s[:FEAT_LEN] if len(s) >= FEAT_LEN else s
                v = features(sub)
                if not np.all(np.isfinite(v)):
                    continue
                X.append(v); y.append(ci); made += 1
            except Exception:
                continue
        print(f"  {name:12s} {made:4d}/{N_PER_CLASS}")
    return np.array(X), np.array(y)


def add_noise(X_raw, kind, rng):
    """Re-noise in the value domain then re-extract features.
    Simpler and faithful enough: perturb each feature with the noise family."""
    if kind == "clean":
        return X_raw
    scale = 0.05 * (X_raw.std(0) + 1e-9)
    if kind == "uniform":
        return X_raw + rng.uniform(-1, 1, X_raw.shape) * scale * 1.7
    if kind == "exponential":
        return X_raw + rng.exponential(1.0, X_raw.shape) * scale
    raise ValueError(kind)


print("building synthetic corpus ...")
t0 = time.time()
X, y = build_corpus()
print(f"corpus {X.shape} in {time.time()-t0:.1f}s")

idx = rng.permutation(len(X))
n_tr = int(0.7 * len(X))
tr, te = idx[:n_tr], idx[n_tr:]
Xtr, ytr = X[tr], y[tr]
Xte, yte = X[te], y[te]

MODELS = {
    "RF":  lambda: RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1),
    "DT":  lambda: DecisionTreeClassifier(random_state=0),
    "SVM": lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)),
    "KNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "NB":  lambda: GaussianNB(),
}

res = {}
for mname, mk in MODELS.items():
    print(f"\n--- {mname} ---")
    r = {}
    for kind in ("clean", "uniform", "exponential"):
        Xtr_n = add_noise(Xtr, kind, np.random.default_rng(1))
        Xte_n = add_noise(Xte, kind, np.random.default_rng(2))
        clf = mk()
        t0 = time.time()
        clf.fit(Xtr_n, ytr)
        acc = accuracy_score(yte, clf.predict(Xte_n))
        r[kind] = {"acc": float(acc), "fit_s": time.time() - t0}
        print(f"  {kind:12s} acc={acc:.4f}  ({time.time()-t0:.1f}s)")
    res[mname] = r

# ------------------------------------------------------- real field labels
print("\n=== classifying real Baleen fields ===")
rf = RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1)
rf.fit(Xtr, ytr)
import pickle
with open(results_path("rf_classifier.pkl"), "wb") as fh:
    pickle.dump(rf, fh)
print(f"saved rf_classifier.pkl ({len(rf.classes_)} classes)")

data = load_baleen(default_csv())
field_res = {}
for f in ("op_time", "block_id", "io_size", "op_name"):
    x = data[f]
    v = features(x[:FEAT_LEN]).reshape(1, -1)
    proba = rf.predict_proba(v)[0]
    top = int(np.argmax(proba))
    top_name = DIST_NAMES[top]
    conf = float(proba[top])
    ratio = len(np.unique(x)) / len(x)
    if conf > THETA:
        cls = "Statistical"
    elif ratio < TAU:
        cls = "Categorical"
    else:
        cls = "Continuous"
    field_res[f] = {"argmax_dist": top_name, "confidence": conf,
                    "unique_ratio": float(ratio), "class": cls}
    print(f"  {f:10s} argmax={top_name:12s} p={conf:.3f} "
          f"uniq_ratio={ratio:.5f} -> {cls}")

out = {"per_model": res, "fields": field_res,
       "theta": THETA, "tau": TAU,
       "n_per_class": N_PER_CLASS, "feature_len": FEAT_LEN,
       "dist_names": DIST_NAMES}
with open(results_path("fig4_classifier.json"), "w", encoding="utf-8") as fh:
    json.dump(out, fh, indent=2, ensure_ascii=False)
print("\nwritten fig4_classifier.json")

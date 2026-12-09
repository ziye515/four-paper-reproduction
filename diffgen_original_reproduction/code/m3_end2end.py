"""M3 / Fig.5: end-to-end generation, two tracks.

Track A (rules):    classify with the trained RF using the paper's theta/tau
                    rules, generate each field with whatever generator that
                    decision picks.  This is what the paper's method actually
                    does.
Track B (claimed):  force the field->generator mapping the paper reports on
                    Baleen (Size->statistical, Timestamp->Transformer,
                    ID->histogram, op_name->histogram), which is what the
                    paper's numbers were produced with.

Both tracks assemble the table by row index and score it in the z-scored
domain, plus the sorted/quantile-aligned view.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_baleen, zscore, inv_zscore, all_metrics, \
    default_csv, results_path
from generators import (DIST_NAMES, gen_statistical, gen_histogram_markov,
                        train_deep, generate_deep, fit_best, _fit_params,
                        _logpdf)

from sklearn.ensemble import RandomForestClassifier

N = 10000
SEED_LEN = 200
THETA, TAU = 0.90, 0.01
EPOCHS = int(os.environ.get("DG_EPOCHS", "6"))
FIELDS = ["op_time", "block_id", "io_size", "op_name"]

# The mapping the paper reports for Baleen (p.457).
CLAIMED = {
    "io_size": "statistical",
    "op_time": "continuous",
    "block_id": "categorical",
    "op_name": "categorical",
}


# ------------------------------------------------------------ classifier
def features(x):
    from scipy import stats
    x = np.asarray(x, dtype=float)
    mu, sd = x.mean(), x.std()
    if sd == 0:
        sd = 1.0
    z = (x - mu) / sd
    f = [z.mean(), z.var(), stats.skew(z), stats.kurtosis(z)]
    med = np.median(z)
    f.extend(np.percentile(z, [5, 25, 75, 95]) - med)
    f.append(np.median(np.abs(z - med)))
    h, _ = np.histogram(z, bins=20, range=(-4, 4))
    f.extend((h / len(z)).tolist())
    p = h / max(h.sum(), 1)
    p = p[p > 0]
    f.append(float(-np.sum(p * np.log(p))))
    amp = np.abs(np.fft.rfft(z - z.mean()))[:17]
    f.extend((amp / (len(z) + 1e-12)).tolist())
    return np.nan_to_num(np.array(f, dtype=float))


def build_classifier():
    path = results_path("fig4_classifier.json")
    if not os.path.exists(path):
        raise FileNotFoundError("run m2_classifier.py first")
    # rebuild the corpus deterministically is expensive; instead reuse the
    # saved model if present, else refit quickly from scratch
    mp = results_path("rf_classifier.pkl")
    if os.path.exists(mp):
        import pickle
        with open(mp, "rb") as fh:
            return pickle.load(fh)
    raise FileNotFoundError("run m2_classifier.py --save-model first")


# ------------------------------------------------------------ generation
def run_field(field, x, cls, rng, deep_cache):
    """Return (generated_z, info)."""
    z, mu, sd = zscore(x)
    if cls == "statistical":
        name, params, ll = fit_best(x)
        gen_raw, _, _ = gen_statistical(x, n=N, dist_name=name,
                                        params=params, rng=rng)
        gz, _, _ = zscore(gen_raw)
        info = {"generator": "statistical", "dist": name,
                "loglik": ll, "params": [float(p) for p in params]}
        if field in NATIVE:
            info["_native"] = _to_native(field, gen_raw)
        return gz, info
    if cls == "categorical":
        g, info = gen_histogram_markov(x, n=N, rng=rng)
        gz, _, _ = zscore(g)
        out = {"generator": "histogram", **info}
        if field in NATIVE:
            out["_native"] = _to_native(field, g)
        return gz, out
    # continuous
    key = field
    if key not in deep_cache:
        model, hist, dev = train_deep(z, kind="transformer", epochs=EPOCHS,
                                      seed=0, verbose=False, stride=1)
        deep_cache[key] = (model, hist, dev)
    model, hist, dev = deep_cache[key]
    gz = generate_deep(model, z[:SEED_LEN], n=N, device=dev)
    return gz, {"generator": "transformer", "loss": hist[-1]}


def _to_native(field, vals):
    """Snap generated values back into the field's native domain."""
    v = np.asarray(vals, dtype=float)
    if field == "op_name":
        # categorical codes: nearest legal code, never 0 or negative
        codes = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        return codes[np.argmin(np.abs(v[:, None] - codes[None, :]), axis=1)]
    if field == "io_size":
        # block-aligned sizes: snap to the nearest 4096 multiple, >= 4 KiB
        return np.maximum(np.round(v / 4096.0) * 4096.0, 4096.0)
    if field == "block_id":
        return np.maximum(np.round(v), 0.0)
    return v


# Fields whose values are integer codes or block-aligned sizes must be
# generated in their native domain.  Round-tripping them through Z-score
# produces negative ids and non-4096-aligned sizes (see M3 findings).
NATIVE = {"op_name", "block_id", "io_size"}


def assemble(field_gens, raw, native=None):
    """Row-index assembly and de-standardisation back to raw units.

    native: dict field -> already-native generated values.  Fields listed
    here bypass the z-score inverse entirely; that is the only correct
    treatment for categorical codes and block-aligned sizes.
    """
    native = native or {}
    out = {}
    for f, z in field_gens.items():
        if f in native:
            out[f] = native[f]
            continue
        _, mu, sd = zscore(raw[f][:N])
        r = inv_zscore(z, mu, sd)
        if f in ("block_id", "io_size"):
            r = np.round(r)
        out[f] = r
    return out


def evaluate(raw, gen, track):
    res = {"track": track, "fields": {}}
    for f in FIELDS:
        zt, _, _ = zscore(raw[f][:N])
        zg = zt  # generated already z-scored
        zg, _, _ = zscore(gen[f])
        res["fields"][f] = all_metrics(zt, zg)
    res["mean_MSE_row"] = float(np.mean([v["MSE_row"] for v in res["fields"].values()]))
    res["mean_MMD"] = float(np.mean([v["MMD"] for v in res["fields"].values()]))
    # cross-field realism checks
    sz = gen["io_size"]
    res["integrity"] = {
        "io_size_non_aligned_frac": float(np.mean((sz % 4096) != 0)),
        "block_id_negative_frac": float(np.mean(gen["block_id"] < 0)),
        "op_name_invalid_frac": float(np.mean(~np.isin(gen["op_name"], [1, 2, 3, 4, 5]))),
    }
    return res


def main():
    raw = load_baleen(default_csv())
    rng = np.random.default_rng(0)
    deep_cache = {}
    report = {}

    # ---- Track A: paper's rules
    print("=== Track A: paper's theta/tau rules ===")
    clf = build_classifier()
    decisions = {}
    for f in FIELDS:
        v = features(raw[f][:N]).reshape(1, -1)
        proba = clf.predict_proba(v)[0]
        top = int(np.argmax(proba))
        conf = float(proba[top])
        ratio = len(np.unique(raw[f][:N])) / N
        if conf > THETA:
            cls = "statistical"
        elif ratio < TAU:
            cls = "categorical"
        else:
            cls = "continuous"
        decisions[f] = {"class": cls, "argmax": DIST_NAMES[top],
                        "confidence": conf, "unique_ratio": float(ratio)}
        print(f"  {f:10s} -> {cls:12s} (argmax={DIST_NAMES[top]}, p={conf:.3f})")

    gens_a, native_a, info_a = {}, {}, {}
    for f in FIELDS:
        t0 = time.time()
        gz, info = run_field(f, raw[f][:N], decisions[f]["class"], rng, deep_cache)
        info["seconds"] = time.time() - t0
        gens_a[f] = gz
        if f in NATIVE and info["generator"] in ("histogram", "statistical"):
            native_a[f] = info.pop("_native")
        info_a[f] = info
        print(f"    generated {f} via {info['generator']} in {info['seconds']:.2f}s")
    raw_a = assemble(gens_a, raw, native_a)
    report["track_A"] = {"decisions": decisions, "generators": info_a,
                         "evaluation": evaluate(raw, raw_a, "A")}
    print(f"  mean MSE_row = {report['track_A']['evaluation']['mean_MSE_row']:.4f}")

    # ---- Track B: the mapping the paper reports
    print("\n=== Track B: paper's reported field mapping ===")
    gens_b, native_b, info_b = {}, {}, {}
    for f in FIELDS:
        cls = CLAIMED[f]
        t0 = time.time()
        gz, info = run_field(f, raw[f][:N], cls, rng, deep_cache)
        info["seconds"] = time.time() - t0
        gens_b[f] = gz
        if f in NATIVE and info["generator"] in ("histogram", "statistical"):
            native_b[f] = info.pop("_native")
        info_b[f] = info
        print(f"  {f:10s} forced {cls:12s} -> {info['generator']} "
              f"({info['seconds']:.2f}s)")
    raw_b = assemble(gens_b, raw, native_b)
    report["track_B"] = {"generators": info_b,
                         "evaluation": evaluate(raw, raw_b, "B")}
    print(f"  mean MSE_row = {report['track_B']['evaluation']['mean_MSE_row']:.4f}")

    out = results_path("fig5_end2end.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print(f"\nwritten {out}")

    np.save(results_path("gen_trackA.npy"),
            np.column_stack([raw_a[f] for f in FIELDS]))
    np.save(results_path("gen_trackB.npy"),
            np.column_stack([raw_b[f] for f in FIELDS]))


if __name__ == "__main__":
    main()

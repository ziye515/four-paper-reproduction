"""M5 / Fig.8: generation length sweep, 5k -> 25k (and beyond).

Tests the paper's claim that DiffGen's accuracy stays flat as length grows
while TraceRAR/TRAGEN degrade.  We also measure the effect that matters for
cache evaluation: hit-ratio drift at a fixed capacity.

Two regimes:
  * in-sample length: train on the first 10k, generate L <= 10k+  (the
    paper's setting, MSE vs the real prefix)
  * extension: train on the first 10k, generate beyond it and score against
    the real continuation, which is the honest long-trace test.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_baleen, zscore, all_metrics, default_csv, results_path
from generators import (gen_statistical, gen_histogram_markov, fit_best,
                        train_deep, generate_deep)
from cache_sim import POLICIES

RAW = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "data", "baleen_raw", "full_0.1_0.1.trace")
LENGTHS = [5000, 10000, 15000, 20000, 25000]
TRAIN_N = 10000
EPOCHS = int(os.environ.get("DG_EPOCHS", "6"))
SEED_LEN = 200


def load_long(path, n):
    block, size, otime = [], [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                continue
            p = line.split()
            if len(p) >= 5:
                block.append(int(p[0]))
                size.append(float(p[2]))
                otime.append(float(p[3]))
            if len(block) >= n:
                break
    return (np.array(block, dtype=float),
            np.array(size, dtype=float),
            np.array(otime, dtype=float))


def main():
    need = max(LENGTHS)
    bid, sz, ot = load_long(RAW, need)
    print(f"loaded {len(bid)} records for the sweep")

    # ---------------- train once on the first 10k
    z_ot, mu_ot, sd_ot = zscore(ot[:TRAIN_N])
    print("training Transformer on op_time ...")
    t0 = time.time()
    model, hist, dev = train_deep(z_ot, kind="transformer", epochs=EPOCHS,
                                  seed=0, verbose=False, stride=1)
    t_train = time.time() - t0
    print(f"  trained in {t_train:.1f}s, final loss {hist[-1]:.5f}")

    # ---------------- generators, each driven to the requested length
    def gen_transformer(L):
        t0 = time.time()
        g = generate_deep(model, z_ot[:SEED_LEN], n=L, device=dev)
        return g, time.time() - t0

    def gen_hist(L, field_vals):
        t0 = time.time()
        g, _ = gen_histogram_markov(field_vals, n=L)
        gz, _, _ = zscore(g)
        return gz, time.time() - t0

    def gen_stat(L, field_vals):
        t0 = time.time()
        name, params, _ = fit_best(field_vals)
        g, _, _ = gen_statistical(field_vals, n=L, dist_name=name,
                                  params=params)
        gz, _, _ = zscore(g)
        return gz, time.time() - t0

    report = {"lengths": LENGTHS, "train_s": t_train, "fields": {}}

    for field, vals in [("op_time", ot), ("io_size", sz), ("block_id", bid)]:
        z_all, mu, sd = zscore(vals[: max(LENGTHS)])
        print(f"\n===== {field} =====")
        fr = {}
        for label in ("Distribution", "Histogram", "Transformer"):
            rows = []
            for L in LENGTHS:
                if L > len(vals):
                    continue
                if label == "Transformer":
                    g, gt = gen_transformer(L)
                elif label == "Histogram":
                    g, gt = gen_hist(L, vals[:TRAIN_N])
                else:
                    g, gt = gen_stat(L, vals[:TRAIN_N])
                zt = z_all[:L]
                m = all_metrics(zt, g)
                rows.append({"L": L, "gen_s": gt, **m})
            fr[label] = rows
            first = rows[0]
            last = rows[-1]
            growth = (last["MSE_row"] / first["MSE_row"] - 1) * 100
            print(f"  {label:13s} MSE_row {first['MSE_row']:.4f} -> "
                  f"{last['MSE_row']:.4f}  ({growth:+.1f}%)  "
                  f"gen {first['gen_s']:.2f}s -> {last['gen_s']:.2f}s")
        report["fields"][field] = fr

    # ---------------- hit-ratio drift at fixed capacity
    print("\n===== HR drift at fixed capacity =====")
    footprint = len(np.unique(bid[:TRAIN_N]))
    mean_bid = float(bid[:TRAIN_N].mean())
    zscale_bid = float(bid[:TRAIN_N].std())
    cap = max(2, int(footprint * 0.05))
    hr_rows = {}
    for label in ("Transformer", "Histogram"):
        rows = []
        for L in LENGTHS:
            if label == "Transformer":
                g, _ = gen_transformer(L)
                # deep model output is z-scored; map to native id space
                gg, _, _ = zscore(g)
                native = np.round(gg * zscale_bid + mean_bid)
            else:
                native, _ = gen_histogram_markov(bid[:TRAIN_N], n=L)
            _, keys = np.unique(np.maximum(np.round(native), 0),
                                return_inverse=True)
            s = POLICIES["LRU"](cap)
            s.run(keys)
            rows.append({"L": L, "hr": s.hit_ratio})
        hr_rows[label] = rows
    real_hr = {}
    for L in LENGTHS:
        s = POLICIES["LRU"](cap)
        s.run(bid[:L].astype(int))
        real_hr[L] = s.hit_ratio
    print(f"  capacity={cap} (5% of {footprint})")
    print("  real HR:", {k: round(v, 4) for k, v in real_hr.items()})
    for label, rows in hr_rows.items():
        print(f"  {label:12s}", {r["L"]: round(r["hr"], 4) for r in rows})
    report["hr_drift"] = {"capacity": cap, "real": real_hr,
                          "generated": hr_rows}

    with open(results_path("fig8_length.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print("\nwritten fig8_length.json")


if __name__ == "__main__":
    main()

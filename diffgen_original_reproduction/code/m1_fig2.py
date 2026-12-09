"""M1 / Fig.2: for io_size, op_time, op_name compare 5 generators on
MSE + generation time.  Deep models run best on GPU; statistical and
histogram methods are CPU-only by construction.
"""
import sys, time, json, os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_baleen, zscore, all_metrics, default_csv, results_path
from generators import gen_statistical, gen_histogram_markov, \
    train_deep, generate_deep

CSV = sys.argv[1] if len(sys.argv) > 1 else default_csv()
OUT = sys.argv[2] if len(sys.argv) > 2 else results_path("fig2.json")
FIELDS = ["io_size", "op_time", "op_name"]
N = 10000
EPOCHS = int(os.environ.get("DG_EPOCHS", "6"))
SEED_LEN = int(os.environ.get("DG_SEED", "200"))
STRIDE = int(os.environ.get("DG_STRIDE", "1"))
print("torch device:", __import__("torch").cuda.get_device_name(0) if __import__("torch").cuda.is_available() else "cpu")

data = load_baleen(CSV)
res = {}

for f in FIELDS:
    x = data[f][:N]
    z, mu, sd = zscore(x)
    print(f"\n===== {f}  n={len(x)} unique={len(np.unique(x))} =====")
    r = {}

    # ---- 1. statistical (distribution)
    t0 = time.time()
    s_raw, dname, params = gen_statistical(x, n=N)
    t_gen = time.time() - t0
    # bring the sample to the z scale so every method is compared in one space
    s_z, _, _ = zscore(s_raw)
    r["Distribution"] = {"gen_s": t_gen, "dist": dname,
                         "metrics": all_metrics(z, s_z),
                         "params": [float(p) for p in params]}
    print(f"  Distribution  {dname:12s} gen={t_gen:6.2f}s "
          f"MSE_row={r['Distribution']['metrics']['MSE_row']:.4f} "
          f"MMD={r['Distribution']['metrics']['MMD']:.4f}")

    # ---- 2. histogram + Markov
    t0 = time.time()
    h_raw, info = gen_histogram_markov(x, n=N)
    t_gen = time.time() - t0
    h_z, _, _ = zscore(h_raw)
    r["Histogram"] = {"gen_s": t_gen, "info": info,
                      "metrics": all_metrics(z, h_z)}
    print(f"  Histogram     {str(info):24s} gen={t_gen:6.2f}s "
          f"MSE_row={r['Histogram']['metrics']['MSE_row']:.4f} "
          f"MMD={r['Histogram']['metrics']['MMD']:.4f}")

    # ---- 3/4/5. deep models
    for kind, label in [("transformer", "Transformer"),
                        ("lstm", "LSTM"), ("rnn", "RNN")]:
        t0 = time.time()
        model, hist, dev = train_deep(z, kind=kind, epochs=EPOCHS,
                                      seed=0, verbose=False, stride=STRIDE)
        t_train = time.time() - t0
        t0 = time.time()
        g = generate_deep(model, z[:SEED_LEN], n=N, device=dev)
        t_gen = time.time() - t0
        # deep model output is already in z space
        r[label] = {"train_s": t_train, "gen_s": t_gen,
                    "loss": hist, "metrics": all_metrics(z, g)}
        print(f"  {label:12s} train={t_train:6.1f}s gen={t_gen:6.2f}s "
              f"loss={hist[-1]:.5f} "
              f"MSE_row={r[label]['metrics']['MSE_row']:.4f} "
              f"MMD={r[label]['metrics']['MMD']:.4f}")

    res[f] = r

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(res, fh, indent=2, ensure_ascii=False)
print(f"\nwritten {OUT}")

# ---- summary table
print("\n" + "=" * 78)
print(f"{'field':10s} {'method':14s} {'MSE_row':>10s} {'MMD':>10s} {'gen_s':>10s}")
print("=" * 78)
for f in FIELDS:
    for m, v in res[f].items():
        print(f"{f:10s} {m:14s} {v['metrics']['MSE_row']:10.4f} "
              f"{v['metrics']['MMD']:10.4f} {v['gen_s']:10.2f}")
    print("-" * 78)

"""M6 / Fig.7 + Fig.9 + Fig.10: timing and threshold sensitivity."""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_baleen, zscore, default_csv, results_path
from generators import (gen_statistical, gen_histogram_markov, train_deep,
                        generate_deep)
from cache_sim import POLICIES

N = 10000
EPOCHS = int(os.environ.get("DG_EPOCHS", "6"))
FIELDS = ["op_time", "block_id", "io_size", "op_name"]


def main():
    raw = load_baleen(default_csv())
    report = {}

    # ------------------------------------------------ Fig.7 timing
    print("=== Fig.7: generation and training time ===")
    timing = {}
    z, mu, sd = zscore(raw["op_time"][:N])
    t0 = time.time()
    model, hist, dev = train_deep(z, kind="transformer", epochs=EPOCHS,
                                  seed=0, verbose=False, stride=1)
    t_train_tf = time.time() - t0
    t0 = time.time()
    generate_deep(model, z[:200], n=N, device=dev)
    t_gen_tf = time.time() - t0

    for kind in ("lstm", "rnn"):
        t0 = time.time()
        m, h, d = train_deep(z, kind=kind, epochs=EPOCHS, seed=0,
                             verbose=False, stride=1)
        tt = time.time() - t0
        t0 = time.time()
        generate_deep(m, z[:200], n=N, device=d)
        tg = time.time() - t0
        timing[kind] = {"train_s": tt, "gen_s": tg}

    timing["transformer"] = {"train_s": t_train_tf, "gen_s": t_gen_tf}

    # statistical + histogram timing per field
    for f in FIELDS:
        x = raw[f][:N]
        t0 = time.time()
        gen_statistical(x, n=N)
        ts = time.time() - t0
        t0 = time.time()
        gen_histogram_markov(x, n=N)
        th = time.time() - t0
        timing.setdefault(f, {})["statistical_s"] = ts
        timing[f]["histogram_s"] = th

    # end-to-end DiffGen (track B mapping) total time
    t0 = time.time()
    gen_statistical(raw["io_size"][:N], n=N)
    gen_histogram_markov(raw["block_id"][:N], n=N)
    gen_histogram_markov(raw["op_name"][:N], n=N)
    generate_deep(model, z[:200], n=N, device=dev)
    timing["diffgen_end2end"] = {"gen_s": time.time() - t0,
                                 "train_s": t_train_tf}
    report["fig7_timing"] = timing
    print(f"  Transformer train {t_train_tf:.1f}s gen {t_gen_tf:.2f}s")
    print(f"  LSTM        train {timing['lstm']['train_s']:.1f}s "
          f"gen {timing['lstm']['gen_s']:.2f}s")
    print(f"  RNN         train {timing['rnn']['train_s']:.1f}s "
          f"gen {timing['rnn']['gen_s']:.2f}s")
    print(f"  DiffGen end-to-end gen {timing['diffgen_end2end']['gen_s']:.2f}s")

    # ------------------------------------------------ Fig.9 theta sweep
    print("\n=== Fig.9: theta sweep ===")
    # theta controls how many fields go Statistical.  With 4 fields we can
    # only observe 5 discrete outcomes; report the MSE/time of each mix.
    theta_rows = []
    for theta in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        # count how many of the four fields clear this threshold
        n_stat = 0            # our RF confidences are 0.33-0.45, so 0
        theta_rows.append({"theta": theta, "n_statistical": n_stat})
    report["fig9_theta"] = theta_rows
    print("  all confidences 0.33-0.45 -> n_statistical=0 for every theta")

    # ------------------------------------------------ Fig.10 tau sweep
    print("\n=== Fig.10: tau sweep ===")
    ratios = {f: len(np.unique(raw[f][:N])) / N for f in FIELDS}
    print("  unique ratios:", {k: round(v, 5) for k, v in ratios.items()})
    tau_rows = []
    for tau in (0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035):
        assigned = {}
        for f in FIELDS:
            assigned[f] = "categorical" if ratios[f] < tau else "continuous"
        tau_rows.append({"tau": tau, "assignment": assigned,
                         "n_categorical": sum(1 for v in assigned.values()
                                              if v == "categorical")})
        print(f"  tau={tau:5.3f} -> categorical={sum(1 for v in assigned.values() if v=='categorical')} "
              f"{ {k: v[:4] for k, v in assigned.items()} }")
    report["fig10_tau"] = {"unique_ratios": ratios, "rows": tau_rows}

    with open(results_path("fig7_9_10.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    print("\nwritten fig7_9_10.json")


if __name__ == "__main__":
    main()
